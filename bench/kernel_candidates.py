"""Class B kernel microbench — uniform candidate-adapter layer.

One canonical signature per candidate via factory() returning a zero-arg callable.
Driver iterates candidates uniformly; fair comparison structural.

PRODUCTION-CONTRACT discipline (per scholar fairness amendment 1, 2026-05-13):
All Phase A candidates pay the cost of writing intermediate states equivalent
to sglang's `intermediate_states_buffer` (the Algorithm B scatter contract).
The `output_contract` field on each KernelCandidate records what each candidate
writes; the primary §2.2 table compares only candidates with `output_contract =
sglang_scatter_buffer`. A separate appendix table can compare `final_state_only`
contracts for pure-compute baselines.

Candidate inventory (Phase A scope, all sglang_scatter_buffer contract):
  1_chunk_kda_default       — chunk_kda chunk_size=64 with return_intermediate_states=True
  2_fused_recurrent_fla     — fused_recurrent_kda_fwd (internal) with ssm_state_indices + num_accepted_tokens
  3_verify_kernel_sglang    — fused_sigmoid_gating_delta_rule_update with is_kda=True (already production-contract)
  4_fused_recurrent_loop    — fused_recurrent_kda_fwd × N Python loop, 1 token per call
  5a_chunk_kda_cs32         — chunk_kda_fwd chunk_size=32 with N padding, return_intermediate_states=True
  5b_chunk_kda_cs16_nc1     — chunk_kda_fwd chunk_size=16, BC=16, NC=1
  5c_chunk_kda_cs16_bc8     — chunk_kda_fwd chunk_size=16, BC=8, NC=2

Phase B reserved (factories not registered until build complete):
  6_dedicated_append_prefill
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Literal

import torch

from fla.ops.kda import chunk_kda
from fla.ops.kda.chunk import chunk_kda_fwd
from fla.ops.kda.fused_recurrent import fused_recurrent_kda_fwd
from sglang.srt.layers.attention.fla.fused_sigmoid_gating_recurrent import (
    fused_sigmoid_gating_delta_rule_update,
)

NUM_HEADS = 32
HEAD_DIM = 128
DTYPE = torch.bfloat16


OutputContract = Literal["final_state_only", "intermediate_state_snapshots", "sglang_scatter_buffer"]


@dataclass
class KernelCandidate:
    name: str
    short: str
    build_status: str  # "ready" | "needs_build"
    output_contract: OutputContract
    requires_padding: bool
    pad_factor_fn: Callable[[int], int]
    factory: Callable

    def n_kernel(self, n_useful: int) -> int:
        return self.pad_factor_fn(n_useful)

    def make_callable(self, inputs):
        return self.factory(inputs)


def make_inputs(B: int, N: int, device: str = "cuda", seed: int = 0):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    H, D = NUM_HEADS, HEAD_DIM
    return {
        "q": torch.randn(1, B * N, H, D, dtype=DTYPE, device=device, generator=g),
        "k": torch.randn(1, B * N, H, D, dtype=DTYPE, device=device, generator=g),
        "v": torch.randn(1, B * N, H, D, dtype=DTYPE, device=device, generator=g),
        "g": torch.randn(1, B * N, H, D, dtype=DTYPE, device=device, generator=g),
        "beta": torch.randn(1, B * N, H, dtype=DTYPE, device=device, generator=g),
        "initial_state": torch.randn(B, H, D, D, dtype=torch.float32, device=device, generator=g),
        "cu_seqlens": torch.tensor([i * N for i in range(B + 1)], dtype=torch.int32, device=device),
        "cache_indices": torch.arange(B, dtype=torch.int32, device=device),
        "B": B, "N": N, "H": H, "D": D,
    }


# ----- Candidate factories (all production-contract: write intermediate states) -----


def factory_1_chunk_kda_default(inputs):
    """#1 chunk_kda public wrapper, chunk_size=64, with return_intermediate_states=True."""
    return lambda: chunk_kda(
        q=inputs["q"], k=inputs["k"], v=inputs["v"],
        g=inputs["g"], beta=inputs["beta"],
        initial_state=inputs["initial_state"],
        initial_state_indices=inputs["cache_indices"],
        output_final_state=True,
        return_intermediate_states=True,
        cu_seqlens=inputs["cu_seqlens"],
        use_qk_l2norm_in_kernel=True,
    )


def factory_2_fused_recurrent_fla_internal(inputs):
    """#2 internal fused_recurrent_kda_fwd with ssm_state_indices + num_accepted_tokens.
    PRODUCTION-CONTRACT FLA path. Public wrapper would drop verify args and look
    unfairly fast — we use internal helper that writes the scatter buffer.
    """
    B, N = inputs["B"], inputs["N"]
    H, D = inputs["H"], inputs["D"]
    ssm_state_indices = torch.arange(B, dtype=torch.int32, device="cuda")
    num_accepted_tokens = torch.full((B,), N, dtype=torch.int32, device="cuda")
    scale = 1.0 / math.sqrt(D)
    return lambda: fused_recurrent_kda_fwd(
        q=inputs["q"], k=inputs["k"], v=inputs["v"],
        g=inputs["g"], beta=inputs["beta"],
        scale=scale,
        initial_state=inputs["initial_state"],
        initial_state_indices=inputs["cache_indices"],
        output_final_state=True,
        cu_seqlens=inputs["cu_seqlens"],
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        use_qk_l2norm_in_kernel=True,
    )


def factory_3_verify_kernel_sglang(inputs):
    """#3 fused_sigmoid_gating_delta_rule_update — sglang verify kernel.
    Already production-contract: writes intermediate_states_buffer per Algorithm B.
    """
    B, N = inputs["B"], inputs["N"]
    H, D = inputs["H"], inputs["D"]
    cache_steps = N
    intermediate_states_buffer = torch.zeros(
        B, cache_steps, H, D, D, dtype=torch.float32, device="cuda"
    )
    intermediate_state_indices = torch.arange(B, dtype=torch.int32, device="cuda")
    A_log = torch.randn(1, 1, H, 1, dtype=torch.float32, device="cuda")
    dt_bias = torch.randn(H * D, dtype=torch.bfloat16, device="cuda")
    return lambda: fused_sigmoid_gating_delta_rule_update(
        A_log=A_log, dt_bias=dt_bias,
        q=inputs["q"], k=inputs["k"], v=inputs["v"],
        a=inputs["g"], b=inputs["beta"],
        initial_state_source=inputs["initial_state"],
        initial_state_indices=inputs["cache_indices"],
        cu_seqlens=inputs["cu_seqlens"],
        use_qk_l2norm_in_kernel=True,
        softplus_beta=1.0, softplus_threshold=20.0,
        is_kda=True, disable_state_update=True,
        intermediate_states_buffer=intermediate_states_buffer,
        intermediate_state_indices=intermediate_state_indices,
        cache_steps=cache_steps,
        retrieve_parent_token=None,
    )


def factory_4_fused_recurrent_loop(inputs):
    """#4 fused_recurrent_kda_fwd × N Python loop, 1 token per call.
    Uses internal helper with verify-shape args; mirrors naive step-the-kernel cost.
    """
    B, N = inputs["B"], inputs["N"]
    H, D = inputs["H"], inputs["D"]
    qs, ks, vs, gs, bs = inputs["q"], inputs["k"], inputs["v"], inputs["g"], inputs["beta"]
    state0 = inputs["initial_state"]
    cache_indices = inputs["cache_indices"]
    scale = 1.0 / math.sqrt(D)
    cu_seqlens_step = torch.tensor([i for i in range(B + 1)], dtype=torch.int32, device="cuda")
    ssm_state_indices_step = torch.arange(B, dtype=torch.int32, device="cuda")
    num_accepted_step = torch.ones(B, dtype=torch.int32, device="cuda")

    def fn():
        state = state0
        for t in range(N):
            idx = torch.arange(B, device="cuda") * N + t
            _, state = fused_recurrent_kda_fwd(
                q=qs[:, idx], k=ks[:, idx], v=vs[:, idx],
                g=gs[:, idx], beta=bs[:, idx],
                scale=scale,
                initial_state=state,
                initial_state_indices=cache_indices,
                output_final_state=True,
                cu_seqlens=cu_seqlens_step,
                ssm_state_indices=ssm_state_indices_step,
                num_accepted_tokens=num_accepted_step,
                use_qk_l2norm_in_kernel=True,
            )
        return state
    return fn


def _pad_n_to_multiple(t: torch.Tensor, B: int, N: int, pad_N: int) -> torch.Tensor:
    rest = list(t.shape[2:])
    reshaped = t.view(B, N, *rest)
    pad = pad_N - N
    if pad > 0:
        pad_shape = [B, pad] + rest
        padding = torch.zeros(*pad_shape, dtype=t.dtype, device=t.device)
        reshaped = torch.cat([reshaped, padding], dim=1)
    return reshaped.reshape(1, B * pad_N, *rest)


def factory_5a_chunk_kda_cs32(inputs):
    """#5a chunk_kda_fwd chunk_size=32, N padded to multiple of 32, return_intermediate_states=True."""
    B, N = inputs["B"], inputs["N"]
    H, D = inputs["H"], inputs["D"]
    CHUNK_SIZE = 32
    pad_N = ((N + CHUNK_SIZE - 1) // CHUNK_SIZE) * CHUNK_SIZE

    q_p = _pad_n_to_multiple(inputs["q"], B, N, pad_N)
    k_p = _pad_n_to_multiple(inputs["k"], B, N, pad_N)
    v_p = _pad_n_to_multiple(inputs["v"], B, N, pad_N)
    g_p = _pad_n_to_multiple(inputs["g"], B, N, pad_N)
    beta_p = _pad_n_to_multiple(inputs["beta"], B, N, pad_N)
    cu_seqlens_p = torch.tensor([i * pad_N for i in range(B + 1)], dtype=torch.int32, device="cuda")
    scale = 1.0 / math.sqrt(D)

    return lambda: chunk_kda_fwd(
        q=q_p, k=k_p, v=v_p, g=g_p, beta=beta_p,
        scale=scale,
        initial_state=inputs["initial_state"],
        output_final_state=True,
        return_intermediate_states=True,
        cu_seqlens=cu_seqlens_p,
        chunk_size=CHUNK_SIZE,
    )


def _pad_to_32(n: int) -> int:
    return ((n + 31) // 32) * 32


def factory_5b_chunk_kda_cs16_nc1(inputs):
    """#5b chunk_kda_fwd chunk_size=16 with default BC=16 → NC=1 (single subchunk).
    Requires the 5b kernel change (commit a1ac239a) to relax the chunk_size guard
    and add the NC=1 single-subchunk solve/store path. Pad N to multiple of 16.
    """
    B, N = inputs["B"], inputs["N"]
    H, D = inputs["H"], inputs["D"]
    CHUNK_SIZE = 16
    pad_N = ((N + CHUNK_SIZE - 1) // CHUNK_SIZE) * CHUNK_SIZE

    q_p = _pad_n_to_multiple(inputs["q"], B, N, pad_N)
    k_p = _pad_n_to_multiple(inputs["k"], B, N, pad_N)
    v_p = _pad_n_to_multiple(inputs["v"], B, N, pad_N)
    g_p = _pad_n_to_multiple(inputs["g"], B, N, pad_N)
    beta_p = _pad_n_to_multiple(inputs["beta"], B, N, pad_N)
    cu_seqlens_p = torch.tensor([i * pad_N for i in range(B + 1)], dtype=torch.int32, device="cuda")
    scale = 1.0 / math.sqrt(D)

    return lambda: chunk_kda_fwd(
        q=q_p, k=k_p, v=v_p, g=g_p, beta=beta_p,
        scale=scale,
        initial_state=inputs["initial_state"],
        output_final_state=True,
        return_intermediate_states=True,
        cu_seqlens=cu_seqlens_p,
        chunk_size=CHUNK_SIZE,
    )


def factory_5c_chunk_kda_cs16_bc8(inputs):
    """#5c chunk_kda_fwd chunk_size=16 with BC=8 -> NC=2.
    Uses the 5c kernel path where intra-chunk BC is threaded into chunk_kda_fwd.
    Pad N to multiple of 16 for the harness shape contract.
    """
    B, N = inputs["B"], inputs["N"]
    H, D = inputs["H"], inputs["D"]
    CHUNK_SIZE = 16
    BC = 8
    pad_N = ((N + CHUNK_SIZE - 1) // CHUNK_SIZE) * CHUNK_SIZE

    q_p = _pad_n_to_multiple(inputs["q"], B, N, pad_N)
    k_p = _pad_n_to_multiple(inputs["k"], B, N, pad_N)
    v_p = _pad_n_to_multiple(inputs["v"], B, N, pad_N)
    g_p = _pad_n_to_multiple(inputs["g"], B, N, pad_N)
    beta_p = _pad_n_to_multiple(inputs["beta"], B, N, pad_N)
    cu_seqlens_p = torch.tensor([i * pad_N for i in range(B + 1)], dtype=torch.int32, device="cuda")
    scale = 1.0 / math.sqrt(D)

    return lambda: chunk_kda_fwd(
        q=q_p, k=k_p, v=v_p, g=g_p, beta=beta_p,
        scale=scale,
        initial_state=inputs["initial_state"],
        output_final_state=True,
        return_intermediate_states=True,
        cu_seqlens=cu_seqlens_p,
        chunk_size=CHUNK_SIZE,
        bc=BC,
    )


def _pad_to_16(n: int) -> int:
    return ((n + 15) // 16) * 16


CANDIDATES: dict[str, KernelCandidate] = {
    "1_chunk_kda_default": KernelCandidate(
        name="1_chunk_kda_default",
        short="chunk_kda cs=64 (return_intermediate_states)",
        build_status="ready",
        output_contract="sglang_scatter_buffer",
        requires_padding=False,
        pad_factor_fn=lambda n: n,
        factory=factory_1_chunk_kda_default,
    ),
    "2_fused_recurrent_fla": KernelCandidate(
        name="2_fused_recurrent_fla",
        short="fused_recurrent_kda_fwd internal (verify-args)",
        build_status="ready",
        output_contract="sglang_scatter_buffer",
        requires_padding=False,
        pad_factor_fn=lambda n: n,
        factory=factory_2_fused_recurrent_fla_internal,
    ),
    "3_verify_kernel_sglang": KernelCandidate(
        name="3_verify_kernel_sglang",
        short="fused_sigmoid_gating_delta_rule_update is_kda=True",
        build_status="ready",
        output_contract="sglang_scatter_buffer",
        requires_padding=False,
        pad_factor_fn=lambda n: n,
        factory=factory_3_verify_kernel_sglang,
    ),
    "4_fused_recurrent_loop": KernelCandidate(
        name="4_fused_recurrent_loop",
        short="fused_recurrent_kda_fwd × N Python loop",
        build_status="ready",
        output_contract="sglang_scatter_buffer",
        requires_padding=False,
        pad_factor_fn=lambda n: n,
        factory=factory_4_fused_recurrent_loop,
    ),
    "5a_chunk_kda_cs32": KernelCandidate(
        name="5a_chunk_kda_cs32",
        short="chunk_kda_fwd cs=32 (pad N, return_intermediate_states)",
        build_status="ready",
        output_contract="sglang_scatter_buffer",
        requires_padding=True,
        pad_factor_fn=_pad_to_32,
        factory=factory_5a_chunk_kda_cs32,
    ),
    "5b_chunk_kda_cs16_nc1": KernelCandidate(
        name="5b_chunk_kda_cs16_nc1",
        short="chunk_kda_fwd cs=16 NC=1 (5b kernel patch, pad N)",
        build_status="ready",
        output_contract="sglang_scatter_buffer",
        requires_padding=True,
        pad_factor_fn=_pad_to_16,
        factory=factory_5b_chunk_kda_cs16_nc1,
    ),
    "5c_chunk_kda_cs16_bc8": KernelCandidate(
        name="5c_chunk_kda_cs16_bc8",
        short="chunk_kda_fwd cs=16 BC=8 NC=2 (pad N)",
        build_status="ready",
        output_contract="sglang_scatter_buffer",
        requires_padding=True,
        pad_factor_fn=_pad_to_16,
        factory=factory_5c_chunk_kda_cs16_bc8,
    ),
    # Phase B remaining:
    # "6_dedicated_append_prefill": Codex panel surface:162 — Phase 6.I gated by Aaron, implementing now
}
