# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import torch
import triton
import triton.language as tl

from fla.ops.utils.op import exp
from fla.ops.utils.softplus import softplus
from fla.utils import input_guard


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0_source"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "CACHE_INTERMEDIATE_STATES": lambda args: args["intermediate_states_buffer"] is not None,
        "HAS_TREE_PARENT": lambda args: args["retrieve_parent_token"] is not None,
        "HAS_DT_BIAS": lambda args: args["dt_bias"] is not None,
        "USE_LOWER_BOUND": lambda args: args["lower_bound"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def append_prefill_kda_fwd_kernel(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    o,
    h0_source,
    h0_indices,
    cu_seqlens,
    intermediate_states_buffer,
    intermediate_state_indices,
    retrieve_parent_token,
    lower_bound,
    scale: tl.constexpr,
    T: tl.int64,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    CACHE_STEPS: tl.constexpr,
    stride_parent_seq: tl.constexpr,
    stride_parent_tok: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    CACHE_INTERMEDIATE_STATES: tl.constexpr,
    HAS_TREE_PARENT: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    USE_GATE_IN_KERNEL: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    USE_BETA_SIGMOID_IN_KERNEL: tl.constexpr,
    DISABLE_STATE_UPDATE: tl.constexpr,
    TRANSPOSE_STATE: tl.constexpr,
    num_stages: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
    else:
        bos = i_n * T

    if T == 0:
        return

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    p_q = q + (bos * H + i_h) * K + o_k
    p_k = k + (bos * H + i_h) * K + o_k
    p_v = v + (bos * HV + i_hv) * V + o_v
    p_a = a + (bos * HV + i_hv) * K + o_k
    p_b = b + bos * HV + i_hv
    p_o = o + (bos * HV + i_hv) * V + o_v

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    idx = i_n
    if USE_INITIAL_STATE:
        idx = tl.load(h0_indices + i_n)
        if idx >= 0:
            if TRANSPOSE_STATE:
                p_h0 = (
                    h0_source
                    + idx * HV * K * V
                    + i_hv * K * V
                    + o_k[:, None]
                    + o_v[None, :] * K
                )
            else:
                p_h0 = (
                    h0_source
                    + idx * HV * K * V
                    + i_hv * K * V
                    + o_k[:, None] * V
                    + o_v[None, :]
                )
            b_h += tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    cache_idx = -1
    if CACHE_INTERMEDIATE_STATES:
        cache_idx = tl.load(intermediate_state_indices + i_n)

    for step_idx in tl.range(0, T, num_stages=num_stages):
        if HAS_TREE_PARENT:
            if step_idx != 0 and cache_idx >= 0:
                parent_step = tl.load(
                    retrieve_parent_token
                    + i_n * stride_parent_seq
                    + step_idx * stride_parent_tok
                ).to(tl.int64)
                if TRANSPOSE_STATE:
                    p_parent = (
                        intermediate_states_buffer
                        + cache_idx * CACHE_STEPS * HV * K * V
                        + parent_step * HV * K * V
                        + i_hv * K * V
                        + o_k[:, None]
                        + o_v[None, :] * K
                    )
                else:
                    p_parent = (
                        intermediate_states_buffer
                        + cache_idx * CACHE_STEPS * HV * K * V
                        + parent_step * HV * K * V
                        + i_hv * K * V
                        + o_k[:, None] * V
                        + o_v[None, :]
                    )
                b_h = tl.load(p_parent, mask=mask_h, other=0).to(tl.float32)

        b_q = tl.load(p_q, mask=mask_k, other=0, eviction_policy="evict_last").to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0, eviction_policy="evict_last").to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0, eviction_policy="evict_first").to(tl.float32)
        b_g = tl.load(p_a, mask=mask_k, other=0, eviction_policy="evict_last").to(tl.float32)
        b_beta = tl.load(p_b, eviction_policy="evict_last").to(tl.float32)

        if USE_QK_L2NORM_IN_KERNEL:
            b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
        b_q *= scale

        if USE_GATE_IN_KERNEL:
            b_A = tl.load(A_log + i_hv).to(tl.float32)
            if HAS_DT_BIAS:
                b_bias = tl.load(dt_bias + i_hv * K + o_k, mask=mask_k, other=0).to(tl.float32)
                b_g += b_bias
            if USE_LOWER_BOUND:
                b_g = lower_bound * tl.sigmoid(exp(b_A) * b_g)
            else:
                b_g = -exp(b_A) * softplus(b_g)

        if USE_BETA_SIGMOID_IN_KERNEL:
            b_beta = tl.sigmoid(b_beta)

        b_h *= exp(b_g[:, None])
        b_v -= tl.sum(b_h * b_k[:, None], 0)
        b_v *= b_beta
        b_h += b_k[:, None] * b_v[None, :]

        b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v, eviction_policy="evict_first")

        if CACHE_INTERMEDIATE_STATES:
            if cache_idx >= 0:
                if TRANSPOSE_STATE:
                    p_cache = (
                        intermediate_states_buffer
                        + cache_idx * CACHE_STEPS * HV * K * V
                        + step_idx * HV * K * V
                        + i_hv * K * V
                        + o_k[:, None]
                        + o_v[None, :] * K
                    )
                else:
                    p_cache = (
                        intermediate_states_buffer
                        + cache_idx * CACHE_STEPS * HV * K * V
                        + step_idx * HV * K * V
                        + i_hv * K * V
                        + o_k[:, None] * V
                        + o_v[None, :]
                    )
                tl.store(p_cache, b_h.to(p_cache.dtype.element_ty), mask=mask_h)

        p_q += H * K
        p_k += H * K
        p_v += HV * V
        p_a += HV * K
        p_b += HV
        p_o += HV * V

    if not DISABLE_STATE_UPDATE:
        if USE_INITIAL_STATE:
            if idx >= 0:
                if TRANSPOSE_STATE:
                    p_ht = (
                        h0_source
                        + idx * HV * K * V
                        + i_hv * K * V
                        + o_k[:, None]
                        + o_v[None, :] * K
                    )
                else:
                    p_ht = (
                        h0_source
                        + idx * HV * K * V
                        + i_hv * K * V
                        + o_k[:, None] * V
                        + o_v[None, :]
                    )
                tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)


@input_guard
@torch.compiler.disable
def append_prefill_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    initial_state_source: torch.Tensor | None = None,
    initial_state_indices: torch.Tensor | None = None,
    cu_seqlens: torch.Tensor | None = None,
    intermediate_states_buffer: torch.Tensor | None = None,
    intermediate_state_indices: torch.Tensor | None = None,
    cache_steps: int | None = None,
    retrieve_parent_token: torch.Tensor | None = None,
    disable_state_update: bool = True,
    scale: float | None = None,
    use_gate_in_kernel: bool = True,
    use_qk_l2norm_in_kernel: bool = True,
    use_beta_sigmoid_in_kernel: bool = True,
    lower_bound: float | None = None,
    transpose_state_layout: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""
    KDA append-prefill forward for target-verify style short draft segments.

    The kernel starts from a paged recurrent state pool, processes every token in
    each sequence, writes all outputs, and optionally writes every post-token
    state into ``intermediate_states_buffer`` for later scatter/accept handling.
    """
    if q.shape != k.shape:
        raise ValueError(f"q and k must have the same shape, got {q.shape=} vs {k.shape=}")
    if q.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must have shape [B, T, H, D]-style tensors")

    B, T, H, K = q.shape
    HV, V = v.shape[2], v.shape[-1]
    if v.shape[:2] != (B, T):
        raise ValueError(f"v must share q/k batch and time dims, got {v.shape=} vs {q.shape=}")
    if HV % H != 0:
        raise ValueError(f"num_v_heads must be divisible by num_qk_heads, got {HV=} and {H=}")
    if K > 256:
        raise ValueError(f"append_prefill_kda supports K <= 256, got {K}")
    if a.shape != (B, T, HV, K):
        raise ValueError(f"a/g must have shape {(B, T, HV, K)}, got {a.shape}")
    if b.shape != (B, T, HV):
        raise ValueError(f"b/beta must have shape {(B, T, HV)}, got {b.shape}")
    if use_gate_in_kernel and A_log is None:
        raise ValueError("A_log must be provided when use_gate_in_kernel=True")
    if initial_state_source is not None and initial_state_indices is None:
        raise ValueError("initial_state_indices must be provided with initial_state_source")
    if intermediate_states_buffer is not None and intermediate_state_indices is None:
        raise ValueError("intermediate_state_indices must be provided with intermediate_states_buffer")
    if retrieve_parent_token is not None and intermediate_states_buffer is None:
        raise ValueError("retrieve_parent_token requires intermediate_states_buffer")

    N = B if cu_seqlens is None else len(cu_seqlens) - 1
    if initial_state_indices is not None and initial_state_indices.numel() < N:
        raise ValueError(f"initial_state_indices must have at least {N} elements")
    if intermediate_state_indices is not None and intermediate_state_indices.numel() < N:
        raise ValueError(f"intermediate_state_indices must have at least {N} elements")

    logical_state_shape = (HV, V, K) if transpose_state_layout else (HV, K, V)
    if initial_state_source is not None and initial_state_source.shape[1:] != logical_state_shape:
        raise ValueError(
            "initial_state_source must have shape "
            f"[slots, {', '.join(map(str, logical_state_shape))}], got {initial_state_source.shape}"
        )
    if intermediate_states_buffer is not None and intermediate_states_buffer.shape[2:] != logical_state_shape:
        raise ValueError(
            "intermediate_states_buffer must have shape "
            f"[slots, steps, {', '.join(map(str, logical_state_shape))}], "
            f"got {intermediate_states_buffer.shape}"
        )

    if cu_seqlens is None:
        max_steps = T
    else:
        max_steps = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
    if cache_steps is None:
        cache_steps = max_steps
    if cache_steps < max_steps:
        raise ValueError(f"cache_steps must be >= max sequence length, got {cache_steps=} and {max_steps=}")

    if retrieve_parent_token is not None:
        if (
            retrieve_parent_token.ndim != 2
            or retrieve_parent_token.shape[0] < N
            or retrieve_parent_token.shape[1] < max_steps
        ):
            raise ValueError(f"retrieve_parent_token must have shape at least [{N}, {max_steps}]")
        stride_parent_seq, stride_parent_tok = retrieve_parent_token.stride()
    else:
        stride_parent_seq, stride_parent_tok = 0, 0

    if scale is None:
        scale = K ** -0.5
    if out is None:
        out = torch.empty_like(v)
    elif out.shape != v.shape:
        raise ValueError(f"out must have shape {v.shape}, got {out.shape}")

    BK = triton.next_power_of_2(K)
    BV = min(triton.next_power_of_2(V), 32)
    grid = (triton.cdiv(V, BV), N * HV)

    append_prefill_kda_fwd_kernel[grid](
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        o=out,
        h0_source=initial_state_source,
        h0_indices=initial_state_indices,
        cu_seqlens=cu_seqlens,
        intermediate_states_buffer=intermediate_states_buffer,
        intermediate_state_indices=intermediate_state_indices,
        retrieve_parent_token=retrieve_parent_token,
        lower_bound=lower_bound,
        scale=scale,
        T=T,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        CACHE_STEPS=cache_steps,
        stride_parent_seq=stride_parent_seq,
        stride_parent_tok=stride_parent_tok,
        USE_GATE_IN_KERNEL=use_gate_in_kernel,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        USE_BETA_SIGMOID_IN_KERNEL=use_beta_sigmoid_in_kernel,
        DISABLE_STATE_UPDATE=disable_state_update,
        TRANSPOSE_STATE=transpose_state_layout,
        num_warps=1,
        num_stages=3,
    )
    return out
