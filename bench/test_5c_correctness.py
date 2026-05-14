#!/usr/bin/env python3

import math
import sys

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as exc:
    print(f"FAIL: missing Python dependency: {exc.name}", file=sys.stderr)
    raise SystemExit(1) from None

from fla.ops.kda.chunk_fwd import chunk_kda_fwd
from fla.ops.kda.naive import naive_recurrent_kda


RTOL = 5e-3


def max_relative_error(ref: torch.Tensor, actual: torch.Tensor) -> float:
    max_abs_ref = ref.detach().abs().max().clamp_min(1e-6)
    max_abs_err = (actual.detach() - ref.detach()).abs().max()
    return (max_abs_err / max_abs_ref).item()


def make_inputs(device: torch.device) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(0)

    B, T, H, D = 2, 16, 32, 128
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    q = F.normalize(torch.randn(B, T, H, D, device=device, dtype=torch.float32), p=2, dim=-1).to(dtype)
    k = F.normalize(torch.randn(B, T, H, D, device=device, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = torch.randn(B, T, H, D, device=device, dtype=dtype)
    g = F.logsigmoid(torch.randn(B, T, H, D, device=device, dtype=torch.float32))
    beta = torch.randn(B, T, H, device=device, dtype=torch.float32).sigmoid().to(dtype)
    initial_state = torch.randn(B, H, D, D, device=device, dtype=torch.float32)
    return q, k, v, g, beta, initial_state


def run_case(name: str, chunk_size: int, bc: int | None, tensors: tuple[torch.Tensor, ...]) -> tuple[bool, float]:
    q, k, v, g, beta, initial_state = tensors
    scale = 1 / math.sqrt(q.shape[-1])

    _, ref_state = naive_recurrent_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=True,
    )

    _, actual_state, *_ = chunk_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=initial_state,
        output_final_state=True,
        chunk_size=chunk_size,
        bc=bc,
    )
    if q.is_cuda:
        torch.cuda.synchronize()

    rel = max_relative_error(ref_state, actual_state)
    ok = rel < RTOL
    status = "PASS" if ok else "FAIL"
    print(f"{status} {name}: chunk_size={chunk_size}, bc={bc if bc is not None else 'default'}, max_rel={rel:.6g}")
    return ok, rel


def main() -> int:
    if not torch.cuda.is_available():
        print("FAIL: CUDA is required for Triton KDA correctness checks.", file=sys.stderr)
        return 1

    device = torch.device("cuda")
    tensors = make_inputs(device)
    cases = [
        ("candidate", 16, 8),
        ("regression-default", 64, None),
        ("cross-config", 32, 8),
    ]

    results = [run_case(name, chunk_size, bc, tensors) for name, chunk_size, bc in cases]
    return 0 if all(ok for ok, _ in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
