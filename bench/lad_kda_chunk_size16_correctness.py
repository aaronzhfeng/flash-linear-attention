#!/usr/bin/env python3
"""Forward correctness gate for KDA chunk_size=16 verify-shape runs."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass

try:
    import torch
    import torch.nn.functional as F

    from fla.ops.kda import chunk_kda, fused_recurrent_kda
except ModuleNotFoundError as exc:
    print(f"FAIL: missing required module: {exc.name}", file=sys.stderr)
    raise SystemExit(2) from exc


@dataclass(frozen=True)
class GateResult:
    chunk_size: int
    max_abs_o: float
    max_rel_o: float
    max_abs_ht: float
    max_rel_ht: float
    avg_ms: float | None

    @property
    def max_rel_err(self) -> float:
        return max(self.max_rel_o, self.max_rel_ht)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare chunk_kda chunk sizes 16/32/64 against fused_recurrent_kda."
    )
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--qk-heads", type=int, default=4)
    parser.add_argument("--v-heads", type=int, default=4)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rtol", type=float, default=5e-2)
    parser.add_argument("--atol", type=float, default=5e-2)
    parser.add_argument("--bench-iters", type=int, default=0)
    parser.add_argument("--warmup-iters", type=int, default=5)
    return parser.parse_args()


def dtype_from_name(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


def max_errors(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float]:
    diff = (got.float() - ref.float()).abs()
    max_abs = diff.max().item()
    max_rel = (diff / ref.float().abs().clamp_min(1e-3)).max().item()
    return max_abs, max_rel


def make_inputs(args: argparse.Namespace, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    if args.v_heads % args.qk_heads != 0:
        raise ValueError("--v-heads must be divisible by --qk-heads")

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    shape_qk = (args.batch, args.tokens, args.qk_heads, args.dim)
    shape_v = (args.batch, args.tokens, args.v_heads, args.dim)

    q = F.normalize(torch.randn(shape_qk, device=device, dtype=torch.float32), p=2, dim=-1).to(dtype)
    k = F.normalize(torch.randn(shape_qk, device=device, dtype=torch.float32), p=2, dim=-1).to(dtype)
    v = torch.randn(shape_v, device=device, dtype=dtype)
    g = F.logsigmoid(torch.randn(shape_v, device=device, dtype=torch.float32)) / 4
    beta = torch.randn(args.batch, args.tokens, args.v_heads, device=device, dtype=torch.float32).sigmoid().to(dtype)
    h0 = torch.randn(args.batch, args.v_heads, args.dim, args.dim, device=device, dtype=torch.float32) / 8
    return q, k, v, g, beta, h0


@torch.inference_mode()
def run_once(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    h0: torch.Tensor,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=h0.clone(),
        output_final_state=True,
        chunk_size=chunk_size,
    )


@torch.inference_mode()
def bench_ms(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    h0: torch.Tensor,
    chunk_size: int,
    warmup_iters: int,
    bench_iters: int,
) -> float | None:
    if bench_iters <= 0:
        return None
    for _ in range(warmup_iters):
        run_once(q, k, v, g, beta, h0, chunk_size)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(bench_iters):
        run_once(q, k, v, g, beta, h0, chunk_size)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000 / bench_iters


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        print("FAIL: CUDA is required for this KDA Triton correctness gate.", file=sys.stderr)
        return 2

    dtype = dtype_from_name(args.dtype)
    q, k, v, g, beta, h0 = make_inputs(args, dtype)

    with torch.inference_mode():
        ref_o, ref_ht = fused_recurrent_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=h0.clone(),
            output_final_state=True,
        )

    results: list[GateResult] = []
    for chunk_size in (16, 32, 64):
        tri_o, tri_ht = run_once(q, k, v, g, beta, h0, chunk_size)
        max_abs_o, max_rel_o = max_errors(ref_o, tri_o)
        max_abs_ht, max_rel_ht = max_errors(ref_ht, tri_ht)
        avg_ms = bench_ms(q, k, v, g, beta, h0, chunk_size, args.warmup_iters, args.bench_iters)
        results.append(GateResult(chunk_size, max_abs_o, max_rel_o, max_abs_ht, max_rel_ht, avg_ms))

    print(
        "shape "
        f"B={args.batch} T={args.tokens} H={args.qk_heads} HV={args.v_heads} D={args.dim} dtype={args.dtype}"
    )
    for result in results:
        timing = "" if result.avg_ms is None else f" avg_ms={result.avg_ms:.4f}"
        print(
            f"chunk_size={result.chunk_size} "
            f"max_rel_err={result.max_rel_err:.6g} "
            f"o_abs={result.max_abs_o:.6g} o_rel={result.max_rel_o:.6g} "
            f"ht_abs={result.max_abs_ht:.6g} ht_rel={result.max_rel_ht:.6g}"
            f"{timing}"
        )

    failed = [
        result
        for result in results
        if result.max_rel_o > args.rtol
        or result.max_rel_ht > args.rtol
        or result.max_abs_o > args.atol
        or result.max_abs_ht > args.atol
    ]
    if failed:
        worst = max(failed, key=lambda item: item.max_rel_err)
        print(
            f"FAIL: worst chunk_size={worst.chunk_size} max_rel_err={worst.max_rel_err:.6g} "
            f"exceeds rtol={args.rtol} or atol={args.atol}",
            file=sys.stderr,
        )
        return 1
    print(f"PASS: max_rel_err={max(result.max_rel_err for result in results):.6g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
