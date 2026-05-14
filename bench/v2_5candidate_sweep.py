"""5-candidate × 15-cell Class B median latency sweep (Phase A driver).

Same v2 protocol as verify_kernel_microbench_v2.py:
- Per-cell precompile (3 calls × all candidates) BEFORE timing
- n_warmup=50, n_iter=500
- median + p95 + p99 + min + max per cell
- Single-process; outer bash loop runs 3 fresh processes for stability

Adapter layer: pulls candidates from kernel_candidates.py CANDIDATES dict.
Validators (correctness vs naive) run BEFORE measurement; sweep aborts if
any candidate fails hard.

Run: python v2_5candidate_sweep.py --output-json run_1.json --run-id 1
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import torch

from kernel_candidates import CANDIDATES, make_inputs
import candidate_validators


def log_environment():
    env = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }
    try:
        import triton
        env["triton"] = triton.__version__
    except ImportError:
        env["triton"] = "missing"
    try:
        import fla
        env["fla"] = getattr(fla, "__version__", "unknown")
    except ImportError:
        env["fla"] = "missing"
    try:
        import sglang
        env["sglang"] = sglang.__version__
    except (ImportError, AttributeError):
        env["sglang"] = "missing"
    if torch.cuda.is_available():
        idx = torch.cuda.current_device()
        env["gpu_name"] = torch.cuda.get_device_name(idx)
        env["gpu_uuid"] = str(getattr(torch.cuda.get_device_properties(idx), "uuid", "n/a"))
        env["cuda_runtime"] = torch.version.cuda
        env["cudnn"] = torch.backends.cudnn.version()
        try:
            out = subprocess.check_output(
                ["nvidia-smi",
                 "--query-gpu=name,uuid,driver_version,power.limit,temperature.gpu,clocks.gr,clocks.mem,power.draw",
                 "--format=csv,noheader"],
                text=True,
            ).strip()
            env["nvidia_smi"] = out
        except Exception as e:
            env["nvidia_smi"] = f"failed: {e}"
    env["triton_cache_dir"] = os.environ.get("TRITON_CACHE_DIR", "(default)")
    env["fla_cache_mode"] = os.environ.get("FLA_CACHE_MODE", "(default)")
    return env


def precompile_all(grid, n_precompile=3):
    print(f"[precompile] {len(grid)} cells × {len(CANDIDATES)} candidates × {n_precompile} calls each", flush=True)
    t0 = time.time()
    for cell_idx, (N, B) in enumerate(grid):
        inputs = make_inputs(B=B, N=N)
        for name, cand in CANDIDATES.items():
            try:
                fn = cand.factory(inputs)
                for _ in range(n_precompile):
                    fn()
            except Exception as e:
                print(f"[precompile] WARN cell N={N} B={B} cand={name}: {type(e).__name__}: {str(e)[:80]}", flush=True)
        torch.cuda.synchronize()
    print(f"[precompile] done in {time.time() - t0:.1f} s", flush=True)


def time_fn(fn, n_warmup, n_iter):
    for _ in range(n_warmup):
        fn()
    torch.cuda.synchronize()
    start = [torch.cuda.Event(enable_timing=True) for _ in range(n_iter)]
    end = [torch.cuda.Event(enable_timing=True) for _ in range(n_iter)]
    for i in range(n_iter):
        start[i].record()
        fn()
        end[i].record()
    torch.cuda.synchronize()
    times = [s.elapsed_time(e) for s, e in zip(start, end)]
    times_sorted = sorted(times)
    n = len(times_sorted)
    return {
        "median": times_sorted[n // 2],
        "p95": times_sorted[int(n * 0.95)],
        "p99": times_sorted[int(n * 0.99)],
        "min": times_sorted[0],
        "max": times_sorted[-1],
        "outliers_2ms": sum(1 for t in times if t > 2.0),
        "outliers_5ms": sum(1 for t in times if t > 5.0),
    }


def measure_all(grid, n_warmup, n_iter):
    results = {}
    for N, B in grid:
        cell_key = f"N{N}_B{B}"
        results[cell_key] = {}
        inputs = make_inputs(B=B, N=N)
        for name, cand in CANDIDATES.items():
            try:
                fn = cand.factory(inputs)
                summary = time_fn(fn, n_warmup, n_iter)
                results[cell_key][name] = {**summary, "n_iter": n_iter}
                print(f"  N={N} B={B} {name:35s} median={summary['median']:.3f}ms p99={summary['p99']:.3f}ms outliers_2ms={summary['outliers_2ms']}", flush=True)
            except Exception as e:
                results[cell_key][name] = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
                print(f"  N={N} B={B} {name:35s} FAIL: {type(e).__name__}: {str(e)[:80]}", flush=True)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--N-sweep", default="4,8,16,32,64")
    p.add_argument("--B-sweep", default="1,4,16")
    p.add_argument("--n-warmup", type=int, default=50)
    p.add_argument("--n-iter", type=int, default=500)
    p.add_argument("--n-precompile", type=int, default=3)
    p.add_argument("--output-json", required=True)
    p.add_argument("--run-id", type=int, default=1)
    p.add_argument("--skip-validation", action="store_true",
                   help="Skip candidate validation step (use only after first run confirms correctness)")
    args = p.parse_args()

    Ns = [int(x) for x in args.N_sweep.split(",")]
    Bs = [int(x) for x in args.B_sweep.split(",")]
    grid = [(N, B) for N in Ns for B in Bs]

    torch.manual_seed(0)
    env = log_environment()
    print(f"=== run {args.run_id} ===", flush=True)
    print(f"  env: gpu={env.get('gpu_name','?')} cuda={env.get('cuda_runtime','?')} torch={env.get('torch','?')} triton={env.get('triton','?')} fla={env.get('fla','?')}", flush=True)
    print(f"  nvidia-smi: {env.get('nvidia_smi','?')[:200]}", flush=True)
    print(f"  candidates: {list(CANDIDATES.keys())}", flush=True)

    validation_reports = None
    if not args.skip_validation:
        print()
        print("[validation] running correctness pre-check at B=2 N=8", flush=True)
        validation_reports = candidate_validators.run_all(B=2, N=8, seed=0)
        hard_failures = [n for n, r in validation_reports.items()
                         if r.get("status") in ("error", "non_finite_output", "shape_mismatch")]
        if hard_failures:
            print(f"[validation] HARD FAILURES — aborting sweep: {hard_failures}", flush=True)
            sys.exit(1)

    print()
    precompile_all(grid, n_precompile=args.n_precompile)
    print()
    print(f"[measure] n_warmup={args.n_warmup} n_iter={args.n_iter}", flush=True)
    results = measure_all(grid, args.n_warmup, args.n_iter)

    out = {
        "run_id": args.run_id,
        "env": env,
        "grid": [{"N": N, "B": B} for N, B in grid],
        "args": vars(args),
        "validation": validation_reports,
        "results": results,
    }
    with open(args.output_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
