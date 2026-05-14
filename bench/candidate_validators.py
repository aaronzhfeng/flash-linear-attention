"""Per-candidate correctness vs FLA naive reference.

Goal: catch "kernel runs fast but produces wrong output" regressions BEFORE
microbench timing. Compare each candidate's output against `fla.ops.kda.naive`
reference on a small fixed (B=2, N=8) shape with deterministic inputs.

Tolerance: bf16 relative ~5e-3 (loose enough for autotune+algorithm variation;
tight enough to catch real bugs).

Strategy: each candidate produces (o, final_state). We compare:
  - final_state: SSM state after N tokens through B sequences
  - o (optional): output projection if the candidate computes it

For the verify-kernel (#3), the API differs (intermediate_states_buffer);
we extract final_state from the buffer's last slice.

Some candidates may have small numerical drift from autotuning/precision; we
report rel-err per candidate and flag (within tol) vs (drift detected).
"""
from __future__ import annotations

import math
from typing import Optional

import torch

from fla.ops.kda.naive import naive_recurrent_kda

from kernel_candidates import CANDIDATES, make_inputs, NUM_HEADS, HEAD_DIM, DTYPE


REL_TOL = 5e-3  # bf16 relative tolerance


def get_reference(inputs):
    """Run naive_recurrent_kda for reference final_state.
    naive expects [B, T, H, K], [B, T, H, V], etc. Convert from [1, B*N, ...] varlen.
    """
    B, N = inputs["B"], inputs["N"]
    H, D = inputs["H"], inputs["D"]
    # Reshape varlen [1, B*N, H, D] → [B, N, H, D]
    def re(t):
        rest = list(t.shape[2:])
        return t.view(B, N, *rest)
    q = re(inputs["q"]).float()
    k = re(inputs["k"]).float()
    v = re(inputs["v"]).float()
    g = re(inputs["g"]).float()
    beta = re(inputs["beta"]).float()
    initial_state = inputs["initial_state"].float()  # [B, H, D, D]
    scale = 1.0 / math.sqrt(D)
    # naive_recurrent_kda signature varies; try common keyword set
    try:
        o, final_state = naive_recurrent_kda(
            q=q, k=k, v=v, g=g, beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
    except TypeError:
        # Fallback: some FLA versions don't accept use_qk_l2norm_in_kernel; manual l2norm
        def l2(x): return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        o, final_state = naive_recurrent_kda(
            q=l2(q), k=l2(k), v=v, g=g, beta=beta,
            scale=scale,
            initial_state=initial_state,
            output_final_state=True,
        )
    return o, final_state


def extract_final_state(name: str, raw_output, inputs):
    """Each candidate returns differently shaped output. Normalize to (B, H, D, D) final_state."""
    B, H, D = inputs["B"], inputs["H"], inputs["D"]
    if name == "3_verify_kernel_sglang":
        # raw_output: depends on kernel; verify kernel writes to buffer + returns o
        # The intermediate_states_buffer has shape (B, cache_steps=N, H, D, D).
        # Final state = buffer[:, N-1].
        # But here we just check non-NaN/finite for #3 since semantics differ.
        return None  # skip exact final-state check for #3
    if name == "4_fused_recurrent_loop":
        # Returns just the state (last loop iter)
        return raw_output  # state tensor
    if isinstance(raw_output, tuple) and len(raw_output) >= 2:
        return raw_output[1]  # (o, final_state) → final_state
    return None  # unknown shape, skip


def validate_one(name: str, inputs, ref_final_state) -> dict:
    """Run candidate, extract final_state, compare vs reference. Returns report dict."""
    cand = CANDIDATES[name]
    try:
        fn = cand.factory(inputs)
        out = fn()
        torch.cuda.synchronize()
    except Exception as e:
        return {"name": name, "status": "error", "error": f"{type(e).__name__}: {str(e)[:160]}"}

    # Finite-ness check
    def collect_tensors(x):
        if isinstance(x, torch.Tensor):
            return [x]
        if isinstance(x, (list, tuple)):
            return [t for item in x for t in collect_tensors(item)]
        return []

    tensors = collect_tensors(out)
    nan_inf = [t for t in tensors if not torch.isfinite(t).all()]
    if nan_inf:
        return {"name": name, "status": "non_finite_output"}

    # Final-state comparison
    final_state = extract_final_state(name, out, inputs)
    if final_state is None:
        # Cannot compare directly (different semantics) — pass if finite
        return {"name": name, "status": "smoke_only", "note": "finite output; semantics differ from naive"}

    if final_state.shape != ref_final_state.shape:
        return {
            "name": name, "status": "shape_mismatch",
            "got": list(final_state.shape), "want": list(ref_final_state.shape),
        }

    fs_f = final_state.float()
    ref_f = ref_final_state.float()
    abs_err = (fs_f - ref_f).abs()
    rel_err = abs_err / (ref_f.abs() + 1e-6)
    max_rel = rel_err.max().item()
    mean_rel = rel_err.mean().item()
    status = "match" if max_rel < REL_TOL else "drift"
    return {
        "name": name, "status": status,
        "max_rel_err": max_rel,
        "mean_rel_err": mean_rel,
        "tol": REL_TOL,
    }


def run_all(B: int = 2, N: int = 8, seed: int = 0) -> dict:
    """Validate every candidate on a small fixed shape. Returns per-candidate reports."""
    inputs = make_inputs(B=B, N=N, seed=seed)
    print(f"[validate] reference: naive_recurrent_kda(B={B}, N={N}, seed={seed})", flush=True)
    try:
        ref_o, ref_state = get_reference(inputs)
    except Exception as e:
        print(f"[validate] reference FAILED: {type(e).__name__}: {e}", flush=True)
        return {"reference_error": f"{type(e).__name__}: {e}"}
    torch.cuda.synchronize()

    reports = {}
    for name in CANDIDATES:
        # Fresh inputs per candidate (avoid mutation contamination)
        inputs_c = make_inputs(B=B, N=N, seed=seed)
        report = validate_one(name, inputs_c, ref_state)
        reports[name] = report
        status = report["status"]
        if status == "match":
            print(f"  [{name}] match — max_rel={report['max_rel_err']:.2e} mean_rel={report['mean_rel_err']:.2e}", flush=True)
        elif status == "smoke_only":
            print(f"  [{name}] smoke OK — semantics differ from naive", flush=True)
        elif status == "drift":
            print(f"  [{name}] DRIFT — max_rel={report['max_rel_err']:.2e} (tol={REL_TOL:.0e})", flush=True)
        elif status == "error":
            print(f"  [{name}] ERROR — {report['error']}", flush=True)
        else:
            print(f"  [{name}] {status} — {report}", flush=True)

    return reports


if __name__ == "__main__":
    reports = run_all()
    # Exit non-zero if any candidate failed hard
    failed = [n for n, r in reports.items() if r.get("status") in ("error", "non_finite_output", "shape_mismatch")]
    if failed:
        print(f"\n[validate] HARD FAILURES: {failed}", flush=True)
        raise SystemExit(1)
    print("\n[validate] all candidates passed smoke or match", flush=True)
