# Dedicated KDA Append-Prefill Kernel Design

## Scope

This note covers the design phase for a possible `fla/ops/kda/append_prefill.py`
kernel. The target use case is KDA target-verify / append-prefill: start from one
committed recurrent state per request, process a short draft segment, produce all
token outputs, and optionally cache the post-token recurrent state for each draft
position.

The implementation is intentionally gated. This document does not implement the
kernel.

## Source Evidence

- `naive_recurrent_kda` defines the reference recurrence: decay the state,
  apply the delta update, then read output from the updated state
  (`fla/ops/kda/naive.py:59-63`).
- The current FLA recurrent kernel already has continuous-batching and
  spec-decoding hooks through `ssm_state_indices` and `num_accepted_tokens`
  (`fla/ops/kda/fused_recurrent.py:19-28`, `fla/ops/kda/fused_recurrent.py:122-138`,
  `fla/ops/kda/fused_recurrent.py:195-210`), but the public wrapper does not expose
  those internal arguments (`fla/ops/kda/fused_recurrent.py:328-451`).
- The FLA chunk path computes a chunk-local WY representation, runs a chunk state
  update, and then computes outputs from chunk states (`fla/ops/kda/chunk_fwd.py:43-126`).
  It can return chunk-boundary intermediate states in inference mode
  (`fla/ops/kda/chunk.py:95-98`, `fla/ops/kda/chunk.py:251-278`), but those are not
  per-token target-verify snapshots.
- The production verify contract in the sibling serving tree caches every
  post-token state into `intermediate_states_buffer` and supports tree-parent
  reloads from that buffer (`../sglang_work/sglang/python/sglang/srt/layers/attention/fla/fused_sigmoid_gating_recurrent.py:121-144`,
  `../sglang_work/sglang/python/sglang/srt/layers/attention/fla/fused_sigmoid_gating_recurrent.py:202-214`).
- SGLang's KDA verify path currently routes through a target-verify dispatcher
  that passes `intermediate_states_buffer`, `intermediate_state_indices`,
  `cache_steps`, and `retrieve_parent_token` into the verify kernel
  (`../sglang_work/sglang/python/sglang/srt/layers/attention/linear/kda_backend.py:237-292`,
  `../sglang_work/sglang/python/sglang/srt/layers/attention/linear/kernels/kda_triton.py:83-122`).

## Recurrence and Required Contract

For each sequence `n`, value head `hv`, and token step `t`, the mathematical state
is a `K x V` matrix:

```text
S_pre_t = diag(exp(g_t)) * S_parent_t
u_t = beta_t * (v_t - k_t^T S_pre_t)
S_t = S_pre_t + k_t u_t^T
o_t = q_t^T S_t
```

For a linear draft chain, `S_parent_t` is `S_{t-1}` and `S_parent_0` is the
committed state. For EAGLE-style tree verification, token `t` may instead load a
parent state from `intermediate_states_buffer[cache_idx, parent[t]]`. The kernel
must therefore support both:

- `retrieve_parent_token is None`: one sequential chain per sequence.
- `retrieve_parent_token is not None`: before token `t > 0`, reload the parent
  snapshot from the intermediate buffer, then run the same one-token update.

The buffer write contract should match the serving verify kernel:

```text
cache_idx = intermediate_state_indices[n]
intermediate_states_buffer[cache_idx, t, hv, :, :] = S_t
```

The physical state layout must be explicit. The serving kernel stores with the
`V, K` stride order used by its state pool, while `naive_recurrent_kda` uses
logical `K, V`. The append-prefill API should accept `transpose_state_layout`
or otherwise document one fixed layout. For SGLang compatibility, the first
implementation should support the transposed `V, K` state pool path.

## Algorithm Options

### Option A: Dedicated Recurrent Append-Prefill

This is a single Triton launch per layer. Each program owns one `(sequence,
value_head, V-block)` tile, keeps a `K x BV` state tile in fp32 registers, loops
over `T` draft tokens, writes `o_t`, and writes each post-token state snapshot
when `intermediate_states_buffer` is provided.

This is essentially the production verify-kernel shape specialized for KDA and
for append-prefill. It should fuse:

- optional q/k L2 normalization,
- KDA gate computation from `A_log`, `dt_bias`, and raw `a`,
- beta sigmoid from raw `b`,
- recurrent state update,
- output write,
- intermediate state snapshot write,
- optional tree-parent reload.

Expected implementation shape:

```python
append_prefill_kda(
    q, k, v, a, b,
    *,
    A_log,
    dt_bias,
    initial_state_source,
    initial_state_indices,
    cu_seqlens,
    intermediate_states_buffer=None,
    intermediate_state_indices=None,
    cache_steps=None,
    retrieve_parent_token=None,
    disable_state_update=True,
    use_qk_l2norm_in_kernel=True,
    use_beta_sigmoid_in_kernel=True,
    transpose_state_layout=True,
    out=None,
)
```

Recommended tile defaults for the Kimi Linear verify shape:

- `BK = next_power_of_2(K)`, with production target `K = 128`.
- `BV = 32` initially. `BV = 64` should be tried only if register pressure is
  acceptable.
- grid = `(ceil(V / BV), N_seq * HV)`.
- specialize on `T` through `do_not_specialize=["T"]` only if CUDA graph replay
  requires it. Otherwise, specializing `T in {4, 8, 16, 32, 64}` can remove loop
  overhead and branches.

### Option B: Small-N WY / Parallel-Scan Append-Prefill

This follows the chunk formulation: build the lower-triangular token-token
interaction matrices, solve for the corrected values, compute outputs from the
initial state plus local updates, then materialize per-token states.

This is theoretically attractive because it exposes dot products over the token
dimension. In this workload it is not the first implementation choice:

- `N` is usually small, so the token-token matrices are tiny and do not amortize
  setup well.
- The verify contract still requires `N` full state snapshot writes.
- Tree-parent reloads break the simple linear prefix structure.
- Fusing the triangular solve, output computation, and all state snapshots into
  one kernel would be register-heavy; splitting them adds launches and HBM round
  trips.

Use this only if the gate decision explicitly targets wide drafts (`N >= 64`) or
if later data shows the recurrent kernel saturates compute rather than launch
and state writes.

## Algorithm Choice

Choose Option A for any Phase 6.I prototype: a KDA-only, register-resident,
single-launch recurrent append-prefill kernel with the production intermediate
state contract.

Do not start with the small-N WY formulation. It is the more interesting research
kernel, but it has a worse risk/reward ratio for the current verify region. The
current serving verify kernel already proves that a recurrent per-token update
with per-token state caching is fast at `N <= 32`; a dedicated FLA version can
mostly remove generic dispatch and unused branches, not change the asymptotic
floor.

## Performance Floor

Assumptions for the common Kimi Linear shape:

- `H = HV = 32`, `K = V = 128`.
- state dtype is fp32 in the serving state pool, so one per-layer state snapshot
  is `32 * 128 * 128 * 4 = 2,097,152` bytes, or 2 MiB.
- B200 HBM bandwidth is treated as 8 TB/s per GPU. The official DGX B200 page
  lists 64 TB/s total HBM bandwidth for eight B200 GPUs:
  https://www.nvidia.com/en-us/data-center/dgx-b200/

Mandatory HBM traffic per layer, ignoring small q/k/v/g/beta/output tensors:

| Shape | Snapshot writes | Initial reads | HBM floor at 8 TB/s |
|---|---:|---:|---:|
| `B=1, N=16` | 32 MiB | 2 MiB | about 0.005 ms |
| `B=4, N=16` | 128 MiB | 8 MiB | about 0.018 ms |
| `B=16, N=64` | 2048 MiB | 32 MiB | about 0.27 ms |

The arithmetic floor is lower for small shapes. A recurrent update needs roughly
three `K x V` passes per head per token plus decay and gate work, or about
3-4 million scalar operations per token per layer at the production shape. At
`B=1, N=16`, this is only around 60 million operations per layer, so launch
latency and state writes dominate. At `B=16, N=64`, the arithmetic becomes large
enough to matter, but the 2 GiB snapshot write is still a hard floor.

The practical launch floor matters more than the raw HBM floor. The current v2
microbench note reports the production verify kernel at about 0.059 ms for
`N=16, B=1-4`, and about 0.510 ms for `N=64, B=16`
(`../lad_devlog/notes/2026-05-12-task2-microbench.md`). That means:

- At `N=16, B=1`, a new dedicated append-prefill kernel has little room below
  the current verify path. A realistic lower bound is one warm Triton launch
  plus the required snapshot stores, roughly 0.03-0.06 ms per layer.
- At `N=64, B=16`, the best theoretical improvement over the current verify
  kernel is limited by the 0.27 ms HBM floor. A perfect kernel would be at most
  about 1.9x faster than the current 0.510 ms point, before accounting for
  arithmetic and register pressure.
- Relative to production-path `chunk_kda`, the recurrent append-prefill family
  remains structurally favored in the current verify region because it avoids
  chunk precompute and chunk-state machinery.

## Engineering Scope

Conservative estimate for Option A:

- `fla/ops/kda/append_prefill.py`: 450-650 LOC.
- `fla/ops/kda/__init__.py` export and import plumbing: under 10 LOC.
- `bench/test_6_correctness.py`: 250-400 LOC.
- Optional tree-parent and transposed-layout coverage may add 100-200 LOC.

Expected total: 700-1,100 LOC.

Backend choice: Triton first. CUDA/CUTLASS is not justified for Phase 6.I unless
the Triton prototype shows a clear launch-independent bottleneck and the target
shape is fixed. The existing FLA and SGLang kernels are already Triton-heavy, so
Triton also minimizes integration risk.

Expected time:

- 2-4 focused days for a KDA-only linear-chain recurrent prototype.
- 1-2 weeks for robust layout support, tree-parent support, padding behavior,
  and stable tests.
- 2-4+ weeks for a fused small-N WY kernel with meaningful autotuning.

Autotune complexity for Option A should be modest:

- `BV in {32, 64}`.
- `num_warps in {1, 2, 4}`.
- `num_stages in {2, 3}`.
- separate cached configs for `K`, `V`, `HV`, `TRANSPOSE_STATE`, and
  `HAS_TREE_PARENT`.

Do not overfit to one `N` if CUDA graph capture needs replay across padded
verify batches. If the benchmark is only an offline candidate comparison,
specializing `T` is acceptable.

## Risks

- Numerical drift from gate placement. The reference expects `g` in log-space,
  while production verify usually passes raw `a` plus `A_log` and `dt_bias`.
  Tests must compare both pre-gated and in-kernel-gated paths.
- State layout mismatch. FLA defaults often use logical `K, V`; the serving
  verify contract uses a transposed physical layout. This is the easiest way to
  produce correct-looking outputs with broken state commits.
- Register pressure. A `128 x 32` fp32 state tile is already large. `BV=64` may
  spill badly. Tree-parent reload support adds pointer and branch pressure.
- Tree-parent semantics. For `retrieve_parent_token` paths, token `t` must load
  its parent state before the update. A linear-chain implementation can pass
  unit tests while still being wrong for top-k tree verification.
- Autotune divergence. FLA cache/autotune behavior can contaminate small-kernel
  timing if the benchmark does not precompile every cell before measurement.
- Padding and skipped slots. `intermediate_state_indices < 0` and cache indices
  for padded requests must not write into slot 0 by accident.
- API overlap with existing kernels. A thin clone of the production verify
  kernel may be useful as a FLA-native entry point, but it is unlikely to be a
  major production speedup over that kernel at `N <= 16`.

## Validation Plan

Correctness against `naive_recurrent_kda`:

1. Build small deterministic tensors for `B in {1, 2, 4}`, `N in {1, 4, 16}`,
   `H in {2, 4}`, `HV in {H, 2H}`, and `K, V in {16, 32, 128}`.
2. For pre-gated tests, pass `g = F.logsigmoid(raw_g)` into both the kernel and
   `naive_recurrent_kda`.
3. For in-kernel gate tests, compute the reference `g` with `naive_kda_gate` or
   `naive_kda_lowerbound_gate` (`fla/ops/kda/gate.py:26-69`) before calling
   `naive_recurrent_kda`.
4. Normalize q/k in the reference when `use_qk_l2norm_in_kernel=True`, matching
   the existing vLLM-style test pattern (`tests/ops/test_kda.py:428-438`,
   `tests/ops/test_kda.py:451-469`).
5. Compare outputs and final states with bf16 tolerance `5e-3`.
6. Fill untouched state-pool slots with a sentinel and assert they remain
   unchanged, matching the existing paged-state test style
   (`tests/ops/test_kda.py:379-388`, `tests/ops/test_kda.py:471-477`).

Intermediate buffer contract:

1. Allocate `intermediate_states_buffer` with at least two cache slots and fill
   untouched slots with a sentinel.
2. For a linear chain, run the reference recurrence token by token and store
   every `S_t`. Assert every cached token snapshot matches the reference in the
   selected physical layout.
3. For tree-parent mode, use a small parent map such as `[0, 0, 1, 1]`. Build
   the reference by loading the parent snapshot before each token update, then
   assert outputs and every cached state.
4. Test `intermediate_state_indices = -1` for at least one padded row and assert
   no intermediate writes occur for that row.
5. Test `disable_state_update=True` leaves `initial_state_source` unchanged, and
   `disable_state_update=False` writes the final state only to the selected
   cache index.
6. Test both logical `K, V` and transposed `V, K` layouts if both are exposed.
   If only one layout is implemented, the API must reject the other explicitly.

Suggested command once implemented:

```bash
pytest -q bench/test_6_correctness.py
```

## Gate Recommendation

Recommendation: refine the design before opening full implementation if the goal
is to beat the current production verify kernel at the normal `N <= 16` shape.
The most practical Phase 6.I implementation is a KDA-only recurrent
append-prefill kernel, but its expected gain over the current verify path is
small because the workload is already near the launch-plus-snapshot floor.

Proceed to implementation only if the benchmark explicitly needs candidate #6 as
a measured data point, or if the target shape is widened to `N >= 64` and tree
verification where the remaining headroom is more plausible.

## Primary References

- Kimi Linear technical report: https://arxiv.org/abs/2510.26692
- Mamba-2 / SSD paper: https://arxiv.org/abs/2405.21060
- RWKV-7 paper: https://arxiv.org/abs/2503.14456
- DGX B200 bandwidth reference: https://www.nvidia.com/en-us/data-center/dgx-b200/
