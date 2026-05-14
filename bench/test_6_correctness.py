import pytest

torch = pytest.importorskip("torch")
F = pytest.importorskip("torch.nn.functional")

from fla.ops.kda.append_prefill import append_prefill_kda  # noqa: E402
from fla.ops.kda.gate import naive_kda_gate  # noqa: E402
from fla.ops.kda.naive import naive_recurrent_kda  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="append_prefill_kda requires CUDA")


def _layout_state(x: torch.Tensor, transpose_state_layout: bool) -> torch.Tensor:
    if transpose_state_layout:
        return x.transpose(-1, -2).contiguous()
    return x.contiguous()


def _logical_state(x: torch.Tensor, transpose_state_layout: bool) -> torch.Tensor:
    if transpose_state_layout:
        return x.transpose(-1, -2).contiguous()
    return x.contiguous()


def _make_case(
    *,
    n_seq: int,
    steps: int,
    h: int,
    hv: int,
    k_dim: int,
    v_dim: int,
    seed: int,
):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    dtype = torch.bfloat16

    q = torch.randn(n_seq, steps, h, k_dim, device=device, dtype=dtype)
    k = torch.randn(n_seq, steps, h, k_dim, device=device, dtype=dtype)
    v = torch.randn(n_seq, steps, hv, v_dim, device=device, dtype=dtype)
    a = torch.randn(n_seq, steps, hv, k_dim, device=device, dtype=dtype)
    b = torch.randn(n_seq, steps, hv, device=device, dtype=dtype)
    A_log = torch.log(torch.rand(hv, device=device, dtype=torch.float32) * 2 + 0.5)
    dt_bias = torch.randn(hv * k_dim, device=device, dtype=torch.float32) * 0.2

    return q, k, v, a, b, A_log, dt_bias


def _flatten_varlen(*xs: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return tuple(x.reshape(1, x.shape[0] * x.shape[1], *x.shape[2:]).contiguous() for x in xs)


def _reference_append_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state_pool: torch.Tensor,
    initial_state_indices: torch.Tensor,
    intermediate_state_indices: torch.Tensor,
    cache_slots: int,
    cache_steps: int,
    retrieve_parent_token: torch.Tensor | None = None,
):
    n_seq, steps = q.shape[:2]
    hv, k_dim, v_dim = initial_state_pool.shape[1:]
    q_norm = F.normalize(q.float(), p=2, dim=-1)
    k_norm = F.normalize(k.float(), p=2, dim=-1)
    g = naive_kda_gate(a.float(), A_log, dt_bias)
    beta = torch.sigmoid(b.float())

    ref_out = torch.empty_like(v)
    ref_cache = torch.full(
        (cache_slots, cache_steps, hv, k_dim, v_dim),
        -777.0,
        device=q.device,
        dtype=torch.float32,
    )
    ref_state_pool = initial_state_pool.clone()

    for i in range(n_seq):
        slot = int(initial_state_indices[i].item())
        cache_slot = int(intermediate_state_indices[i].item())
        current_state = initial_state_pool[slot].unsqueeze(0).clone()
        seq_states: list[torch.Tensor] = []
        for t in range(steps):
            if retrieve_parent_token is not None and t != 0:
                parent = int(retrieve_parent_token[i, t].item())
                parent_state = seq_states[parent].unsqueeze(0)
            else:
                parent_state = current_state

            out_t, next_state = naive_recurrent_kda(
                q=q_norm[i:i + 1, t:t + 1],
                k=k_norm[i:i + 1, t:t + 1],
                v=v[i:i + 1, t:t + 1],
                g=g[i:i + 1, t:t + 1],
                beta=beta[i:i + 1, t:t + 1],
                initial_state=parent_state,
                output_final_state=True,
            )
            ref_out[i:i + 1, t:t + 1] = out_t
            seq_states.append(next_state.squeeze(0))
            if cache_slot >= 0:
                ref_cache[cache_slot, t] = next_state.squeeze(0)
            current_state = next_state
        ref_state_pool[slot] = current_state.squeeze(0)

    return ref_out, ref_cache, ref_state_pool


@pytest.mark.parametrize("transpose_state_layout", [False, True])
def test_append_prefill_kda_linear_chain_matches_naive(transpose_state_layout):
    n_seq, steps, h, hv, k_dim, v_dim = 2, 4, 2, 4, 16, 16
    q, k, v, a, b, A_log, dt_bias = _make_case(
        n_seq=n_seq,
        steps=steps,
        h=h,
        hv=hv,
        k_dim=k_dim,
        v_dim=v_dim,
        seed=6,
    )
    q_flat, k_flat, v_flat, a_flat, b_flat = _flatten_varlen(q, k, v, a, b)
    cu_seqlens = torch.arange(0, (n_seq + 1) * steps, step=steps, device=q.device, dtype=torch.int32)

    state_slots = 5
    cache_slots = 3
    initial_logical = torch.randn(state_slots, hv, k_dim, v_dim, device=q.device, dtype=torch.float32)
    initial_indices = torch.tensor([2, 0], device=q.device, dtype=torch.int32)
    intermediate_indices = torch.tensor([1, -1], device=q.device, dtype=torch.int32)
    ref_out, ref_cache, _ = _reference_append_prefill(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        initial_logical,
        initial_indices,
        intermediate_indices,
        cache_slots,
        steps,
    )

    state_source = _layout_state(initial_logical, transpose_state_layout)
    original_state_source = state_source.clone()
    intermediate_buffer = torch.full(
        (cache_slots, steps, hv, *((v_dim, k_dim) if transpose_state_layout else (k_dim, v_dim))),
        -777.0,
        device=q.device,
        dtype=torch.float32,
    )

    out = append_prefill_kda(
        q_flat,
        k_flat,
        v_flat,
        a_flat,
        b_flat,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state_source=state_source,
        initial_state_indices=initial_indices,
        cu_seqlens=cu_seqlens,
        intermediate_states_buffer=intermediate_buffer,
        intermediate_state_indices=intermediate_indices,
        cache_steps=steps,
        disable_state_update=True,
        transpose_state_layout=transpose_state_layout,
    )

    torch.testing.assert_close(out.reshape_as(ref_out), ref_out, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(state_source, original_state_source, rtol=0, atol=0)
    torch.testing.assert_close(
        _logical_state(intermediate_buffer, transpose_state_layout),
        ref_cache,
        rtol=5e-3,
        atol=5e-3,
    )


@pytest.mark.parametrize("transpose_state_layout", [False, True])
def test_append_prefill_kda_tree_parent_and_state_update(transpose_state_layout):
    n_seq, steps, h, hv, k_dim, v_dim = 1, 4, 2, 2, 16, 32
    q, k, v, a, b, A_log, dt_bias = _make_case(
        n_seq=n_seq,
        steps=steps,
        h=h,
        hv=hv,
        k_dim=k_dim,
        v_dim=v_dim,
        seed=162,
    )
    q_flat, k_flat, v_flat, a_flat, b_flat = _flatten_varlen(q, k, v, a, b)
    cu_seqlens = torch.tensor([0, steps], device=q.device, dtype=torch.int32)
    retrieve_parent_token = torch.tensor([[0, 0, 1, 1]], device=q.device, dtype=torch.int32)

    state_slots = 3
    cache_slots = 2
    initial_logical = torch.randn(state_slots, hv, k_dim, v_dim, device=q.device, dtype=torch.float32)
    initial_indices = torch.tensor([1], device=q.device, dtype=torch.int32)
    intermediate_indices = torch.tensor([0], device=q.device, dtype=torch.int32)
    ref_out, ref_cache, ref_state_pool = _reference_append_prefill(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        initial_logical,
        initial_indices,
        intermediate_indices,
        cache_slots,
        steps,
        retrieve_parent_token=retrieve_parent_token,
    )

    state_source = _layout_state(initial_logical, transpose_state_layout)
    intermediate_buffer = torch.full(
        (cache_slots, steps, hv, *((v_dim, k_dim) if transpose_state_layout else (k_dim, v_dim))),
        -777.0,
        device=q.device,
        dtype=torch.float32,
    )

    out = append_prefill_kda(
        q_flat,
        k_flat,
        v_flat,
        a_flat,
        b_flat,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state_source=state_source,
        initial_state_indices=initial_indices,
        cu_seqlens=cu_seqlens,
        intermediate_states_buffer=intermediate_buffer,
        intermediate_state_indices=intermediate_indices,
        cache_steps=steps,
        retrieve_parent_token=retrieve_parent_token,
        disable_state_update=False,
        transpose_state_layout=transpose_state_layout,
    )

    torch.testing.assert_close(out.reshape_as(ref_out), ref_out, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(
        _logical_state(intermediate_buffer, transpose_state_layout),
        ref_cache,
        rtol=5e-3,
        atol=5e-3,
    )
    torch.testing.assert_close(
        _logical_state(state_source, transpose_state_layout),
        ref_state_pool,
        rtol=5e-3,
        atol=5e-3,
    )
