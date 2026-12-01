"""KDA prefill under token-sharded context parallelism (state hand-off).

The packed extend stream is cut into ``C`` equal contiguous slices, one per CP
rank, and every rank runs all KDA heads on its slice. A request may span ranks;
its recurrence crosses a slice boundary through the affine map of each slice
piece, ``S_out = S_in @ T + E`` (state rows ``[V, K]`` per head, as the
FlashInfer pool stores them):

* pass A, one kernel call: every piece that starts a request runs with its
  real seed (outputs final); a piece that continues a request from the left
  *and* continues it to the right runs twice more, from zero with the real
  values (``E``) and from the identity with ``v = 0`` (``T``);
* each rank publishes one affine pair, for its last piece when the request
  continues right (``(exit, 0)`` when that piece started the request), and
  the pairs are all-gathered (``C x 2 x [H, V, K]`` fp32, length-independent);
* pass B: the piece continuing from the left runs from its entry state,
  ``S = fold(S @ T_j + E_j)`` over the ranks since its request started.

The short causal conv crosses boundaries with a ``conv_width - 1`` row halo.
Every rank returns the final recurrent and conv state of each request that ends
in its slice; the caller writes them (or their head shards) to the pools.

The kernel is any varlen prefill kernel with pool-indexed in-place states,
passed in as ``kda_call``; the identity trick needs ``V == K``.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

KDACall = Callable[..., torch.Tensor]
"""kda_call(q, k, v, g, beta, *, state, state_indices, cu_seqlens) -> [1, T, H, D]."""


@dataclass
class Piece:
    req: int
    lo: int  # local row range on this rank
    hi: int
    starts_req: bool
    ends_req: bool
    g_lo: int  # global packed offset of lo


@dataclass
class RankLayout:
    rank: int
    n_local: int
    pieces: List[Piece]
    # request -> first rank holding one of its tokens / its global packed start
    req_start_rank: Dict[int, int] = field(default_factory=dict)
    req_g0: Dict[int, int] = field(default_factory=dict)
    total: int = 0  # tokens in the packed extend

    @property
    def first(self) -> Optional[Piece]:
        return self.pieces[0] if self.pieces else None

    @property
    def last(self) -> Optional[Piece]:
        return self.pieces[-1] if self.pieces else None

    def continuing_in(self) -> Optional[Piece]:
        p = self.first
        return p if p is not None and not p.starts_req else None

    def publishes(self) -> bool:
        p = self.last
        return p is not None and not p.ends_req


def build_layouts(extend_lens: Sequence[int], cp_size: int) -> List[RankLayout]:
    """Equal contiguous slices of the packed stream (the tail is padding)."""
    total = sum(extend_lens)
    n_local = -(-total // cp_size)
    starts = [0]
    for n in extend_lens:
        starts.append(starts[-1] + n)
    req_start_rank = {
        i: starts[i] // n_local for i, n in enumerate(extend_lens) if n > 0
    }
    layouts = []
    for r in range(cp_size):
        lo_g, hi_g = r * n_local, min((r + 1) * n_local, total)
        pieces = []
        for i, n in enumerate(extend_lens):
            a, b = max(starts[i], lo_g), min(starts[i + 1], hi_g)
            if a < b:
                pieces.append(
                    Piece(i, a - lo_g, b - lo_g, a == starts[i], b == starts[i + 1], a)
                )
        layouts.append(
            RankLayout(
                r, n_local, pieces, req_start_rank, dict(enumerate(starts[:-1])), total
            )
        )
    return layouts


class CPComm:
    """The two collectives KDA-CP needs; tests substitute a recording fake."""

    def __init__(self, group=None):
        self.group = group

    def all_gather(self, x: torch.Tensor, world: int) -> torch.Tensor:
        import torch.distributed as dist

        out = x.new_empty((world, *x.shape))
        dist.all_gather_into_tensor(out, x.contiguous(), group=self.group)
        return out


@functools.lru_cache(maxsize=256)
def _cu_cached(lengths: tuple, device: str) -> torch.Tensor:
    out = torch.zeros(len(lengths) + 1, dtype=torch.int64)
    if lengths:
        out[1:] = torch.tensor(lengths, dtype=torch.int64).cumsum(0)
    return out.to(device)


def _cu(lengths: List[int], device) -> torch.Tensor:
    """cu_seqlens; every KDA layer of a forward reuses the same few tables."""
    return _cu_cached(tuple(int(x) for x in lengths), str(device))


@functools.lru_cache(maxsize=256)
def _span_index(spans: tuple, device: str) -> torch.Tensor:
    return torch.cat([torch.arange(a, b) for a, b in spans]).to(device)


def kda_cp_conv(
    mixed_qkv: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    layout: RankLayout,
    conv_seed: Dict[int, torch.Tensor],
    comm,
    world: int,
    split_size: int = 0,
    halo_rows: Optional[torch.Tensor] = None,
):
    """Causal depthwise conv + SiLU on this rank's rows, with the cross-rank halo.

    mixed_qkv: [n_local, C_dim] pre-conv rows (padding rows beyond the pieces
    are allowed). weight: [C_dim, W]. conv_seed[req]: [W-1, C_dim] window of
    the tokens before the request's extend (zeros for a fresh request).
    Returns (out [n_local, C_dim], conv_final {req: [W-1, C_dim]}); with
    ``split_size`` the output is instead three contiguous [n_local, split_size]
    planes (q, k, v), which the KDA kernel reads without a copy.
    """
    n_local, cdim = mixed_qkv.shape
    w = weight.shape[1]
    h = w - 1
    tails = None
    if halo_rows is None:
        tail = mixed_qkv.new_zeros((h, cdim))
        rows_here = max(0, min(n_local, layout.total - layout.rank * n_local))
        take = min(h, rows_here)
        if take:
            tail[h - take:] = mixed_qkv[rows_here - take:rows_here]
        tails = comm.all_gather(tail, world)  # [world, h, cdim]: rows ending each slice

    def slice_rows(j: int) -> int:
        return max(0, min(layout.n_local, layout.total - j * layout.n_local))

    def history(p: Piece) -> torch.Tensor:
        """The h pre-conv rows before piece p, in token order."""
        if p.starts_req:
            return conv_seed[p.req]
        # The piece starts this slice, so the rows before it end the previous
        # slices. Each tail holds a slice's last min(h, rows) rows; walk back
        # until h rows of the request, then fill from its seed window.
        need = min(h, p.g_lo - layout.req_g0[p.req])  # request rows wanted
        if halo_rows is not None:
            # The transport delivered the min(h, slice start) rows before it.
            rows = torch.cat([conv_seed[p.req], halo_rows[halo_rows.shape[0] - need:]], 0)
            return rows[-h:]
        parts, got, j = [], 0, layout.rank - 1
        while got < need and j >= 0:
            take = min(h, slice_rows(j), need - got)
            if take:
                parts.append(tails[j][h - take:])
                got += take
            j -= 1
        rows = torch.cat([conv_seed[p.req]] + parts[::-1], 0)
        return rows[-h:]

    conv_final = {}
    if not layout.pieces:
        z = torch.zeros_like(mixed_qkv)
        return (z.view(n_local, 3, -1).unbind(1) if split_size else z), conv_final
    hist = torch.stack([history(p) for p in layout.pieces])  # [n, h, cdim]
    for i, p in enumerate(layout.pieces):
        if p.ends_req:
            L = p.hi - p.lo
            tail_rows = mixed_qkv[max(p.lo, p.hi - h):p.hi]
            conv_final[p.req] = (
                torch.cat([hist[i][L:], tail_rows], 0) if L < h else tail_rows.clone()
            )
    lo, hi = layout.pieces[0].lo, layout.pieces[-1].hi
    try:
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
    except ImportError:  # pragma: no cover - reference path for standalone tests
        causal_conv1d_fn = None
    lens = [p.hi - p.lo for p in layout.pieces]
    if causal_conv1d_fn is not None and split_size:
        y = causal_conv1d_fn(
            mixed_qkv[lo:hi].transpose(0, 1),
            weight,
            bias,
            conv_states=hist.transpose(-1, -2),
            query_start_loc=_cu(lens, mixed_qkv.device).to(torch.int32),
            seq_lens_cpu=lens,
            cache_indices=torch.arange(len(lens), dtype=torch.int32, device=mixed_qkv.device),
            has_initial_state=torch.ones(len(lens), dtype=torch.bool, device=mixed_qkv.device),
            activation="silu",
            output_split_size=split_size,
        )  # [3, hi - lo, split_size]
        if lo == 0 and hi == n_local:
            return y.unbind(0), conv_final
        planes = y.new_zeros((3, n_local, split_size))
        planes[:, lo:hi] = y
        return planes.unbind(0), conv_final
    out = torch.zeros_like(mixed_qkv)
    if causal_conv1d_fn is not None:
        # One varlen launch over the pieces; scratch windows seed each piece
        # (the kernel writes the final windows back into the scratch).
        y = causal_conv1d_fn(
            mixed_qkv[lo:hi].transpose(0, 1),
            weight,
            bias,
            conv_states=hist.transpose(-1, -2),
            query_start_loc=_cu(lens, mixed_qkv.device).to(torch.int32),
            seq_lens_cpu=lens,
            cache_indices=torch.arange(len(lens), dtype=torch.int32, device=mixed_qkv.device),
            has_initial_state=torch.ones(len(lens), dtype=torch.bool, device=mixed_qkv.device),
            activation="silu",
        )
        out[lo:hi] = y.transpose(0, 1)
        return out, conv_final
    for i, p in enumerate(layout.pieces):
        x = torch.cat([hist[i], mixed_qkv[p.lo:p.hi]], 0)  # [h + L, cdim]
        y = F.conv1d(
            x.t().unsqueeze(0).float(), weight.float().unsqueeze(1), None, groups=cdim
        )[0].t()
        if bias is not None:
            y = y + bias.float()
        out[p.lo:p.hi] = F.silu(y).to(out.dtype)
    if split_size:
        return tuple(t.contiguous() for t in out.view(n_local, 3, -1).unbind(1)), conv_final
    return out, conv_final


def _varlen_call(kda_call, q, k, v, g, beta, states, lengths):
    """One kernel call over pseudo-sequences with fp32 scratch states.

    Kernels route calls with no more tokens than sequences to decode paths
    that refuse fp32 states; a dummy zero sequence keeps them on prefill.
    """
    device = q.device
    n_tok = q.shape[1]
    if n_tok <= len(lengths):
        pad = len(lengths) - n_tok + 2  # tokens > sequences after the pad
        z = lambda t: torch.cat([t, t.new_zeros((1, pad, *t.shape[2:]))], 1)
        q, k, v, g, beta = map(z, (q, k, v, g, beta))
        states = torch.cat([states, states.new_zeros((1, *states.shape[1:]))], 0)
        lengths = list(lengths) + [pad]
    out = kda_call(
        q, k, v, g, beta,
        state=states,
        state_indices=torch.arange(len(lengths), dtype=torch.int32, device=device),
        cu_seqlens=_cu(list(lengths), device),
    )
    return out[:, :n_tok], states


SINGLE_LAUNCH_MAX_ROWS = int(__import__("os").environ.get("SGLANG_KDA_CP_SINGLE_LAUNCH_ROWS", "4096"))
_SEED_CACHE: Dict[tuple, torch.Tensor] = {}


def _seed_zero(H: int, D: int, device, n: int = 1) -> torch.Tensor:
    key = ("zero", H, D, str(device), n)
    if key not in _SEED_CACHE:
        _SEED_CACHE[key] = torch.zeros(n, H, D, D, device=device)
    return _SEED_CACHE[key]


def _seed_eye(H: int, D: int, device) -> torch.Tensor:
    key = ("eye", H, D, str(device))
    if key not in _SEED_CACHE:
        _SEED_CACHE[key] = torch.eye(D, device=device).expand(1, H, D, D).contiguous()
    return _SEED_CACHE[key]


def kda_cp_recurrence(
    kda_call: KDACall,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    layout: RankLayout,
    seed: Dict[int, torch.Tensor],
    comm,
    world: int,
):
    """This rank's KDA outputs [1, n_local, H, D] and {req: final state [H, V, K]}.

    seed[req]: fp32 [H, V, K] entry state of each request starting on this rank
    (zeros for a fresh request).

    Every kernel run happens before the hand-off. The output is affine in the
    entry state: with ``S_t = X @ M_t + E_t``, ``o_t = S_t q_t`` splits into
    the zero-seeded run's output plus ``X (M_t q_t)``, and ``M_t q_t`` is what
    the identity-seeded ``v = 0`` run outputs. The piece continuing from the
    left therefore finishes with one small batched GEMM once ``X`` is known.
    """
    device = q.device
    H, D = v.shape[2], v.shape[3]
    assert k.shape[-1] == D, "the identity trick needs V == K"
    out = torch.empty_like(v)
    covered = layout.pieces[-1].hi if layout.pieces else 0
    if covered < out.shape[1]:
        out[:, covered:].zero_()  # padding rows past the last piece
    finals: Dict[int, torch.Tensor] = {}
    cont = layout.continuing_in()

    spans, kinds, states = [], [], []
    for p in layout.pieces:
        if p.starts_req:
            spans.append((p.lo, p.hi))
            kinds.append(("real", p))
            states.append(seed[p.req].float())
    if cont is not None:
        spans += [(cont.lo, cont.hi), (cont.lo, cont.hi)]
        kinds += [("E", cont), ("T", cont)]
        states += [
            torch.zeros(H, D, D, device=device),
            torch.eye(D, device=device).expand(H, D, D),
        ]
    pub = torch.zeros(2, H, D, D, device=device)
    E = T = oE = oT = None
    if len(spans) == 2 and kinds[0][0] == "E":
        # The common case: the slice is one piece of one request. Long slices
        # take two launches on the same inputs (no copies): from zero with v,
        # from I with v = 0. Short slices are host-bound, so they take one
        # launch over a copied pair of pseudo-sequences instead.
        sl = slice(cont.lo, cont.hi)
        L = cont.hi - cont.lo
        qs, ks, vs, gs, bs = (t[:, sl] for t in (q, k, v, g, beta))
        if L > SINGLE_LAUNCH_MAX_ROWS:
            oE, stE = _varlen_call(
                kda_call, qs, ks, vs, gs, bs, _seed_zero(H, D, device, 1).clone(), [L]
            )
            oT, stT = _varlen_call(
                kda_call, qs, ks, torch.zeros_like(vs), gs, bs,
                _seed_eye(H, D, device).clone(), [L],
            )
            E, T = stE[0], stT[0]
        else:
            dup = lambda t: torch.cat([t, t], 1)
            va = vs.new_empty((1, 2 * L, *vs.shape[2:]))
            va[:, :L].copy_(vs)
            va[:, L:].zero_()
            st0 = torch.cat([_seed_zero(H, D, device, 1), _seed_eye(H, D, device)], 0)
            oa, st = _varlen_call(
                kda_call, dup(qs), dup(ks), va, dup(gs), dup(bs), st0, [L, L]
            )
            oE, oT, E, T = oa[:, :L], oa[:, L:], st[0], st[1]
        if not cont.ends_req:
            pub[0], pub[1] = E, T
        spans = []
    if spans:
        idx = _span_index(tuple(spans), str(device))
        qa, ka, ga, ba = (t.index_select(1, idx) for t in (q, k, g, beta))
        va = v.index_select(1, idx)
        if cont is not None:  # the T run is last: zero its values
            va[:, va.shape[1] - (cont.hi - cont.lo):].zero_()
        oa, st = _varlen_call(
            kda_call, qa, ka, va, ga, ba,
            torch.stack(states).contiguous(), [b - a for a, b in spans],
        )
        row = 0
        for i, ((a, b), (kind, p)) in enumerate(zip(spans, kinds)):
            if kind == "real":
                out[:, a:b] = oa[:, row:row + b - a]
                if p.ends_req:
                    finals[p.req] = st[i]
                elif p is layout.last:
                    pub[0] = st[i]  # (exit, T = 0)
            elif kind == "E":
                E, oE = st[i], oa[:, row:row + b - a]
            else:
                T, oT = st[i], oa[:, row:row + b - a]
            row += b - a
        if cont is not None and not cont.ends_req:
            pub[0], pub[1] = E, T

    gathered = comm.all_gather(pub, world)  # [world, 2, H, V, K]

    if cont is not None:
        X = torch.zeros(H, D, D, device=device)
        for j in range(layout.req_start_rank[cont.req], layout.rank):
            X = torch.baddbmm(gathered[j, 0], X, gathered[j, 1])
        # o = oE + X (M q): per head [L, K] @ [K, V], on tensor cores in bf16
        # with fp32 accumulation (the correction is rounded to bf16 like o).
        corr = torch.bmm(
            oT[0].transpose(0, 1), X.transpose(1, 2).to(oT.dtype)
        ).transpose(0, 1)
        out[0, cont.lo:cont.hi] = oE[0] + corr
        if cont.ends_req:
            finals[cont.req] = torch.baddbmm(E, X, T)
    return out, finals


# ---------------------------------------------------------------------------
# Interleave CP rows <-> contiguous KDA slices.
#
# Interleave CP gives rank r the packed tokens r, r + C, r + 2C, ... (local row
# i holds token i*C + r), padded to a common row count. KDA CP wants rank s to
# hold the contiguous tokens [s*n, (s+1)*n), n = ceil(T / C). Rank r's rows
# bound for each s form one contiguous run, so the send side needs no
# permutation; the receive side interleaves its C sources by token position.


@dataclass
class TransportPlan:
    # contiguous -> interleave (this rank's slice rows only)
    send_splits: List[int]
    recv_splits: List[int]
    recv_pos: torch.Tensor  # contiguous slice position of each received row
    n_contig: int  # rows of this rank's contiguous slice
    n_local: int  # valid interleave rows on this rank
    n_local_padded: int
    # interleave -> contiguous, extended by the `halo` tokens before the slice
    # (the short conv's window), which may come from a rank further back
    halo: int = 0
    in_send_index: Optional[torch.Tensor] = None
    in_send_splits: Optional[List[int]] = None
    in_recv_splits: Optional[List[int]] = None
    in_recv_pos: Optional[torch.Tensor] = None
    n_contig_max: int = 0  # rows of the longest slice, ceil(T / C)


def _interleave_rows_in(r: int, lo: int, hi: int, C: int, valid: int) -> range:
    """Local rows i of interleave rank r whose token i*C + r lies in [lo, hi)."""
    i0 = max(0, -(-(lo - r) // C))
    i1 = min(valid, max(0, -(-(hi - r) // C)))
    return range(i0, max(i0, i1))


def build_transport_plan(
    total_tokens: int, C: int, rank: int, per_rank_valid: Sequence[int],
    n_local_padded: int, device, halo: int = 0,
) -> TransportPlan:
    n = -(-total_tokens // C)
    bounds = [(s * n, min((s + 1) * n, total_tokens)) for s in range(C)]
    # Inbound ranges carry each non-empty slice's preceding `halo` tokens.
    ext = [
        (max(0, lo - halo) if hi > lo else lo, hi) for lo, hi in bounds
    ]
    send = [len(_interleave_rows_in(rank, lo, hi, C, per_rank_valid[rank]))
            for lo, hi in bounds]
    lo, hi = bounds[rank]
    recv, pos = [], []
    for r in range(C):
        rows = _interleave_rows_in(r, lo, hi, C, per_rank_valid[r])
        recv.append(len(rows))
        pos.extend(i * C + r - lo for i in rows)
    in_rows = [_interleave_rows_in(rank, a, b, C, per_rank_valid[rank]) for a, b in ext]
    elo, ehi = ext[rank]
    in_recv, in_pos = [], []
    for r in range(C):
        rows = _interleave_rows_in(r, elo, ehi, C, per_rank_valid[r])
        in_recv.append(len(rows))
        in_pos.extend(i * C + r - elo for i in rows)
    to = lambda xs: torch.tensor(xs, dtype=torch.long).to(device, non_blocking=True)
    return TransportPlan(
        send, recv, to(pos), max(0, hi - lo), per_rank_valid[rank], n_local_padded,
        halo=lo - elo,
        in_send_index=to([i for rows in in_rows for i in rows]),
        in_send_splits=[len(rows) for rows in in_rows],
        in_recv_splits=in_recv,
        in_recv_pos=to(in_pos),
        n_contig_max=n,
    )


def interleave_to_contiguous(x: torch.Tensor, plan: TransportPlan, group) -> torch.Tensor:
    """This rank's slice, preceded by its `plan.halo` window rows."""
    import torch.distributed as dist

    assert x.shape[0] >= plan.n_local == sum(plan.send_splits), (
        "KDA CP transport: local rows do not match the interleave metadata",
        tuple(x.shape), plan.n_local, plan.n_local_padded, plan.send_splits,
        plan.recv_splits,
    )
    recv = x.new_empty((sum(plan.in_recv_splits), *x.shape[1:]))
    dist.all_to_all_single(
        recv, x.index_select(0, plan.in_send_index), plan.in_recv_splits,
        plan.in_send_splits, group=group,
    )
    out = x.new_empty((plan.halo + plan.n_contig, *x.shape[1:]))
    return out.index_copy_(0, plan.in_recv_pos, recv)


def contiguous_to_interleave(y: torch.Tensor, plan: TransportPlan, group) -> torch.Tensor:
    import torch.distributed as dist

    out = y.new_zeros((plan.n_local_padded, *y.shape[1:]))
    dist.all_to_all_single(
        out[: plan.n_local], y.index_select(0, plan.recv_pos).contiguous(),
        plan.send_splits, plan.recv_splits, group=group,
    )
    return out


# ---------------------------------------------------------------------------
# Deferred final-state writes. Each layer's final states are summed over the CP
# group asynchronously; the write into the replicated pools runs when the next
# KDA layer starts (a whole MLA/MoE block later) or when the forward ends.

_PENDING: List[tuple] = []


def warm_cp_collectives(cp_group) -> None:
    """Initialize the CP group's NCCL communicator and every collective KDA CP
    issues on it (all-gather, all-to-all, reduce-scatter, async
    reduce-scatter) at load time. torch creates the communicator and its
    buffers lazily on first use; under a high --mem-fraction-static that first
    use, mid-serving, finds no memory left outside the KV pool and NCCL fails
    with "unhandled cuda error". Warming before the KV pool is sized counts
    those buffers as used memory instead."""
    import torch.distributed as dist

    group = cp_group.device_group
    world = dist.get_world_size(group)
    if world <= 1:
        return
    dev = torch.device("cuda", torch.cuda.current_device())
    x = torch.ones(world * 8, 128, device=dev, dtype=torch.bfloat16)
    out = torch.empty(world * world * 8, 128, device=dev, dtype=torch.bfloat16)
    dist.all_gather_into_tensor(out, x, group=group)
    y = torch.empty_like(x)
    dist.all_to_all_single(y, x, group=group)
    # Uneven splits take the same grouped send/recv path the transport uses:
    # every rank sends peer j (j % 2 + 1) rows, so it receives (rank % 2 + 1)
    # from each peer.
    rank = dist.get_rank(group)
    send = [j % 2 + 1 for j in range(world)]
    recv = torch.empty(world * (rank % 2 + 1), 128, device=dev, dtype=torch.bfloat16)
    dist.all_to_all_single(
        recv, x[: sum(send)], output_split_sizes=[rank % 2 + 1] * world,
        input_split_sizes=send, group=group,
    )
    mine = torch.empty(8, 128, device=dev, dtype=torch.bfloat16)
    dist.reduce_scatter_tensor(mine, x, group=group, async_op=True).wait()
    f = torch.ones(world * 8, 128, device=dev, dtype=torch.float32)
    dist.all_gather_into_tensor(
        torch.empty(world * world * 8, 128, device=dev, dtype=torch.float32), f, group=group
    )
    cp_group.reduce_scatter_tensor(mine, x)
    torch.cuda.synchronize()


def defer_final_states(work, apply) -> None:
    drain_final_states()
    _PENDING.append((work, apply))


def drain_final_states() -> None:
    while _PENDING:
        work, apply = _PENDING.pop(0)
        work.wait()
        apply()


# ---------------------------------------------------------------------------
# Opt-in per-stage timing (SGLANG_KDA_CP_TIMING=1): CUDA events around each
# stage, logged once per KDA layer for the first forwards that use them.

import os as _os

_TIMING = _os.environ.get("SGLANG_KDA_CP_TIMING", "0") == "1"
_TIMING_LEFT = [int(_os.environ.get("SGLANG_KDA_CP_TIMING_LAYERS", "96"))]


class StageTimer:
    def __init__(self, tag: str):
        self.on = _TIMING and _TIMING_LEFT[0] > 0
        self.tag, self.marks = tag, []

    def mark(self, name: str):
        if self.on:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self.marks.append((name, ev))

    def done(self, extra: str = ""):
        if not self.on or len(self.marks) < 2:
            return
        _TIMING_LEFT[0] -= 1
        torch.cuda.synchronize()
        parts = [
            f"{n}={a.elapsed_time(b):.3f}"
            for (_, a), (n, b) in zip(self.marks, self.marks[1:])
        ]
        import logging

        logging.getLogger(__name__).warning(
            "KDA CP timing %s %s %s", self.tag, " ".join(parts), extra
        )

