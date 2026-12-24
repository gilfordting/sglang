"""Debug check (SGLANG_SPEC_RANK_CHECK=N): every speculative step, all-gather each TP
rank's per-request inputs and outputs and compare them with rank 0.

At TP > 1 every rank decides on its own which draft tokens to accept, so the ranks
must compute bitwise-identical drafts and decisions. A difference anywhere (a
replicated layer on an irreproducible kernel, a rank-local random draw) shows here
first, named by component, long before the ranks' batches split and hang. Every step
with a difference is logged at once (first 50); totals every N steps. A collective
per step, so it is for test runs, not serving."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.environ import envs


def _row_bits(t: torch.Tensor, bs: int) -> torch.Tensor:
    """(bs, k) int64 that is equal across ranks iff the rows are bitwise equal."""
    if t.numel() % bs:
        # Not one row per request (a mixed batch): compare it whole, in every row.
        whole = _row_bits(t.reshape(1, -1), 1)
        return whole.sum(dim=1, keepdim=True).expand(bs, 1)
    t = t.reshape(bs, -1)
    if t.is_floating_point():
        # Sum of the raw bits, so any bit flip shows; exact in int64.
        t = t.contiguous().view(torch.int16 if t.element_size() == 2 else torch.int32)
        return t.to(torch.int64).sum(dim=1, keepdim=True)
    return t.to(torch.int64)


class RankAgreementCheck:
    """Per-step comparison of every rank's speculative inputs and outputs with rank 0."""

    def __init__(self, tp_group, log_every: int):
        import logging

        self._logger = logging.getLogger(__name__)
        self._group = tp_group
        self._log_every = log_every
        self._steps = 0
        self._rows = 0
        self._bad_steps = 0
        self._counts: dict[str, int] = {}

    @classmethod
    def from_env(cls, tp_group) -> Optional["RankAgreementCheck"]:
        n = envs.SGLANG_SPEC_RANK_CHECK.get()
        if n <= 0 or tp_group.world_size <= 1:
            return None
        return cls(tp_group, n)

    def observe(self, tag: str, bs: int, **components: Optional[torch.Tensor]) -> None:
        import torch.distributed as dist

        group = self._group.device_group
        world = self._group.world_size
        device = next(t for t in components.values() if t is not None).device
        # The batch size first: if it differs, the ranks already split.
        n = torch.tensor([bs], dtype=torch.int64, device=device)
        ns = torch.empty((world, 1), dtype=torch.int64, device=device)
        dist.all_gather_into_tensor(ns, n, group=group)
        ns = ns.view(-1).tolist()
        rank0 = self._group.rank_in_group == 0
        if len(set(ns)) != 1:
            if rank0:
                self._logger.error("Spec rank agreement [%s]: batch sizes %s", tag, ns)
            return
        if bs == 0:
            return
        names, parts = [], []
        for name, t in components.items():
            if t is None:
                continue
            bits = _row_bits(t, bs)
            names.append((name, bits.shape[1]))
            parts.append(bits)
        local = torch.cat(parts, dim=1).contiguous()
        gathered = torch.empty((world,) + tuple(local.shape), dtype=torch.int64, device=device)
        dist.all_gather_into_tensor(gathered, local, group=group)
        diff = (gathered != gathered[:1]).any(dim=0)  # (bs, k)
        self._steps += 1
        self._rows += bs
        if bool(diff.any()):
            self._bad_steps += 1
            col = 0
            bad = {}
            for name, width in names:
                rows = diff[:, col : col + width].any(dim=1).nonzero().view(-1).tolist()
                if rows:
                    bad[name] = rows
                    self._counts[name] = self._counts.get(name, 0) + len(rows)
                col += width
            if rank0 and self._bad_steps <= 50:
                small = {
                    name: gathered[:, :, c0 : c0 + w].tolist()
                    for (name, w), c0 in zip(
                        names, [sum(w for _, w in names[:i]) for i in range(len(names))]
                    )
                    if name in bad and w <= 2
                }
                self._logger.error(
                    "Spec rank agreement [%s] step %d bs %d: differs in %s; small values %s",
                    tag, self._steps, bs, bad, small,
                )
        if self._steps % self._log_every == 0 and rank0:
            self._logger.info(
                "Spec rank agreement: %d steps, %d rows, %d steps differ; rows by component %s",
                self._steps, self._rows, self._bad_steps, self._counts,
            )
