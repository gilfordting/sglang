"""Debug check (SGLANG_SPEC_DRAFT_REPLAY_CHECK=N): find where the DFlash draft
forward stops agreeing, within a rank and across TP ranks.

On every N-th decode step it replays the draft forward and compares:
  graph:  the step's own forward (G1) against a second replay of it (G2) on this
          rank, and G1 across ranks;
  eager:  two eager forwards with a hook on every submodule (E1, E2), compared
          module by module on this rank and across ranks.
A collective per check, so it is for test runs, not serving."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def _bits(t: torch.Tensor) -> torch.Tensor:
    t = t.detach().contiguous()
    if t.is_floating_point():
        if t.element_size() == 2:
            t = t.view(torch.int16)
        elif t.element_size() == 4:
            t = t.view(torch.int32)
        else:
            t = t.view(torch.uint8)
    return t.reshape(-1).to(torch.int64)


def _sig(t: torch.Tensor) -> Tuple[int, int]:
    """(sum of bits, sum of bits * index): equal iff (almost surely) bitwise equal."""
    b = _bits(t)
    idx = torch.arange(b.numel(), device=b.device, dtype=torch.int64) % 1000003
    return b.sum(), (b * idx).sum()


def _first_tensor(x):
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, (tuple, list)):
        for y in x:
            t = _first_tensor(y)
            if t is not None:
                return t
    if hasattr(x, "hidden_states") and isinstance(x.hidden_states, torch.Tensor):
        return x.hidden_states
    return None


def _maxdiff(a: torch.Tensor, b: torch.Tensor) -> Tuple[float, float, int]:
    """max |a-b|, max |a|, number of differing elements."""
    if a.shape != b.shape:
        return float("nan"), float("nan"), -1
    a32, b32 = a.float(), b.float()
    ne = int((_bits(a) != _bits(b)).sum())
    return float((a32 - b32).abs().max()), float(a32.abs().max()), ne


class DraftReplayCheck:
    def __init__(self, tp_group, every: int, model: torch.nn.Module, hidden_size: int):
        self._group = tp_group
        self._every = every
        self._model = model
        self._hidden = hidden_size
        self._steps = 0
        self._logged = 0
        self._records: Optional[List[Tuple[str, torch.Tensor, torch.Tensor]]] = None
        self._names: Dict[int, str] = {}
        self._counts: Dict[str, int] = {}
        self._handles = []
        for name, mod in model.named_modules():
            if not name or isinstance(mod, (torch.nn.ModuleList, torch.nn.ModuleDict)):
                continue
            self._handles.append(mod.register_forward_hook(self._hook(name)))
        self._rank = tp_group.rank_in_group

    @classmethod
    def from_env(cls, tp_group, model, hidden_size) -> Optional["DraftReplayCheck"]:
        from sglang.srt.environ import envs

        n = envs.SGLANG_SPEC_DRAFT_REPLAY_CHECK.get()
        if n <= 0:
            return None
        return cls(tp_group, n, model, hidden_size)

    def _hook(self, name):
        def hook(mod, inputs, output):
            if self._records is None:
                return
            out = _first_tensor(output)
            inp = _first_tensor(inputs)
            if out is None:
                return
            self._records.append(
                (
                    name,
                    out.detach().clone(),
                    None if inp is None else inp.detach().clone(),
                )
            )

        return hook

    # ---- collectives -------------------------------------------------------
    def _gather(self, x: torch.Tensor) -> torch.Tensor:
        world = self._group.world_size
        out = torch.empty((world,) + tuple(x.shape), dtype=x.dtype, device=x.device)
        dist.all_gather_into_tensor(out, x.contiguous(), group=self._group.device_group)
        return out

    def _log(self, msg, *args):
        if self._rank == 0 and self._logged < 400:
            self._logged += 1
            logger.error("Draft replay check " + msg, *args)

    # ---- the check ---------------------------------------------------------
    def due(self) -> bool:
        self._steps += 1
        return self._steps % self._every == 0

    def _count_ne(self, a, b) -> int:
        if a is None or b is None:
            return -2
        if a.shape != b.shape:
            return -1
        return int((_bits(a) != _bits(b)).sum())

    def _probe_linear(self, step, records):
        """Call each linear module of layer 0 four times on its recorded input."""
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod  # noqa

        mods = dict(self._model.named_modules())
        lines = []
        for name, o, x in records:
            if not name.startswith("layers.0.") or x is None:
                continue
            mod = mods.get(name)
            w = getattr(mod, "weight", None)
            if w is None or not hasattr(mod, "quant_method") or x.dim() != 2:
                continue
            path = []
            if getattr(mod, "small_m_rowmajor", False):
                from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import rowmajor_gemm_applies

                path.append("rowmajor" if rowmajor_gemm_applies(x, w) else "rowmajor-n/a")
            if getattr(mod, "small_m_tiled_weight", None) is not None:
                path.append("tiled")
            if getattr(mod, "small_m_fp8_weight", None) is not None:
                path.append("fp8w")
            outs = []
            with torch.inference_mode():
                for _ in range(4):
                    y = mod(x.clone())
                    y = y[0] if isinstance(y, tuple) else y
                    outs.append(y.clone())
                ref = [torch.nn.functional.linear(x, w) for _ in range(2)]
            ne = [self._count_ne(outs[0], t) for t in outs[1:]]
            vs_rec = self._count_ne(o, outs[0])
            ref_ne = self._count_ne(ref[0], ref[1])
            vs_ref = float((outs[0].float() - ref[0].float()).abs().max()) if outs[0].shape == ref[0].shape else float("nan")
            lines.append(
                f"{name} w{tuple(w.shape)} x{tuple(x.shape)} path={path or ['default']} "
                f"repeat-ne={ne} vs-recorded-ne={vs_rec} F.linear-repeat-ne={ref_ne} max|y-F.linear|={vs_ref:.3g}"
            )
        allr = self._gather(torch.tensor([len(lines)], device=records[0][1].device))
        self._log("step %d linear probe (rank0):\n  %s", step, "\n  ".join(lines))

    def run(self, runner, forward_batch, g1_hidden: torch.Tensor, ntok: int, ctx):
        step = self._steps
        g = [g1_hidden[:ntok].detach().clone()]
        for _ in range(2):
            with torch.inference_mode(), ctx():
                g.append(runner.forward(forward_batch).logits_output.hidden_states[:ntok].clone())
        selfs = torch.tensor([self._count_ne(g[0], g[1]), self._count_ne(g[1], g[2])], device=g[0].device)
        selfs_all = self._gather(selfs).tolist()
        crs = [self._gather(t) for t in g]
        cross = [self._count_ne(c[0], c[-1]) for c in crs]
        self._log(
            "step %d ntok %d graph: rank-self ne (G1-G2, G2-G3) per rank %s; cross-rank ne G1,G2,G3 %s; max|G1 r0-r1| %.3g",
            step, ntok, selfs_all, cross, float((crs[0][0].float() - crs[0][-1].float()).abs().max()),
        )

        records = []
        graph_runner = runner.decode_cuda_graph_runner
        try:
            runner.decode_cuda_graph_runner = None
            for _ in range(3):
                self._records = []
                with torch.inference_mode(), ctx():
                    runner.forward(forward_batch)
                records.append(self._records)
                self._records = None
        except Exception as exc:
            self._records = None
            self._log("step %d eager replay failed: %r", step, exc)
            return
        finally:
            runner.decode_cuda_graph_runner = graph_runner
        e1, e2, e3 = records
        if not (len(e1) == len(e2) == len(e3)):
            self._log("step %d eager: call counts %d %d %d", step, len(e1), len(e2), len(e3))
            return
        detailed = step <= self._every * 6  # same on every rank: it gates collectives
        rows = []
        firsts = {}
        for k in range(len(e1)):
            n, o1, i1 = e1[k]
            o2, i2 = e2[k][1], e2[k][2]
            o3 = e3[k][1]
            s12, si12, s23 = self._count_ne(o1, o2), self._count_ne(i1, i2), self._count_ne(o2, o3)
            for key, v in (("self12", s12), ("self23", s23)):
                if v and key not in firsts:
                    firsts[key] = n
            if detailed:
                go = self._gather(o1)
                c1 = self._count_ne(go[0], go[-1])
                gi = None if i1 is None else self._gather(i1)
                ci = -2 if gi is None else self._count_ne(gi[0], gi[-1])
                go2 = self._gather(o2)
                c2 = self._count_ne(go2[0], go2[-1])
                if c1 and "cross1" not in firsts:
                    firsts["cross1"] = n
                rows.append(
                    f"#{k} {n} {tuple(o1.shape)} self12 out/in {s12}/{si12} self23 {s23} "
                    f"cross E1 out/in {c1}/{ci} cross E2 out {c2}"
                )
        self._log(
            "step %d eager: %d calls; first differing %s%s",
            step, len(e1), firsts, ("\n  " + "\n  ".join(rows)) if detailed and self._rank == 0 else "",
        )
        if detailed:
            self._probe_linear(step, e1)
