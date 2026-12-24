"""Per-request phase times and per-pass engine accounting.

Request side: TTFT split into the phases a request passes through, and the
decode phase (first token to finish) split into the request's own decode
iterations, prefill passes that ran while it was decoding, and retraction.

Engine side: the scheduler cuts wall time into back-to-back segments, one per
processed batch result. A decode segment is own decode time for every request
in that batch. A prefill segment is an interruption for every request that was
already decoding. Segments restart after the scheduler goes fully idle.

Prefill/decode disaggregation: only the decode engine observes requests. SGLang
never observes TTFT on a PD prefill engine, so it exports no request breakdown.
On the decode engine the "prefill" part is the wait for the prefill engine to
compute and send its KV, plus the prebuilt-batch step.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Dict, Iterable, Optional

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch

TTFT_PHASES = (
    "http",  # ASGI arrival to handler entry: body read, JSON parse, validation
    "executor_wait",  # handler entry to the request conversion starting on a thread
    "chat_template",  # rendering the chat template
    "request_build",  # rest of request conversion (sampling params, tool constraints)
    "handoff",  # conversion done to tokenizer-manager tokenization start
    "tokenize",  # text to token ids, wherever it ran
    "mm_preprocess",  # multimodal processor (image/video/audio loading and preprocessing)
    "dispatch",  # tokenization done to scheduler receive
    "scheduler_admit",  # scheduler receive to waiting-queue entry
    "queue",  # first wait in the scheduler queue
    "prefill",  # first prefill forward to prefill done (all chunks)
    "first_token_delivery",  # prefill done to the first token (where TTFT ends)
)
DECODE_PHASES = (
    "wall",  # first token to finish, as in E2E minus TTFT
    "own_iterations",  # wall time of decode passes this request was in
    "prefill_interrupt",  # prefill passes that ran while it was decoding
    "retracted",  # retraction to finishing prefill again
    "other",  # wall minus the three above (scheduler gaps, output delivery)
)
DECODE_INTERVAL_CAUSES = ("clean", "prefill", "other")
# Breakdowns grouped by the total: each finished request adds its parts to the
# band its total fell in, so per-band sums give, for requests whose total was
# this long, the mean of each part. Separate histograms cannot: the p99 of a
# total and the p99 of a part are different requests. Upper band edges (s):
BREAKDOWN_BAND_EDGES_S = {
    "ttft": (0.25, 0.5, 1, 2.5, 5, 10, 30),
    "queue": (0.05, 0.25, 1, 5, 20),
    "decode": (1, 5, 20, 60, 180),
    # Fine, sqrt(2)-spaced edges: the E2E bands are regrouped into E2E percentile buckets, which are only as sharp
    # as the bands under them.
    "e2e": (
        0.25,
        0.35,
        0.5,
        0.7,
        1,
        1.4,
        2,
        2.8,
        4,
        5.6,
        8,
        11,
        16,
        23,
        32,
        45,
        64,
        90,
        128,
        180,
        256,
        360,
        512,
    ),
}
QUEUE_PARTS = ("dispatch", "scheduler_admit", "queue")


def band_label(value_s: float, edges) -> str:
    lo = 0
    for hi in edges:
        if value_s < hi:
            return f"{lo:g}-{hi:g}s"
        lo = hi
    return f"{lo:g}s+"


def ttft_breakdown(phases: Dict[str, float], ttft_s: float) -> Dict[str, float]:
    """TTFT parts on SGLang's TTFT clock, which starts at HTTP arrival (see
    request_arrival_time); other is the rest."""
    parts = dict(phases)
    parts["other"] = max(ttft_s - sum(parts.values()), 0.0)
    return parts


def queue_breakdown(phases: Dict[str, float]) -> Optional[Dict[str, float]]:
    """Tokenizer done to first forward: dispatch, scheduler_admit and queue."""
    parts = {k: phases[k] for k in QUEUE_PARTS if k in phases}
    return parts or None


# A single pass this long is a stall (freeze, blocking CPU work, a huge
# prefill), not ordinary batching.
LONG_GAP_S = 1.0


def decode_cause_counts(sched, has_grammar: object) -> Dict[str, int]:
    """Per-request counts that explain slow decode, for the decode/e2e bands."""
    return {
        "decode_batch_reqs": getattr(sched, "decode_batch_reqs_sum", 0),
        "decode_batch_ctx_tokens": getattr(sched, "decode_batch_ctx_sum", 0),
        "prefill_interrupts": getattr(sched, "prefill_interrupt_count", 0),
        "retractions": getattr(sched, "retract_count", 0),
        "requests_with_long_gap": int(
            getattr(sched, "longest_gap_s", 0.0) >= LONG_GAP_S
        ),
        # has_grammar is the grammar spec itself (str or dict), not a bool.
        "grammar_requests": int(bool(has_grammar)),
    }


def e2e_breakdown(
    ttft_parts: Dict[str, float], decode: Dict[str, float]
) -> Dict[str, float]:
    """E2E = TTFT parts + decode parts; the two remainders are kept apart."""
    parts = {("ttft_other" if k == "other" else k): v for k, v in ttft_parts.items()}
    for k, v in decode.items():
        if k != "wall":
            parts["decode_other" if k == "other" else k] = v
    return parts


# Tiny negative spans come from different clocks' rounding; larger ones mean a
# missing or stale timestamp and are dropped.
_NEGATIVE_TOLERANCE_S = 1e-3

_thread_phases = threading.local()


def begin_thread_phases() -> None:
    _thread_phases.acc = {}


def add_thread_phase(name: str, seconds: float) -> None:
    acc = getattr(_thread_phases, "acc", None)
    if acc is not None:
        acc[name] = acc.get(name, 0.0) + seconds


def end_thread_phases() -> Dict[str, float]:
    acc = getattr(_thread_phases, "acc", None) or {}
    _thread_phases.acc = None
    return acc


def request_phase_times(raw_request) -> Dict[str, float]:
    """The request's phase_times dict, shared through the ASGI scope so that
    HttpStartMiddleware can time the response writes of the same request."""
    scope = getattr(raw_request, "scope", None)
    if not isinstance(scope, dict):
        return {}
    return scope.setdefault("sgl_phase_times", {})


def _span(start: float, end: float) -> Optional[float]:
    if not start or not end:
        return None
    d = end - start
    if d < 0:
        return 0.0 if d > -_NEGATIVE_TOLERANCE_S else None
    return d


def scheduler_phase_view(stats):
    """The scheduler-side timings a request's output carried, as the tokenizer
    process's own clock reads them: SchedulerOutputTimeStats stamps wall-clock
    times (None when unstamped), the phase functions below take perf_counter
    times (0.0 when unstamped). None when the output carried no time stats."""
    if stats is None:
        return None
    from sglang.srt.observability.req_time_stats import convert_realtime_to_time

    def rebase(stamp):
        return convert_realtime_to_time(stamp) if stamp else 0.0

    return SimpleNamespace(
        scheduler_recv_time=rebase(stats.scheduler_recv_time),
        wait_queue_entry_time=rebase(stats.wait_queue_entry_time),
        forward_entry_time=rebase(stats.forward_entry_time),
        # A PD decode engine never prefills: its prebuilt step plays that part.
        prefill_finished_time=rebase(
            stats.prefill_finished_time
            or getattr(stats, "decode_prebuilt_finish_time", None)
        ),
        decode_prealloc_queue_entry_time=rebase(
            getattr(stats, "decode_prealloc_queue_entry_time", None)
        ),
        decode_transfer_queue_entry_time=rebase(
            getattr(stats, "decode_transfer_queue_entry_time", None)
        ),
        own_decode_s=stats.own_decode_s,
        prefill_interrupt_s=stats.prefill_interrupt_s,
        retract_s=stats.retract_s,
        decode_iters=stats.decode_iters,
        retract_count=stats.retract_count,
        decode_batch_reqs_sum=stats.decode_batch_reqs_sum,
        decode_batch_ctx_sum=stats.decode_batch_ctx_sum,
        prefill_interrupt_count=stats.prefill_interrupt_count,
        longest_gap_s=stats.longest_gap_s,
    )


def ttft_phases(api, sched, first_token_time: float) -> Dict[str, float]:
    """Phase durations for one request's first output; absent phases are omitted.

    api: APIServerReqTimeStats. sched: scheduler_phase_view() of the stats
    received with the output, or None.
    """
    out: Dict[str, float] = {}
    pt = getattr(api, "phase_times", None) or {}
    received = api.created_time

    def put(name, value):
        if value is not None:
            out[name] = value

    # received is HTTP arrival when the middleware stamped it, else handler entry.
    handler_entry = pt.get("handler_entry", received)
    put("http", _span(pt.get("http_start", 0.0), handler_entry))
    convert_start = pt.get("convert_start", 0.0)
    convert_end = pt.get("convert_end", 0.0)
    put("executor_wait", _span(handler_entry, convert_start))
    template_s = pt.get("chat_template", 0.0)
    convert_tokenize_s = pt.get("tokenize", 0.0)
    convert_s = _span(convert_start, convert_end)
    if convert_s is not None:
        out["chat_template"] = template_s
        out["request_build"] = max(convert_s - template_s - convert_tokenize_s, 0.0)
    tokenize_start = api.tokenize_start_time
    put("handoff", _span(convert_end, tokenize_start))
    mm_s = api.mm_preprocess_s
    tm_tokenize = _span(tokenize_start, api.tokenize_finish_time)
    if tm_tokenize is not None or convert_tokenize_s:
        out["tokenize"] = convert_tokenize_s + max((tm_tokenize or 0.0) - mm_s, 0.0)
    if mm_s:
        out["mm_preprocess"] = mm_s
    if sched is not None:
        put("dispatch", _span(api.tokenize_finish_time, sched.scheduler_recv_time))
        prealloc = getattr(sched, "decode_prealloc_queue_entry_time", 0.0)
        transfer = getattr(sched, "decode_transfer_queue_entry_time", 0.0)
        if prealloc and transfer:
            # A PD decode engine: the request waits for a decode slot (prealloc),
            # then for the prefill engine to compute and send its KV (transfer), and
            # only then enters this engine's waiting queue. The client sees that
            # last wait as prefill, so it is the "prefill" part here (prefill queue,
            # prefill and KV transfer, which this engine cannot tell apart), and the
            # prebuilt-batch step that follows is added to it.
            put("scheduler_admit", _span(sched.scheduler_recv_time, prealloc))
            put("queue", _span(prealloc, transfer))
            wait = _span(transfer, sched.wait_queue_entry_time)
            prebuilt = _span(sched.forward_entry_time, sched.prefill_finished_time)
            if wait is not None:
                # Plus any time the prefill engine had the request before this
                # one did (the router's prefill-received stamp), which TTFT counts.
                out["prefill"] = (
                    wait
                    + (prebuilt or 0.0)
                    + getattr(api, "since_prefill_received", 0.0)
                )
                out["queue"] = out.get("queue", 0.0) + (
                    _span(sched.wait_queue_entry_time, sched.forward_entry_time) or 0.0
                )
        else:
            put(
                "scheduler_admit",
                _span(sched.scheduler_recv_time, sched.wait_queue_entry_time),
            )
            put("queue", _span(sched.wait_queue_entry_time, sched.forward_entry_time))
            put(
                "prefill",
                _span(sched.forward_entry_time, sched.prefill_finished_time),
            )
        put(
            "first_token_delivery",
            _span(sched.prefill_finished_time, first_token_time),
        )
    return out


def decode_phases(api, sched) -> Optional[Dict[str, float]]:
    """Decode-phase split for a finished request, or None without decode data."""
    wall = _span(api.first_token_time, api.finished_time)
    if wall is None or sched is None or not getattr(sched, "decode_iters", 0):
        return None
    own = sched.own_decode_s
    interrupt = sched.prefill_interrupt_s
    retracted = sched.retract_s
    return {
        "wall": wall,
        "own_iterations": own,
        "prefill_interrupt": interrupt,
        "retracted": retracted,
        "other": max(wall - own - interrupt - retracted, 0.0),
    }


def no_decode_phases(api) -> Dict[str, float]:
    """The decode split of a request that finished without a decode pass: all
    of first token to finish (usually ~0) is "other"."""
    wall = _span(api.first_token_time, api.finished_time) or 0.0
    return {
        "wall": wall,
        "own_iterations": 0.0,
        "prefill_interrupt": 0.0,
        "retracted": 0.0,
        "other": wall,
    }


class SchedulerPhaseAccountant:
    """Attributes scheduler wall time to batches, requests, and causes."""

    def __init__(self, collector, clock=time.perf_counter):
        self.collector = collector
        self.clock = clock
        self.last_result_ts: Optional[float] = None
        self.last_decode_ts: Optional[float] = None
        self.cause_since_decode: Optional[str] = None

    def on_fully_idle(self) -> None:
        self.last_result_ts = None
        self.last_decode_ts = None
        self.cause_since_decode = None

    def on_batch_result(
        self,
        batch: ScheduleBatch,
        decoding_reqs: Iterable,
        ts: Optional[float] = None,
    ) -> None:
        now = self.clock() if ts is None else ts
        seg = None if self.last_result_ts is None else now - self.last_result_ts
        self.last_result_ts = now
        mode = batch.forward_mode
        if mode.is_decode():
            self._on_decode(batch, seg, now)
        elif mode.is_extend():
            self._on_prefill(batch, decoding_reqs, seg)
        elif not mode.is_idle():
            self.cause_since_decode = self.cause_since_decode or "other"

    def _on_decode(self, batch, seg, now) -> None:
        reqs = batch.reqs
        n = len(reqs)
        # batch.seq_lens_sum is already cleared by the time results are processed.
        ctx = sum(getattr(r, "seqlen", 0) for r in reqs)
        for req in reqs:
            ts = req.time_stats
            ts.decode_iters += 1
            ts.decode_batch_reqs_sum += n
            ts.decode_batch_ctx_sum += ctx
            if seg is not None:
                ts.own_decode_s += seg
                if seg > ts.longest_gap_s:
                    ts.longest_gap_s = seg
        if self.last_decode_ts is not None:
            self.collector.observe_decode_interval(
                self.cause_since_decode or "clean", now - self.last_decode_ts, n
            )
        self.last_decode_ts = now
        self.cause_since_decode = None

    def _on_prefill(self, batch, decoding_reqs, seg) -> None:
        in_batch = {id(r) for r in batch.reqs}
        decoding = [r for r in decoding_reqs if id(r) not in in_batch]
        if decoding:
            self.cause_since_decode = "prefill"
            if seg is not None:
                self.collector.increment_prefill_stall(seg, len(decoding))
                for req in decoding:
                    ts = req.time_stats
                    ts.prefill_interrupt_s += seg
                    ts.prefill_interrupt_count += 1
                    if seg > ts.longest_gap_s:
                        ts.longest_gap_s = seg
