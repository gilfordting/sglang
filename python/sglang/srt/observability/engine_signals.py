"""Engine signals: the shape of each batch and of the arrival stream.

Scheduler side: per pass, the size of every decode batch and, for every prefill
batch, its requests, new and cached tokens, and how many decoding requests it
kept waiting. Forward-pass counters (requests x GPU seconds, CPU launch time)
come from the device timer's metadata, see utils/device_timer.py.

Tokenizer side: inter-arrival times and arrivals per one-second window, from
which the burstiness of the offered load (CV^2, index of dispersion) follows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Iterable, Optional

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch


class ArrivalTracker:
    """Inter-arrival times and arrivals per one-second window, for burstiness.

    Coefficient of variation squared of inter-arrival times and the index of
    dispersion of per-second counts both follow from the histogram sums and
    the squared-sum counters.
    """

    MAX_EMPTY_WINDOWS = 3600

    def __init__(self, collector, labels: Dict[str, str]):
        self.collector = collector
        self.labels = labels
        self.last_arrival: Optional[float] = None
        self.window_start: Optional[int] = None
        self.window_count = 0

    def on_arrival(self, ts: float) -> None:
        # Stamps can be reported out of order; an earlier one must not move
        # last_arrival back.
        if self.last_arrival is not None and ts >= self.last_arrival:
            self.collector.observe_interarrival(self.labels, ts - self.last_arrival)
        if self.last_arrival is None or ts > self.last_arrival:
            self.last_arrival = ts
        second = int(ts)
        if self.window_start is None:
            self.window_start, self.window_count = second, 1
            return
        if second > self.window_start:
            self.collector.observe_arrivals_per_second(self.labels, self.window_count)
            # Empty seconds in between count as zero-arrival windows.
            for _ in range(min(second - self.window_start - 1, self.MAX_EMPTY_WINDOWS)):
                self.collector.observe_arrivals_per_second(self.labels, 0)
            self.window_start, self.window_count = second, 0
        self.window_count += 1


class EngineSignalRecorder:
    """Records the batch shape of each processed batch result."""

    def __init__(self, collector):
        self.collector = collector

    def on_batch_result(self, batch: ScheduleBatch, decoding_reqs: Iterable) -> None:
        mode = batch.forward_mode
        if mode.is_decode():
            self.collector.observe_decode_batch_size(len(batch.reqs))
        elif mode.is_extend():
            in_batch = {id(r) for r in batch.reqs}
            decoding = [r for r in decoding_reqs if id(r) not in in_batch]
            prefix = batch.prefix_lens
            self.collector.observe_prefill_batch(
                num_reqs=len(batch.reqs),
                new_tokens=batch.extend_num_tokens or 0,
                cached_tokens=sum(prefix) if prefix else 0,
                decoding_reqs=len(decoding),
            )
