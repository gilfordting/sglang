"""Batch-shape and arrival-stream metrics."""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest import mock

import prometheus_client

from sglang.srt.observability.engine_signals import (
    ArrivalTracker,
    EngineSignalRecorder,
)
from sglang.srt.observability.metrics_collector import (
    SchedulerMetricsCollector,
    TokenizerMetricsCollector,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_LABELS = {"model_name": "test", "moe_ep_rank": "1"}


class _Recorder:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *a, **kw: self.calls.append((name, a, kw))

    def named(self, name):
        return [(a, kw) for n, a, kw in self.calls if n == name]


class _Mode:
    def __init__(self, kind):
        self.kind = kind

    def is_decode(self):
        return self.kind == "decode"

    def is_extend(self):
        return self.kind == "extend"

    def is_idle(self):
        return self.kind == "idle"


def _decode(reqs):
    return SimpleNamespace(forward_mode=_Mode("decode"), reqs=reqs)


def _extend(reqs, new_tokens=100, prefix=None):
    return SimpleNamespace(
        forward_mode=_Mode("extend"),
        reqs=reqs,
        extend_num_tokens=new_tokens,
        prefix_lens=prefix or [0] * len(reqs),
    )


class TestEngineSignalRecorder(CustomTestCase):
    def test_decode_and_prefill_batches_are_recorded(self):
        rec = _Recorder()
        signals = EngineSignalRecorder(rec)
        a, b, c = object(), object(), object()

        signals.on_batch_result(_decode([a, b]), [a, b])
        signals.on_batch_result(_decode([a, b]), [a, b])
        # c prefills while a and b wait; c itself is not counted as stalled.
        signals.on_batch_result(_extend([c], 300, [50]), [a, b, c])
        signals.on_batch_result(_decode([a, b, c]), [a, b, c])
        signals.on_batch_result(SimpleNamespace(forward_mode=_Mode("idle")), [])

        self.assertEqual(
            [a[0] for a, _ in rec.named("observe_decode_batch_size")], [2, 2, 3]
        )
        ((_, kw),) = rec.named("observe_prefill_batch")
        self.assertEqual(
            kw, dict(num_reqs=1, new_tokens=300, cached_tokens=50, decoding_reqs=2)
        )

    def test_prefill_without_prefix_lens_counts_no_cached_tokens(self):
        rec = _Recorder()
        batch = _extend([object()], new_tokens=None)
        batch.prefix_lens = None
        EngineSignalRecorder(rec).on_batch_result(batch, [])
        ((_, kw),) = rec.named("observe_prefill_batch")
        self.assertEqual(kw["new_tokens"], 0)
        self.assertEqual(kw["cached_tokens"], 0)


class TestArrivalTracker(CustomTestCase):
    def test_arrival_tracker_counts_empty_seconds(self):
        rec = _Recorder()
        t = ArrivalTracker(rec, {})
        for ts in (100.1, 100.5, 100.9, 103.2):
            t.on_arrival(ts)
        counts = [a[1] for a, _ in rec.named("observe_arrivals_per_second")]
        self.assertEqual(counts, [3, 0, 0])
        gaps = [a[1] for a, _ in rec.named("observe_interarrival")]
        self.assertEqual(len(gaps), 3)
        self.assertAlmostEqual(gaps[-1], 2.3)

    def test_arrival_tracker_ignores_late_reported_arrivals(self):
        rec = _Recorder()
        t = ArrivalTracker(rec, {})
        for ts in (100.0, 100.5, 100.2, 100.7):
            t.on_arrival(ts)
        gaps = [a[1] for a, _ in rec.named("observe_interarrival")]
        # 100.2 arrived before 100.5 but was reported after it: no gap for it, and
        # the next gap is measured from 100.5, not from 100.2.
        self.assertEqual(len(gaps), 2)
        self.assertAlmostEqual(gaps[-1], 0.2)


def _patched(registry):
    return [
        mock.patch(
            f"prometheus_client.{cls}",
            partial(getattr(prometheus_client, cls), registry=registry),
        )
        for cls in ("Counter", "Gauge", "Histogram", "Summary")
    ]


class TestCollectors(CustomTestCase):
    def setUp(self):
        self.registry = prometheus_client.CollectorRegistry()

    def _value(self, name, **extra):
        return self.registry.get_sample_value(name, {**_LABELS, **extra})

    def test_scheduler_collector_records_batch_shape(self):
        patches = _patched(self.registry) + [
            mock.patch("sglang.srt.observability.metrics_collector.GaugeHistogram"),
            mock.patch(
                "sglang.srt.observability.metrics_collector.get_schedule",
                return_value=SimpleNamespace(
                    prefill_delayer_max_delay_passes=10,
                    prefill_delayer_forward_passes_buckets=None,
                    prefill_delayer_wait_seconds_buckets=None,
                ),
            ),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        c = SchedulerMetricsCollector(labels=dict(_LABELS), server_args=None)
        c.observe_decode_batch_size(8)
        c.observe_prefill_batch(
            num_reqs=2, new_tokens=4000, cached_tokens=1000, decoding_reqs=8
        )
        self.assertEqual(self._value("sglang:decode_batch_size_sum"), 8)
        self.assertEqual(self._value("sglang:prefill_batch_new_tokens_sum"), 4000)
        self.assertEqual(self._value("sglang:prefill_batch_cached_tokens_sum"), 1000)
        self.assertEqual(self._value("sglang:prefill_batch_decoding_reqs_sum"), 8)

    def test_forward_execution_counters_use_device_timer_metadata(self):
        patches = _patched(self.registry) + [
            mock.patch("sglang.srt.observability.metrics_collector.GaugeHistogram"),
            mock.patch(
                "sglang.srt.observability.metrics_collector.get_schedule",
                return_value=SimpleNamespace(
                    prefill_delayer_max_delay_passes=10,
                    prefill_delayer_forward_passes_buckets=None,
                    prefill_delayer_wait_seconds_buckets=None,
                ),
            ),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        c = SchedulerMetricsCollector(labels=dict(_LABELS), server_args=None)
        c.increment_forward_execution_seconds(
            category="decode", t=0.5, num_reqs=8, cpu_launch_s=0.1
        )
        c.increment_forward_execution_seconds(category="decode", t=0.25)
        self.assertAlmostEqual(
            self._value("sglang:forward_execution_seconds_total", category="decode"),
            0.75,
        )
        self.assertAlmostEqual(
            self._value(
                "sglang:forward_execution_req_seconds_total", category="decode"
            ),
            4.0,
        )
        self.assertAlmostEqual(
            self._value("sglang:forward_cpu_launch_seconds_total", category="decode"),
            0.1,
        )

    def test_tokenizer_collector_records_arrivals(self):
        for p in _patched(self.registry):
            p.start()
            self.addCleanup(p.stop)
        with get_context().override_server_args(
            prompt_tokens_buckets=None, generation_tokens_buckets=None
        ):
            c = TokenizerMetricsCollector(labels=dict(_LABELS))
        c.observe_interarrival(_LABELS, 0.5)
        c.observe_arrivals_per_second(_LABELS, 3)
        self.assertAlmostEqual(
            self._value("sglang:request_interarrival_seconds_sum"), 0.5
        )
        self.assertAlmostEqual(
            self._value("sglang:request_interarrival_squared_seconds_total"), 0.25
        )
        self.assertEqual(self._value("sglang:request_arrivals_per_second_sum"), 3)
        self.assertEqual(
            self._value("sglang:request_arrivals_per_second_squared_total"), 9
        )


if __name__ == "__main__":
    unittest.main()
