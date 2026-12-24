"""Per-request phase metrics and per-pass scheduler accounting."""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest import mock

import prometheus_client

from sglang.srt.observability.metrics_collector import (
    SchedulerMetricsCollector,
    TokenizerMetricsCollector,
)
from sglang.srt.observability.request_phases import (
    BREAKDOWN_BAND_EDGES_S,
    SchedulerPhaseAccountant,
    add_thread_phase,
    band_label,
    begin_thread_phases,
    decode_cause_counts,
    decode_phases,
    e2e_breakdown,
    end_thread_phases,
    no_decode_phases,
    queue_breakdown,
    ttft_breakdown,
    ttft_phases,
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


def _req(seqlen=500):
    return SimpleNamespace(
        seqlen=seqlen,
        time_stats=SimpleNamespace(
            own_decode_s=0.0,
            prefill_interrupt_s=0.0,
            decode_iters=0,
            decode_batch_reqs_sum=0,
            decode_batch_ctx_sum=0,
            prefill_interrupt_count=0,
            longest_gap_s=0.0,
        ),
    )


def _decode(reqs):
    # seq_lens_sum is cleared before results are processed; context comes from the requests.
    return SimpleNamespace(forward_mode=_Mode("decode"), reqs=reqs, seq_lens_sum=None)


def _extend(reqs, new_tokens=100, prefix=None):
    return SimpleNamespace(
        forward_mode=_Mode("extend"),
        reqs=reqs,
        extend_num_tokens=new_tokens,
        prefix_lens=prefix or [0] * len(reqs),
    )


class TestSchedulerPhaseAccountant(CustomTestCase):
    def test_decode_and_prefill_segments_split_per_request(self):
        rec = _Recorder()
        acc = SchedulerPhaseAccountant(rec)
        a, b, c = _req(), _req(), _req()

        acc.on_batch_result(_decode([a, b]), [a, b], ts=10.0)
        acc.on_batch_result(_decode([a, b]), [a, b], ts=10.02)
        # c prefills while a and b wait; c itself is not interrupted.
        acc.on_batch_result(_extend([c], 300, [50]), [a, b, c], ts=10.12)
        acc.on_batch_result(_decode([a, b, c]), [a, b, c], ts=10.15)

        self.assertAlmostEqual(a.time_stats.own_decode_s, 0.05)
        self.assertEqual(a.time_stats.decode_iters, 3)
        self.assertAlmostEqual(a.time_stats.prefill_interrupt_s, 0.10)
        self.assertEqual(c.time_stats.prefill_interrupt_s, 0.0)
        self.assertEqual(c.time_stats.decode_iters, 1)
        # Causes: batch size and context per pass, interruptions, longest gap.
        self.assertEqual(a.time_stats.decode_batch_reqs_sum, 2 + 2 + 3)
        self.assertEqual(a.time_stats.decode_batch_ctx_sum, 1000 + 1000 + 1500)
        self.assertEqual(a.time_stats.prefill_interrupt_count, 1)
        self.assertAlmostEqual(a.time_stats.longest_gap_s, 0.10)
        self.assertEqual(c.time_stats.prefill_interrupt_count, 0)

        ((args, _),) = rec.named("increment_prefill_stall")
        self.assertAlmostEqual(args[0], 0.10)
        self.assertEqual(args[1], 2)
        causes = [a[0] for a, _ in rec.named("observe_decode_interval")]
        self.assertEqual(causes, ["clean", "prefill"])

    def test_idle_resets_segments(self):
        rec = _Recorder()
        acc = SchedulerPhaseAccountant(rec)
        a = _req()
        acc.on_batch_result(_decode([a]), [a], ts=1.0)
        acc.on_fully_idle()
        acc.on_batch_result(_decode([a]), [a], ts=50.0)
        self.assertEqual(a.time_stats.own_decode_s, 0.0)
        self.assertEqual(a.time_stats.decode_iters, 2)
        self.assertEqual(rec.named("observe_decode_interval"), [])


class TestPhaseMath(CustomTestCase):
    def test_ttft_phases_cover_the_request(self):
        T0 = 1000.0  # perf_counter stamps are never 0; 0 means unset
        api = SimpleNamespace(
            phase_times={
                "handler_entry": T0 + 0.01,
                "convert_start": T0 + 0.02,
                "convert_end": T0 + 0.10,
                "chat_template": 0.03,
                "tokenize": 0.04,
            },
            # The request clock starts at HTTP arrival.
            created_time=T0,
            tokenize_start_time=T0 + 0.11,
            tokenize_finish_time=T0 + 0.13,
            mm_preprocess_s=0.0,
        )
        sched = SimpleNamespace(
            scheduler_recv_time=T0 + 0.14,
            wait_queue_entry_time=T0 + 0.15,
            forward_entry_time=T0 + 0.40,
            prefill_finished_time=T0 + 0.90,
        )
        out = ttft_phases(api, sched, T0 + 0.95)
        self.assertAlmostEqual(out["executor_wait"], 0.01)
        self.assertAlmostEqual(out["request_build"], 0.01)
        self.assertAlmostEqual(out["handoff"], 0.01)
        self.assertAlmostEqual(out["tokenize"], 0.06)
        self.assertAlmostEqual(out["queue"], 0.25)
        self.assertAlmostEqual(out["prefill"], 0.50)
        self.assertAlmostEqual(out["first_token_delivery"], 0.05)
        self.assertAlmostEqual(sum(out.values()), 0.94)

    def test_decode_engine_counts_the_wait_for_the_prefill_as_prefill(self):
        T0 = 1000.0
        api = SimpleNamespace(
            phase_times={},
            created_time=T0,
            tokenize_start_time=T0 + 0.01,
            tokenize_finish_time=T0 + 0.02,
            mm_preprocess_s=0.0,
            since_prefill_received=0.5,
        )
        sched = SimpleNamespace(
            scheduler_recv_time=T0 + 0.03,
            decode_prealloc_queue_entry_time=T0 + 0.04,
            decode_transfer_queue_entry_time=T0 + 0.10,
            wait_queue_entry_time=T0 + 2.10,
            forward_entry_time=T0 + 2.15,
            prefill_finished_time=T0 + 2.20,
        )
        out = ttft_phases(api, sched, T0 + 2.30)
        self.assertAlmostEqual(out["scheduler_admit"], 0.01)
        # slot wait plus the wait between prefill done and the first decode step
        self.assertAlmostEqual(out["queue"], 0.06 + 0.05)
        # prefill queue, prefill and KV transfer, the prebuilt-batch step, and
        # the time the prefill engine had the request first
        self.assertAlmostEqual(out["prefill"], 2.00 + 0.05 + 0.5)
        self.assertAlmostEqual(out["first_token_delivery"], 0.10)

    def test_decode_queue_stamps_reach_the_tokenizer_but_not_meta_info(self):
        from sglang.srt.observability.req_time_stats import SchedulerReqTimeStats
        from sglang.srt.observability.request_phases import scheduler_phase_view

        stats = SchedulerReqTimeStats(enable_metrics=True)
        stats.decode_prealloc_queue_entry_time = 10.0
        stats.decode_transfer_queue_entry_time = 11.0
        stats.decode_prebuilt_finish_time = 12.0
        out = stats.to_output_time_stats()
        meta = out.to_meta_info()
        self.assertNotIn("decode_prealloc_queue_entry_time", meta)
        self.assertNotIn("decode_transfer_queue_entry_time", meta)
        view = scheduler_phase_view(out)
        self.assertAlmostEqual(view.decode_prealloc_queue_entry_time, 10.0, places=3)
        self.assertAlmostEqual(view.decode_transfer_queue_entry_time, 11.0, places=3)
        # The prebuilt step stands in for the prefill a decode engine never runs.
        self.assertAlmostEqual(view.prefill_finished_time, 12.0, places=3)

    def test_ttft_phases_start_at_handler_entry(self):
        T0 = 1000.0
        api = SimpleNamespace(
            phase_times={"convert_start": T0 + 0.02, "convert_end": T0 + 0.05},
            created_time=T0,
            tokenize_start_time=0.0,
            tokenize_finish_time=0.0,
            mm_preprocess_s=0.0,
        )
        out = ttft_phases(api, None, 0.0)
        self.assertAlmostEqual(out["executor_wait"], 0.02)

    def test_abort_before_first_token_records_finished_phases(self):
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        T0 = 1000.0
        api = SimpleNamespace(
            phase_times={},
            created_time=T0,
            tokenize_start_time=T0 + 0.01,
            tokenize_finish_time=T0 + 0.02,
            mm_preprocess_s=0.0,
            first_token_time=0.0,
        )
        # Aborted mid-prefill: queue ended at the first forward, prefill never did.
        # The scheduler stamps wall-clock times; the tokenizer rebases them.
        from sglang.srt.managers.io_struct import RequestOutputStats
        from sglang.srt.observability.req_time_stats import (
            SchedulerOutputTimeStats,
            convert_time_to_realtime,
        )

        def wall(t):
            return convert_time_to_realtime(t)

        sched = SchedulerOutputTimeStats(
            scheduler_recv_time=wall(T0 + 0.03),
            wait_queue_entry_time=wall(T0 + 0.04),
            forward_entry_time=wall(T0 + 2.04),
        )
        request_stats = RequestOutputStats(
            prompt_tokens=10,
            cached_tokens=0,
            cached_tokens_details=None,
            retraction_count=0,
            image_tokens=0,
            audio_tokens=0,
            video_tokens=0,
            time_stats=sched,
        )
        rec = _Recorder()
        rec.labels = dict(_LABELS)
        tm = SimpleNamespace(
            metrics_collector=rec,
            enable_priority_scheduling=False,
            disaggregation_mode=DisaggregationMode.NULL,
        )
        state = SimpleNamespace(
            obj=SimpleNamespace(), time_stats=api, ttft_observed=False, finished=False
        )
        recv = SimpleNamespace(
            completion_tokens=[0],
            finished_reasons=[{"type": "abort"}],
        )
        TokenizerManager.collect_metrics(tm, state, recv, 0, request_stats)

        self.assertEqual(rec.named("observe_time_to_first_token"), [])
        self.assertFalse(state.ttft_observed)
        ((args, _),) = rec.named("observe_ttft_phases")
        phases = args[1]
        self.assertAlmostEqual(phases["queue"], 2.0)
        self.assertAlmostEqual(phases["dispatch"], 0.01)
        self.assertNotIn("prefill", phases)
        self.assertNotIn("first_token_delivery", phases)

    def test_band_label_edges(self):
        edges = (0.25, 1, 5)
        self.assertEqual(band_label(0.1, edges), "0-0.25s")
        self.assertEqual(band_label(0.25, edges), "0.25-1s")
        self.assertEqual(band_label(4.9, edges), "1-5s")
        self.assertEqual(band_label(5.0, edges), "5s+")
        e2e = BREAKDOWN_BAND_EDGES_S["e2e"]
        self.assertEqual(list(e2e), sorted(e2e))
        self.assertEqual(band_label(0.6, e2e), "0.5-0.7s")
        self.assertEqual(band_label(1000, e2e), "512s+")

    def test_breakdowns_close_on_their_totals(self):
        phases = {"executor_wait": 0.05, "tokenize": 0.01, "queue": 0.3, "prefill": 0.5}
        ttft = ttft_breakdown(phases, 1.0)
        self.assertAlmostEqual(ttft["executor_wait"], 0.05)
        self.assertAlmostEqual(sum(ttft.values()), 1.0)
        self.assertAlmostEqual(ttft["other"], 0.14)
        self.assertEqual(queue_breakdown(phases), {"queue": 0.3})
        self.assertIsNone(queue_breakdown({"prefill": 0.5}))
        decode = {
            "wall": 2.0,
            "own_iterations": 1.5,
            "prefill_interrupt": 0.4,
            "retracted": 0.0,
            "other": 0.1,
        }
        e2e = e2e_breakdown(ttft, decode)
        self.assertAlmostEqual(sum(e2e.values()), 3.0)
        self.assertAlmostEqual(e2e["ttft_other"], 0.14)
        self.assertAlmostEqual(e2e["executor_wait"], 0.05)
        self.assertAlmostEqual(e2e["decode_other"], 0.1)
        self.assertNotIn("wall", e2e)

    def test_decode_cause_counts(self):
        sched = SimpleNamespace(
            decode_batch_reqs_sum=70,
            decode_batch_ctx_sum=9000,
            prefill_interrupt_count=2,
            retract_count=1,
            longest_gap_s=1.5,
        )
        out = decode_cause_counts(sched, has_grammar=True)
        self.assertEqual(out["prefill_interrupts"], 2)
        self.assertEqual(out["requests_with_long_gap"], 1)
        self.assertEqual(out["grammar_requests"], 1)
        self.assertEqual(
            decode_cause_counts(SimpleNamespace(), False)["requests_with_long_gap"], 0
        )

    def test_decode_cause_counts_takes_the_grammar_spec(self):
        # TokenizerManager._request_has_grammar returns the spec itself.
        for spec, want in (({"type": "object"}, 1), ("a|b", 1), (None, 0), ("", 0)):
            out = decode_cause_counts(SimpleNamespace(), spec)
            self.assertEqual(out["grammar_requests"], want)

    def test_no_decode_phases_puts_the_tail_in_other(self):
        api = SimpleNamespace(first_token_time=1.0, finished_time=1.25)
        out = no_decode_phases(api)
        self.assertAlmostEqual(out["wall"], 0.25)
        self.assertAlmostEqual(out["other"], 0.25)
        self.assertEqual(out["own_iterations"], 0.0)
        self.assertEqual(
            no_decode_phases(SimpleNamespace(first_token_time=None, finished_time=2.0))[
                "wall"
            ],
            0.0,
        )

    def test_first_token_records_the_ttft_and_queue_breakdowns(self):
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.managers.io_struct import RequestOutputStats
        from sglang.srt.managers.tokenizer_manager import TokenizerManager
        from sglang.srt.observability.req_time_stats import (
            SchedulerOutputTimeStats,
            convert_time_to_realtime,
        )

        T0 = 1000.0
        api = SimpleNamespace(
            phase_times={},
            created_time=T0,
            first_token_time=T0 + 1.0,
            finished_time=T0 + 1.0,
            tokenize_start_time=T0 + 0.01,
            tokenize_finish_time=T0 + 0.02,
            mm_preprocess_s=0.0,
            since_prefill_received=0.0,
            get_first_token_latency=lambda: 1.0,
            get_e2e_latency=lambda: 1.0,
            get_time_per_output_token=lambda n: None,
        )
        sched = SchedulerOutputTimeStats(
            scheduler_recv_time=convert_time_to_realtime(T0 + 0.03),
            wait_queue_entry_time=convert_time_to_realtime(T0 + 0.04),
            forward_entry_time=convert_time_to_realtime(T0 + 0.34),
            prefill_finished_time=convert_time_to_realtime(T0 + 0.94),
        )
        request_stats = RequestOutputStats(
            prompt_tokens=10,
            cached_tokens=2,
            cached_tokens_details=None,
            retraction_count=0,
            image_tokens=0,
            audio_tokens=0,
            video_tokens=0,
            time_stats=sched,
        )
        rec = _Recorder()
        rec.labels = dict(_LABELS)
        tm = SimpleNamespace(
            metrics_collector=rec,
            enable_priority_scheduling=False,
            disaggregation_mode=DisaggregationMode.NULL,
            _breakdown_prompt_counts=TokenizerManager._breakdown_prompt_counts,
            _request_has_grammar=lambda obj: None,
        )
        state = SimpleNamespace(
            obj=SimpleNamespace(stream=False),
            time_stats=api,
            ttft_observed=False,
            finished=False,
            ttft_parts=None,
        )
        recv = SimpleNamespace(completion_tokens=[1], finished_reasons=[None])
        TokenizerManager.collect_metrics(tm, state, recv, 0, request_stats)

        by_total = {a[1]: a for a, _ in rec.named("observe_breakdown")}
        self.assertEqual(set(by_total), {"ttft", "queue"})
        self.assertAlmostEqual(by_total["ttft"][2], 1.0)
        self.assertAlmostEqual(sum(by_total["ttft"][3].values()), 1.0)
        self.assertAlmostEqual(by_total["queue"][2], 0.32, places=4)
        self.assertEqual(by_total["ttft"][4], {"prompt_tokens": 10, "cached_tokens": 2})
        self.assertEqual(state.ttft_parts, by_total["ttft"][3])

    def test_decode_phases_remainder_is_other(self):
        api = SimpleNamespace(first_token_time=1.0, finished_time=3.0)
        sched = SimpleNamespace(
            decode_iters=50, own_decode_s=1.2, prefill_interrupt_s=0.5, retract_s=0.1
        )
        out = decode_phases(api, sched)
        self.assertAlmostEqual(out["other"], 0.2)
        self.assertIsNone(decode_phases(api, SimpleNamespace(decode_iters=0)))

    def test_thread_phases_only_inside_scope(self):
        add_thread_phase("chat_template", 1.0)
        begin_thread_phases()
        add_thread_phase("chat_template", 0.5)
        add_thread_phase("chat_template", 0.25)
        self.assertEqual(end_thread_phases(), {"chat_template": 0.75})
        add_thread_phase("chat_template", 1.0)
        self.assertEqual(end_thread_phases(), {})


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

    def test_scheduler_collector_records_prefill_stall_and_decode_intervals(self):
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
        c.increment_prefill_stall(0.2, 8)
        c.observe_decode_interval("prefill", 0.25, 8)
        self.assertEqual(self._value("sglang:prefill_stall_passes_total"), 1)
        self.assertAlmostEqual(
            self._value("sglang:prefill_stall_req_seconds_total"), 1.6
        )
        self.assertAlmostEqual(
            self._value("sglang:decode_interval_req_seconds_total", cause="prefill"),
            2.0,
        )

    def test_tokenizer_collector_records_request_phases(self):
        for p in _patched(self.registry):
            p.start()
            self.addCleanup(p.stop)
        with get_context().override_server_args(
            prompt_tokens_buckets=None, generation_tokens_buckets=None
        ):
            c = TokenizerMetricsCollector(labels=dict(_LABELS))
        c.observe_ttft_phases(_LABELS, {"queue": 0.3, "prefill": 0.5})
        c.observe_decode_phases(
            _LABELS,
            {"wall": 2.0, "own_iterations": 1.5, "prefill_interrupt": 0.4},
            decode_iters=40,
            retractions=1,
        )
        self.assertAlmostEqual(
            self._value("sglang:request_ttft_phase_seconds_sum", phase="queue"), 0.3
        )
        self.assertAlmostEqual(
            self._value(
                "sglang:request_decode_phase_seconds_sum", phase="prefill_interrupt"
            ),
            0.4,
        )
        self.assertEqual(self._value("sglang:request_decode_iterations_total"), 40)
        self.assertEqual(self._value("sglang:request_retractions_total"), 1)

    def test_tokenizer_collector_records_breakdown_bands(self):
        for p in _patched(self.registry):
            p.start()
            self.addCleanup(p.stop)
        with get_context().override_server_args(
            prompt_tokens_buckets=None, generation_tokens_buckets=None
        ):
            c = TokenizerMetricsCollector(labels=dict(_LABELS))
        c.observe_breakdown(
            _LABELS,
            "decode",
            2.0,
            {"own_iterations": 1.5, "prefill_interrupt": 0.4},
            {"output_tokens": 81, "decode_passes": 40, "cached_tokens": 0},
            extra_seconds={"longest_gap": 0.3},
        )
        self.assertAlmostEqual(
            self._value(
                "sglang:request_breakdown_seconds_total",
                total="decode",
                band="1-5s",
                part="longest_gap",
            ),
            0.3,
        )
        key = dict(total="decode", band="1-5s")
        self.assertEqual(
            self._value("sglang:request_breakdown_requests_total", **key), 1
        )
        self.assertAlmostEqual(
            self._value("sglang:request_breakdown_seconds_total", **key, part="total"),
            2.0,
        )
        self.assertAlmostEqual(
            self._value(
                "sglang:request_breakdown_seconds_total",
                **key,
                part="prefill_interrupt",
            ),
            0.4,
        )
        self.assertEqual(
            self._value(
                "sglang:request_breakdown_counts_total", **key, kind="output_tokens"
            ),
            81,
        )
        self.assertIsNone(
            self._value(
                "sglang:request_breakdown_counts_total", **key, kind="cached_tokens"
            )
        )


class TestSchedulerOutputWire(CustomTestCase):
    def test_phase_fields_round_trip_and_stay_out_of_meta_info(self):
        import msgspec

        from sglang.srt.observability.req_time_stats import (
            SchedulerOutputTimeStats,
            SchedulerReqTimeStats,
            convert_realtime_to_time,
        )
        from sglang.srt.observability.request_phases import scheduler_phase_view

        ts = SchedulerReqTimeStats(enable_metrics=True)
        ts.scheduler_recv_time = 1000.0
        ts.wait_queue_entry_time = 1000.5
        ts.forward_entry_time = 1001.0
        ts.own_decode_s = 0.25
        ts.decode_iters = 4
        ts.retract_count = 1
        out = ts.to_output_time_stats()
        out = msgspec.msgpack.decode(
            msgspec.msgpack.encode(out), type=SchedulerOutputTimeStats
        )

        view = scheduler_phase_view(out)
        self.assertAlmostEqual(view.scheduler_recv_time, 1000.0, places=3)
        self.assertAlmostEqual(view.forward_entry_time, 1001.0, places=3)
        self.assertEqual(view.prefill_finished_time, 0.0)
        self.assertEqual(view.decode_iters, 4)
        self.assertEqual(view.own_decode_s, 0.25)
        self.assertIsNone(scheduler_phase_view(None))
        self.assertAlmostEqual(
            convert_realtime_to_time(out.forward_entry_time), 1001.0, places=3
        )

        meta = out.to_meta_info()
        for key in (
            "scheduler_recv_time",
            "wait_queue_entry_time",
            "own_decode_s",
            "decode_iters",
        ):
            self.assertNotIn(key, meta)
        self.assertIn("queue_time", meta)


if __name__ == "__main__":
    unittest.main()
