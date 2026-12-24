"""HTTP arrival and response write timing."""

import asyncio
import sys
import time
import unittest
from functools import partial
from types import SimpleNamespace
from unittest import mock

import prometheus_client

from sglang.srt.observability.http_timing import (
    HttpStartMiddleware,
    on_response_write,
    request_arrival_time,
    set_write_delay_observer,
    uvicorn_http_protocol,
)
from sglang.srt.observability.metrics_collector import TokenizerMetricsCollector
from sglang.srt.observability.request_phases import (
    request_phase_times,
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


class TestHttpPhase(CustomTestCase):
    def test_ttft_phases_cover_the_request(self):
        T0 = 1000.0  # perf_counter stamps are never 0; 0 means unset
        api = SimpleNamespace(
            phase_times={
                "http_start": T0,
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
        self.assertAlmostEqual(out["http"], 0.01)
        self.assertAlmostEqual(out["executor_wait"], 0.01)
        self.assertAlmostEqual(out["request_build"], 0.01)
        self.assertAlmostEqual(out["handoff"], 0.01)
        self.assertAlmostEqual(out["tokenize"], 0.06)
        self.assertAlmostEqual(out["queue"], 0.25)
        self.assertAlmostEqual(out["prefill"], 0.50)
        self.assertAlmostEqual(out["first_token_delivery"], 0.05)
        self.assertAlmostEqual(sum(out.values()), 0.95)

    def test_ttft_phases_without_http_stamp_start_at_handler_entry(self):
        T0 = 1000.0
        api = SimpleNamespace(
            phase_times={"convert_start": T0 + 0.02, "convert_end": T0 + 0.05},
            created_time=T0,
            tokenize_start_time=0.0,
            tokenize_finish_time=0.0,
            mm_preprocess_s=0.0,
        )
        out = ttft_phases(api, None, 0.0)
        self.assertNotIn("http", out)
        self.assertAlmostEqual(out["executor_wait"], 0.02)

    def test_request_arrival_time_reads_the_middleware_stamp(self):
        self.assertEqual(
            request_arrival_time(SimpleNamespace(scope={"sgl_http_start": 5.0})), 5.0
        )
        self.assertIsNone(request_arrival_time(SimpleNamespace(scope={})))
        self.assertIsNone(request_arrival_time(None))


class TestHttpTiming(CustomTestCase):
    def setUp(self):
        self.seen = []
        set_write_delay_observer(lambda stage, sec: self.seen.append((stage, sec)))
        self.addCleanup(set_write_delay_observer, None)

    def test_protocol_stamps_arrival_when_parsing_starts(self):
        class FakeHttpToolsProtocol:
            def on_message_begin(self):
                self.scope = {"type": "http"}

        fake = SimpleNamespace(HttpToolsProtocol=FakeHttpToolsProtocol)
        uvicorn_http_protocol.cache_clear()
        self.addCleanup(uvicorn_http_protocol.cache_clear)
        with mock.patch.dict(
            sys.modules, {"uvicorn.protocols.http.httptools_impl": fake}
        ):
            proto = uvicorn_http_protocol()()
        before = time.perf_counter()
        proto.on_message_begin()
        self.assertLessEqual(before, proto.scope["sgl_http_start"])
        self.assertLessEqual(proto.scope["sgl_http_start"], time.perf_counter())

    def test_middleware_keeps_protocol_stamp_and_times_writes(self):
        async def app(scope, receive, send):
            # The handler and tokenizer manager fill the shared phase times.
            pt = request_phase_times(SimpleNamespace(scope=scope))
            pt["first_token_time"] = time.perf_counter() - 0.2
            await send({"type": "http.response.start", "status": 200})
            await send({"type": "http.response.body", "body": b"", "more_body": True})
            await send(
                {"type": "http.response.body", "body": b"tok", "more_body": True}
            )
            await send(
                {"type": "http.response.body", "body": b"tok", "more_body": True}
            )
            pt["finished_time"] = time.perf_counter() - 0.1
            await send({"type": "http.response.body", "body": b""})

        sent = []

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "sgl_http_start": 5.0}
        asyncio.run(HttpStartMiddleware(app)(scope, None, send))
        self.assertEqual(scope["sgl_http_start"], 5.0)
        self.assertEqual(len(sent), 5)
        self.assertEqual([stage for stage, _ in self.seen], ["first_token", "finish"])
        self.assertGreaterEqual(self.seen[0][1], 0.2)
        self.assertGreaterEqual(self.seen[1][1], 0.1)

    def test_middleware_stamps_without_protocol_and_skips_untimed(self):
        async def app(scope, receive, send):
            await send({"type": "http.response.body", "body": b"x"})

        async def send(message):
            pass

        scope = {"type": "http"}
        asyncio.run(HttpStartMiddleware(app)(scope, None, send))
        self.assertIsInstance(scope["sgl_http_start"], float)
        self.assertEqual(self.seen, [])

    def test_write_before_first_token_is_not_timed(self):
        pt = {}
        on_response_write(pt, has_body=True, final=False)  # e.g. an SSE keepalive
        self.assertEqual(self.seen, [])
        self.assertNotIn("first_token_write", pt)

    def test_streaming_first_token_and_finish_reach_phase_times(self):
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        T0 = 1000.0
        pt = {}
        api = SimpleNamespace(
            phase_times=pt,
            created_time=T0,
            first_token_time=T0 + 0.5,
            finished_time=T0 + 0.5,
            tokenize_start_time=0.0,
            tokenize_finish_time=0.0,
            mm_preprocess_s=0.0,
            since_prefill_received=0.0,
            get_first_token_latency=lambda: 0.5,
            get_e2e_latency=lambda: 0.5,
            get_time_per_output_token=lambda n: None,
            get_decode_throughput=lambda n: None,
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
            obj=SimpleNamespace(stream=True),
            time_stats=api,
            ttft_observed=False,
            finished=True,
            ttft_parts=None,
        )
        recv = SimpleNamespace(
            completion_tokens=[1],
            finished_reasons=[{"type": "length"}],
        )
        from sglang.srt.managers.io_struct import RequestOutputStats

        request_stats = RequestOutputStats(
            prompt_tokens=10,
            cached_tokens=0,
            cached_tokens_details=None,
            retraction_count=0,
            image_tokens=0,
            audio_tokens=0,
            video_tokens=0,
            time_stats=None,
        )
        TokenizerManager.collect_metrics(tm, state, recv, 0, request_stats)
        self.assertEqual(pt["first_token_time"], T0 + 0.5)
        self.assertEqual(pt["finished_time"], T0 + 0.5)


class TestEventLoopLag(CustomTestCase):
    def test_blocked_loop_records_lag(self):
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        tm = TokenizerManager.__new__(TokenizerManager)
        tm.metrics_collector = _Recorder()

        async def scenario():
            task = asyncio.create_task(tm.watch_event_loop_lag(interval=0.02))
            await asyncio.sleep(0.06)
            time.sleep(0.3)  # block the loop
            await asyncio.sleep(0.06)
            task.cancel()

        asyncio.run(scenario())
        lags = [a[0] for a, _ in tm.metrics_collector.named("observe_event_loop_lag")]
        self.assertTrue(all(lag >= 0.0 for lag in lags))
        self.assertGreater(max(lags), 0.2)


def _patched(registry):
    return [
        mock.patch(
            f"prometheus_client.{cls}",
            partial(getattr(prometheus_client, cls), registry=registry),
        )
        for cls in ("Counter", "Gauge", "Histogram", "Summary")
    ]


class TestHttpTimingCollector(CustomTestCase):
    def test_tokenizer_collector_records_lag_and_write_delay(self):
        registry = prometheus_client.CollectorRegistry()
        for p in _patched(registry):
            p.start()
            self.addCleanup(p.stop)
        with get_context().override_server_args(
            prompt_tokens_buckets=None, generation_tokens_buckets=None
        ):
            c = TokenizerMetricsCollector(labels=dict(_LABELS))
        c.observe_event_loop_lag(0.07)
        c.observe_write_delay("first_token", 0.004)
        self.assertAlmostEqual(
            registry.get_sample_value("sglang:event_loop_lag_seconds_sum", _LABELS),
            0.07,
        )
        self.assertAlmostEqual(
            registry.get_sample_value(
                "sglang:request_write_delay_seconds_sum",
                {**_LABELS, "stage": "first_token"},
            ),
            0.004,
        )


if __name__ == "__main__":
    unittest.main()
