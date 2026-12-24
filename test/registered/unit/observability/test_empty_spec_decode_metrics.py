"""Speculative decode reports remain defined for abort-only intervals."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.scheduler_components import metrics_reporter
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    SchedulerMetricsReporter,
)
from sglang.srt.observability.metrics_collector import SchedulerStats
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestEmptySpecDecodeMetrics(unittest.TestCase):
    def reporter(self, accepted, rounds, correct):
        reporter = SchedulerMetricsReporter.__new__(SchedulerMetricsReporter)
        reporter.current_scheduler_metrics_enabled = True
        reporter.is_stats_logging_rank = False
        reporter.enable_mfu_metrics = False
        reporter.scheduler_status_logger = None
        reporter.forward_ct_decode = 1
        reporter.decode_log_interval = 1
        reporter.last_decode_stats_tic = 1.0
        reporter.num_generated_tokens = 0
        reporter.num_retracted_reqs = reporter.num_paused_reqs = 0
        reporter.fwd_occupancy = 0
        reporter._graph_backend_label = "cuda graph"
        reporter.spec_num_accept_tokens = accepted
        reporter.spec_num_correct_drafts = correct
        reporter.spec_num_forward_ct = rounds
        reporter.spec_num_cap_tokens = reporter.spec_num_block_accept_tokens = 0
        reporter.spec_total_num_accept_tokens = 11
        reporter.spec_total_num_forward_ct = 3
        reporter.stats = SchedulerStats()
        reporter.metrics_collector = Mock()
        reporter._calculate_utilization = Mock()
        reporter._update_lora_metrics = Mock()
        reporter._log_hicache_stats = Mock()
        reporter._update_queue_stats = Mock()
        reporter._active_spec_config_snapshot = Mock(
            return_value={"num_steps": 1, "num_draft_tokens": 8}
        )
        observer = Mock()
        observer.get_pool_stats.return_value.get_decode_usage_msg_parts.return_value = []
        observer.streaming_session_count.return_value = 0
        observer.session_held_tokens.return_value = 0
        spec_algorithm = SimpleNamespace(is_none=lambda: False, is_dspark=lambda: False)
        reporter.scheduler = SimpleNamespace(
            running_batch=SimpleNamespace(
                reqs=[],
                seq_lens_cpu=None,
                forward_iter=1,
                dp_cooperation_info=None,
                spec_algorithm=spec_algorithm,
                batch_size=lambda: 0,
            ),
            waiting_queue=[],
            grammar_manager=[],
            spec_algorithm=spec_algorithm,
            pool_stats_observer=observer,
            disaggregation_mode=DisaggregationMode.NULL,
            enable_priority_scheduling=False,
            kv_events_publisher=Mock(),
        )
        return reporter

    def test_empty_and_nonempty_intervals_publish_valid_acceptance(self):
        # Numerical-fault aborts are excluded from successful-round counters.
        # They must not make the scheduler crash while publishing the interval.
        for accepted, rounds, correct in ((0, 0, 0), (7, 2, 5)):
            with self.subTest(rounds=rounds):
                reporter = self.reporter(accepted, rounds, correct)
                with (
                    get_context().override_server_args(
                        speculative_algorithm="DFLASH",
                        speculative_num_draft_tokens=8,
                        language_only=False,
                    ),
                    patch.object(metrics_reporter, "RECORD_STEP_TIME", False),
                    patch.object(
                        metrics_reporter, "ENABLE_METRICS_DEVICE_TIMER", False
                    ),
                    patch.object(
                        metrics_reporter.time, "perf_counter", return_value=2.0
                    ),
                ):
                    reporter.report_decode_stats(can_run_cuda_graph=True)
                self.assertEqual(
                    reporter.stats.spec_accept_length,
                    accepted / rounds if rounds else 0,
                )
                self.assertEqual(
                    reporter.stats.spec_accept_rate,
                    correct / (rounds * 7) if rounds else 0,
                )
                self.assertEqual(reporter.spec_total_num_accept_tokens, 11 + accepted)
                self.assertEqual(reporter.spec_total_num_forward_ct, 3 + rounds)
                self.assertEqual(reporter.spec_num_forward_ct, 0)
                reporter.metrics_collector.log_stats.assert_called_once_with(
                    reporter.stats
                )
                reporter.scheduler.kv_events_publisher.publish_kv_events.assert_called_once()


if __name__ == "__main__":
    unittest.main()
