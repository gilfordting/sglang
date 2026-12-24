"""Startup phases exported beyond the fixed ones."""

import unittest

import time

from sglang.srt.observability.startup_time import (
    aggregate_scheduler_startup_times,
    build_engine_startup_time,
    build_scheduler_startup_time,
    launcher_import_seconds,
    process_start_time,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestStartupPhases(CustomTestCase):
    def test_extra_phases_are_exported_and_aggregated_by_max(self):
        first = build_scheduler_startup_time(
            target_load_weight=1.0,
            draft_load_weight=0.0,
            kv_cache_allocation=2.0,
            scheduler_e2e=10.0,
            target_cuda_graph={"capture": 3.0},
            draft_cuda_graph=None,
            extra_phases={"model_worker": 4.0, "kv_cache_build": 5.0},
        )
        second = dict(first, model_worker=6.0)
        self.assertEqual(first["kv_cache_build"], 5.0)
        merged = aggregate_scheduler_startup_times([first, second])
        self.assertEqual(merged["model_worker"], 6.0)
        self.assertEqual(merged["kv_cache_build"], 5.0)

    def test_launcher_import_is_the_time_from_process_start_to_the_clock(self):
        started = process_start_time()
        self.assertIsNotNone(started)
        self.assertLessEqual(started, time.time())
        tic = time.perf_counter() - 2.0  # a startup clock begun 2 s ago
        took = launcher_import_seconds(tic)
        self.assertAlmostEqual(took, time.time() - 2.0 - started, delta=0.5)
        engine = build_engine_startup_time([], tokenizer_e2e=1.0, launcher_import=3.0)
        self.assertEqual(engine["launcher_import"], 3.0)
        self.assertNotIn(
            "launcher_import", build_engine_startup_time([], tokenizer_e2e=1.0)
        )


if __name__ == "__main__":
    unittest.main()
