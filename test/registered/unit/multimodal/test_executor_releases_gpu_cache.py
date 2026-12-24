import unittest
from unittest.mock import patch

from sglang.srt.multimodal.processors import executor as executor_module
from sglang.srt.multimodal.processors.executor import MultimodalProcessorExecutor
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(1.0, "base-a-test-cpu")


class TestExecutorReleasesGpuCache(unittest.TestCase):
    def _run(self, function, initialized):
        executor = MultimodalProcessorExecutor.__new__(MultimodalProcessorExecutor)
        executor._worker_state = executor_module._WorkerState()
        executor._worker_state.processor = object()
        torch = executor_module.torch
        with (
            patch.object(torch.cuda, "is_initialized", return_value=initialized),
            patch.object(torch.cuda, "empty_cache") as empty_cache,
        ):
            try:
                return executor._run(function, (), {}), empty_cache
            except RuntimeError:
                return None, empty_cache

    def test_cache_released_after_success_and_failure(self):
        result, empty_cache = self._run(lambda processor: 3, initialized=True)
        self.assertEqual(result, 3)
        empty_cache.assert_called_once()

        def fail(processor):
            raise RuntimeError("boom")

        _, empty_cache = self._run(fail, initialized=True)
        empty_cache.assert_called_once()

    def test_cpu_only_worker_does_not_touch_cuda(self):
        _, empty_cache = self._run(lambda processor: 3, initialized=False)
        empty_cache.assert_not_called()


if __name__ == "__main__":
    unittest.main()
