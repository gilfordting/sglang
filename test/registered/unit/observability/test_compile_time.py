"""Kernel compile time accounting."""

import unittest

from sglang.srt.observability import compile_time
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestCompileTime(CustomTestCase):
    def setUp(self):
        compile_time._totals.clear()

    def test_only_the_outermost_compile_counts(self):
        with compile_time.compiling("triton_autotune"):
            with compile_time.compiling("triton"):
                pass
        self.assertEqual(list(compile_time.totals()), ["triton_autotune"])
        self.assertEqual(compile_time.total(), compile_time.totals()["triton_autotune"])

    def test_totals_add_up_by_kind(self):
        with compile_time.compiling("aiter"):
            pass
        with compile_time.compiling("sglang_jit"):
            pass
        with compile_time.compiling("aiter"):
            pass
        self.assertEqual(set(compile_time.totals()), {"aiter", "sglang_jit"})
        self.assertAlmostEqual(
            compile_time.total(), sum(compile_time.totals().values())
        )

    def test_wrapped_function_is_timed_and_keeps_its_result(self):
        class Owner:
            @staticmethod
            def build(x):
                return x + 1

        self.assertTrue(compile_time._wrap(Owner, "build", "tilelang"))
        self.assertEqual(Owner.build(1), 2)
        self.assertIn("tilelang", compile_time.totals())
        # Wrapping twice is a no-op.
        self.assertFalse(compile_time._wrap(Owner, "build", "tilelang"))

    def test_a_compile_inside_torch_compile_counts_once(self):
        compile_time._begin()
        with compile_time.compiling("triton"):
            pass
        compile_time._end("torch_compile")
        self.assertEqual(list(compile_time.totals()), ["torch_compile"])

    def test_an_end_without_a_begin_is_ignored(self):
        compile_time._end("torch_compile")
        self.assertEqual(compile_time.totals(), {})
        with compile_time.compiling("aiter"):
            pass
        self.assertIn("aiter", compile_time.totals())

    def test_torch_compile_is_timed_through_dynamo_callbacks(self):
        import torch

        compile_time.install()
        self.assertIn("torch._dynamo.callback_handler", compile_time._installed)
        fn = torch.compile(lambda x: x * 2 + 1, backend="eager")
        self.assertEqual(fn(torch.ones(2)).tolist(), [3.0, 3.0])
        self.assertGreater(compile_time.totals().get("torch_compile", 0.0), 0.0)


if __name__ == "__main__":
    unittest.main()
