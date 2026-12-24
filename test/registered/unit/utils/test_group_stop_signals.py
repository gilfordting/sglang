"""Worker subprocesses outlive a group-delivered stop bundle.

Shutdown is coordinated by the tokenizer manager: on a stop signal it drains
in-flight requests, then stops its workers explicitly. Orchestrators deliver
the stop to the whole process group (Modal sends SIGTERM and SIGINT together),
so every worker the drain depends on must survive those signals, without
handing an ignored disposition to the helpers it execs.
"""

import ast
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import sglang
from sglang.srt.utils.process import ignore_group_stop_signals
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SRT_DIR = Path(sglang.__file__).parent / "srt"

# Entry points of the worker processes that must keep running through a drain
# and are not covered by inline handlers (scheduler, detokenizer).
WORKER_ENTRY_POINTS = [
    ("managers/data_parallel_controller.py", "run_data_parallel_controller_process"),
    ("managers/multi_tokenizer_mixin.py", "run_multi_detokenizer_router_process"),
    ("multimodal/processors/base_processor.py", "_init_cpu_worker"),
]

CHILD_SCRIPT = textwrap.dedent("""
    import os, signal, subprocess, sys
    from sglang.srt.utils.process import ignore_group_stop_signals

    ignore_group_stop_signals()
    os.kill(os.getpid(), signal.SIGTERM)
    os.kill(os.getpid(), signal.SIGINT)
    print("survived", flush=True)
    # A helper this worker execs must get the default disposition back.
    probe = (
        "import signal;"
        "print(signal.getsignal(signal.SIGTERM) is signal.SIG_DFL,"
        " signal.getsignal(signal.SIGINT) is not signal.SIG_IGN)"
    )
    sys.exit(subprocess.run([sys.executable, "-c", probe]).returncode)
    """)


class TestIgnoreGroupStopSignals(CustomTestCase):
    def test_installs_noop_handlers_not_sig_ign(self):
        old_int = signal.getsignal(signal.SIGINT)
        old_term = signal.getsignal(signal.SIGTERM)
        try:
            ignore_group_stop_signals()
            for signum in (signal.SIGINT, signal.SIGTERM):
                handler = signal.getsignal(signum)
                self.assertTrue(callable(handler))
                self.assertIsNot(handler, signal.SIG_IGN)
                self.assertIsNot(handler, signal.default_int_handler)
                self.assertIsNone(handler(signum, None))
        finally:
            signal.signal(signal.SIGINT, old_int)
            signal.signal(signal.SIGTERM, old_term)

    def test_worker_survives_stop_bundle_and_exec_resets_disposition(self):
        result = subprocess.run(
            [sys.executable, "-c", CHILD_SCRIPT],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split(), ["survived", "True", "True"])

    def test_drain_critical_workers_install_the_handlers(self):
        for rel_path, func_name in WORKER_ENTRY_POINTS:
            with self.subTest(func=func_name):
                tree = ast.parse((SRT_DIR / rel_path).read_text())
                funcs = [
                    node
                    for node in ast.walk(tree)
                    if isinstance(node, ast.FunctionDef) and node.name == func_name
                ]
                self.assertEqual(len(funcs), 1)
                called = {
                    node.func.id
                    for node in ast.walk(funcs[0])
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                }
                self.assertIn("ignore_group_stop_signals", called)

    def test_no_worker_entry_point_uses_sig_ign_for_the_stop_bundle(self):
        for rel_path in {path for path, _ in WORKER_ENTRY_POINTS} | {
            "utils/process.py"
        }:
            with self.subTest(path=rel_path):
                tree = ast.parse((SRT_DIR / rel_path).read_text())
                attrs = {
                    node.attr
                    for node in ast.walk(tree)
                    if isinstance(node, ast.Attribute)
                }
                self.assertNotIn("SIG_IGN", attrs)
