"""Time spent building kernels in this process, by compiler.

Kernels are built the first time a shape needs them, which at startup is mostly
during CUDA graph capture, so a capture's duration mixes two different costs:
recording graphs (paid on every start) and compiling or tuning kernels (paid
only when the kernel caches miss). This module adds up the second so startup
timing can report them apart.

Each compiler's entry point is wrapped once per process (``install``). Only the
outermost compile on a thread counts, so a Triton compile inside an autotune
benchmark, or an aiter build that compiles Triton, is not counted twice. A rank
that waits for another rank's build (aiter's file baton, SGLang's build lock)
counts the wait, since its startup is blocked just the same.

Kinds:
  aiter            aiter's HIP/C++ module builds (``aiter.jit.core.build_module``)
  triton           Triton kernel compiles, including loads from its disk cache
  triton_autotune  Triton autotuning benchmarks (``Autotuner._bench``)
  sglang_jit       SGLang's own JIT kernels (``kernels.jit`` ninja builds)
  tilelang         TileLang kernel compiles
  flashinfer       FlashInfer JIT module builds (``JitSpec.build``: nvcc and its CuTe DSL modules)
  flashinfer_cubin FlashInfer downloads of prebuilt TRT-LLM cubins missing from its cache
  cute_dsl         CuTe DSL compiles (``cute.compile``)
  deep_gemm        SGLang's DeepGEMM precompile, including the wait for the rank that builds
  torch_compile    torch.compile (Dynamo tracing and Inductor, through Dynamo's compile callbacks)

DeepGEMM builds kernels inside its C++ extension, so a DeepGEMM kernel built
outside SGLang's precompile (``SGLANG_JIT_DEEPGEMM_PRECOMPILE=0``, or a shape
the precompile didn't cover) is not timed.
"""

from __future__ import annotations

import functools
import logging
import sys
import threading
import time
from contextlib import contextmanager

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_local = threading.local()
_totals: dict[str, float] = {}
_installed: list[str] = []


def _begin() -> None:
    depth = getattr(_local, "depth", 0)
    _local.depth = depth + 1
    if depth == 0:
        _local.tic = time.perf_counter()


def _end(kind: str) -> None:
    depth = getattr(_local, "depth", 0) - 1
    if depth < 0:  # an end without a begin on this thread
        return
    _local.depth = depth
    if depth == 0:
        elapsed = time.perf_counter() - _local.tic
        with _lock:
            _totals[kind] = _totals.get(kind, 0.0) + elapsed


@contextmanager
def compiling(kind: str):
    """Count the enclosed time as kernel compilation of ``kind`` (outermost only)."""
    _begin()
    try:
        yield
    finally:
        _end(kind)


def _wrap(owner, attr: str, kind: str) -> bool:
    fn = getattr(owner, attr, None)
    if fn is None or getattr(fn, "_compile_time_kind", None):
        return False

    @functools.wraps(fn)
    def timed(*args, **kwargs):
        with compiling(kind):
            return fn(*args, **kwargs)

    setattr(timed, "_compile_time_kind", kind)
    setattr(owner, attr, timed)
    # Modules that imported the function by name before now hold the original; point them at the wrapper too.
    for mod in list(sys.modules.values()):
        try:
            if getattr(mod, attr, None) is fn:
                setattr(mod, attr, timed)
        except Exception:  # noqa: BLE001 - lazy or odd modules
            continue
    _installed.append(f"{getattr(owner, '__name__', owner)}.{attr}")
    return True


def install() -> list[str]:
    """Wrap every compiler entry point importable here; returns what was wrapped."""
    if _installed:
        return list(_installed)
    try:
        import aiter.jit.core as aiter_core

        _wrap(aiter_core, "build_module", "aiter")
    except Exception:  # noqa: BLE001 - not every platform ships aiter
        pass
    try:
        import triton.compiler.compiler as triton_compiler

        _wrap(triton_compiler, "compile", "triton")
        import triton.compiler as triton_compiler_pkg

        if getattr(triton_compiler_pkg, "compile", None) is not getattr(
            triton_compiler, "compile", None
        ):
            _wrap(triton_compiler_pkg, "compile", "triton")
        # Triton 3.7's JITFunction imports `compile` from triton.compiler when it first runs and keeps it as
        # self.compile, so wrapping the package attribute before then is enough.
        from triton.runtime.autotuner import Autotuner

        _wrap(Autotuner, "_bench", "triton_autotune")
    except Exception:  # noqa: BLE001
        pass
    try:
        import tilelang

        _wrap(tilelang, "compile", "tilelang")
    except Exception:  # noqa: BLE001
        pass
    try:
        from flashinfer.jit import core as fi_core

        classes = [fi_core.JitSpec]
        while classes:
            cls = classes.pop()
            classes.extend(cls.__subclasses__())
            if "build" in cls.__dict__ and not getattr(
                cls.__dict__["build"], "__isabstractmethod__", False
            ):
                _wrap(cls, "build", "flashinfer")
        # JitSpecCuteDsl lives in its own module, imported lazily by FlashInfer.
        try:
            from flashinfer.jit import cute_dsl_core

            if "build" in cute_dsl_core.JitSpecCuteDsl.__dict__:
                _wrap(cute_dsl_core.JitSpecCuteDsl, "build", "flashinfer")
        except Exception:  # noqa: BLE001
            pass
        from flashinfer.jit import cubin_loader

        _wrap(cubin_loader, "download_file", "flashinfer_cubin")
    except Exception:  # noqa: BLE001 - not every platform ships FlashInfer
        pass
    try:
        from cutlass.base_dsl.compiler import CompileCallable

        # cute.compile and cute.compile[options] are both CompileCallable instances that call _compile.
        _wrap(CompileCallable, "_compile", "cute_dsl")
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch._dynamo

        handler = torch._dynamo.callback_handler
        # Dynamo runs these once around the outermost compile; Inductor's own Triton compiles nest inside.
        handler.register_start_callback(lambda _args: _begin())
        handler.register_end_callback(lambda _args: _end("torch_compile"))
        _installed.append("torch._dynamo.callback_handler")
    except Exception:  # noqa: BLE001
        pass
    logger.info(
        "Kernel compile timing on: %s", ", ".join(_installed) or "no compiler found"
    )
    return list(_installed)


def totals() -> dict[str, float]:
    with _lock:
        return dict(_totals)


def total() -> float:
    with _lock:
        return sum(_totals.values())
