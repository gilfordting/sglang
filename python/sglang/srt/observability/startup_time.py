from __future__ import annotations

import time
from collections.abc import Iterable, Mapping

from sglang.srt.model_executor.graph_memory_usage import (
    empty_graph_time_usage,
    merge_graph_time_usage,
)


def build_scheduler_startup_time(
    *,
    target_load_weight: float,
    draft_load_weight: float,
    kv_cache_allocation: float,
    scheduler_e2e: float,
    target_cuda_graph: Mapping[str, float] | None,
    draft_cuda_graph: Mapping[str, float] | None,
    extra_phases: Mapping[str, float] | None = None,
) -> dict:
    """``extra_phases`` are further scalar durations (distributed_init,
    model_worker, kv_cache_build); each is exported as its own phase."""
    return {
        "load_weight": target_load_weight + draft_load_weight,
        "kv_cache_allocation": kv_cache_allocation,
        "scheduler_e2e": scheduler_e2e,
        **(extra_phases or {}),
        "cuda_graph": merge_graph_time_usage(
            target_cuda_graph,
            draft_cuda_graph,
        ),
    }


def aggregate_scheduler_startup_times(
    startup_times: Iterable[Mapping | None],
) -> dict:
    """Return critical-path startup durations across scheduler ranks."""
    result = {
        "load_weight": 0.0,
        "kv_cache_allocation": 0.0,
        "scheduler_e2e": 0.0,
        "cuda_graph": empty_graph_time_usage(),
    }
    for startup_time in startup_times:
        if not startup_time:
            continue
        for phase, duration in startup_time.items():
            if phase != "cuda_graph":
                result[phase] = max(result.get(phase, 0.0), float(duration))
        for phase, duration in startup_time.get("cuda_graph", {}).items():
            result["cuda_graph"][phase] = max(
                result["cuda_graph"].get(phase, 0.0), float(duration)
            )
    return result


def build_engine_startup_time(
    scheduler_startup_times: Iterable[Mapping | None],
    *,
    tokenizer_e2e: float,
    launcher_import: float | None = None,
) -> dict:
    """``launcher_import``: seconds from the launcher process starting to the
    engine's startup clock (Python and SGLang imports, config and args), which
    ``tokenizer_e2e`` does not cover."""
    result = aggregate_scheduler_startup_times(scheduler_startup_times)
    result["tokenizer_e2e"] = tokenizer_e2e
    if launcher_import is not None:
        result["launcher_import"] = launcher_import
    return result


def process_start_time() -> float | None:
    """When this process started, in Unix seconds; None if unknown."""
    try:
        import psutil

        return psutil.Process().create_time()
    except Exception:
        return None


def launcher_import_seconds(startup_tic: float) -> float | None:
    """Seconds from this process starting to `startup_tic` (a perf_counter
    stamp); None if the start time is unknown."""
    started = process_start_time()
    if started is None:
        return None
    tic_wall = time.time() - (time.perf_counter() - startup_tic)
    return max(0.0, tic_wall - started)
