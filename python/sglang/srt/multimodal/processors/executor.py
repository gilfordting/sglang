import asyncio
import concurrent.futures
import copy
import queue
import threading
from typing import Any, Callable, Optional, TypeVar

import torch

T = TypeVar("T")


class _WorkerState(threading.local):
    def __init__(self):
        self.processor = None


class MultimodalProcessorExecutor:
    """Run processor calls on isolated, thread-local processor clones."""

    def __init__(
        self,
        resolve_processor: Callable[[], Any],
        max_workers: int,
        *,
        initializer: Optional[Callable[[], None]] = None,
    ):
        # Resolved per clone rather than captured here: a subclass keeps
        # customizing `_processor` after `super().__init__()` has already built
        # this pool, and a clone taken now would miss every one of those edits.
        self._resolve_processor = resolve_processor
        # Probe once, so a processor that cannot be cloned still falls back to
        # synchronous processing at startup instead of failing inside a worker.
        copy.deepcopy(resolve_processor())
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="sglang-mm-processor",
            initializer=initializer,
        )
        self._max_workers = max_workers
        self._worker_state = _WorkerState()
        self._clones: queue.SimpleQueue | None = None

    async def run(self, function: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        self._ensure_clones()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor, self._run, function, args, kwargs
        )

    def _ensure_clones(self) -> None:
        """Clone the processor once per worker, on the event-loop thread.

        Workers used to clone lazily, under a lock only workers took, while the
        loop thread and the workers' token-count helpers kept using the shared
        processor; a deepcopy that overlapped those uses failed with
        "OrderedDict mutated during iteration". Here no worker has run yet and
        the loop thread is busy cloning, so nothing else touches the processor,
        and no clone is ever taken after this.
        """
        if self._clones is not None:
            return
        clones: queue.SimpleQueue = queue.SimpleQueue()
        for _ in range(self._max_workers):
            clones.put(copy.deepcopy(self._resolve_processor()))
        self._clones = clones

    def _run(
        self,
        function: Callable[..., T],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> T:
        processor = self._worker_state.processor
        if processor is None:
            # The pool never runs more threads than clones, so one is waiting.
            processor = self._clones.get_nowait()
            self._worker_state.processor = processor
        try:
            return function(*args, processor=processor, **kwargs)
        finally:
            # A worker that preprocessed on the GPU keeps its peak image buffers
            # in the caching allocator. The tokenizer shares that GPU with a
            # scheduler rank, so hand them back after every call.
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()

    def shutdown(self) -> None:
        self._executor.shutdown()
