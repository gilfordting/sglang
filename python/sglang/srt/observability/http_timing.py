"""HTTP arrival and response write timing.

TTFT and E2E start when the request reaches user space, not when the handler
runs: uvicorn's httptools protocol (or, without httptools, HttpStartMiddleware)
stamps the arrival, so reading, parsing and validating the body count. The
middleware also times the response body writes against the engine's first-token
and finish stamps, which is time TTFT and E2E do not include.
"""

from __future__ import annotations

import functools
import time
from typing import Callable, Dict, Optional


@functools.lru_cache(maxsize=None)
def uvicorn_http_protocol():
    """uvicorn's httptools protocol, stamping scope["sgl_http_start"] when it
    starts parsing a request: the earliest point user space sees it. Wait before
    the event loop reads the socket shows in sglang:event_loop_lag_seconds.

    "auto" without httptools; HttpStartMiddleware then stamps instead.
    """
    try:
        from uvicorn.protocols.http.httptools_impl import HttpToolsProtocol
    except ImportError:
        return "auto"

    class ArrivalStampingHttpToolsProtocol(HttpToolsProtocol):
        def on_message_begin(self) -> None:
            ts = time.perf_counter()
            super().on_message_begin()
            scope = getattr(self, "scope", None)
            if isinstance(scope, dict):
                scope["sgl_http_start"] = ts

    return ArrivalStampingHttpToolsProtocol


# Called with (stage, seconds) for each response write timed by
# HttpStartMiddleware; set by the tokenizer manager when metrics are on.
_write_delay_observer: Optional[Callable[[str, float], None]] = None


def set_write_delay_observer(fn: Optional[Callable[[str, float], None]]) -> None:
    global _write_delay_observer
    _write_delay_observer = fn


def on_response_write(pt: Dict[str, float], has_body: bool, final: bool) -> None:
    """Time a response body write against the engine's stamps in pt.

    first_token: first non-empty write after the first token (streaming only;
    the tokenizer manager sets first_token_time only for streams), i.e. the time
    the first token spends being detokenized, serialized and queued for the
    socket after TTFT ends. finish: the last write after finished_time, where
    E2E ends.
    """
    observer = _write_delay_observer
    if observer is None:
        return
    now = time.perf_counter()
    first = pt.get("first_token_time")
    if first and has_body and "first_token_write" not in pt:
        pt["first_token_write"] = now
        observer("first_token", max(now - first, 0.0))
    finished = pt.get("finished_time")
    if final and finished:
        observer("finish", max(now - finished, 0.0))


class HttpStartMiddleware:
    """Outermost ASGI middleware: stamps scope["sgl_http_start"] on arrival when
    the server protocol has not already, and times response body writes."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        scope.setdefault("sgl_http_start", time.perf_counter())

        async def timed_send(message):
            if message.get("type") == "http.response.body":
                pt = scope.get("sgl_phase_times")
                if pt:
                    on_response_write(
                        pt,
                        bool(message.get("body")),
                        not message.get("more_body", False),
                    )
            await send(message)

        await self.app(scope, receive, timed_send)


def request_arrival_time(raw_request) -> Optional[float]:
    """HttpStartMiddleware's arrival stamp (perf_counter), or None.

    Handlers start a request's clock (received_time) here rather than at
    handler entry, so TTFT and E2E include reading, parsing and validating the
    body, which FastAPI does before the handler runs.
    """
    scope = getattr(raw_request, "scope", None)
    ts = scope.get("sgl_http_start") if isinstance(scope, dict) else None
    return ts if isinstance(ts, float) else None
