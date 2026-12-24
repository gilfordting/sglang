"""Log why a request got a 4xx, without the request's content.

Off unless SGLANG_LOG_CLIENT_ERRORS=1. With it on, each 4xx response the
OpenAI-compatible handlers build logs one INFO line:

    client_error status=400 type=BadRequest bytes=144 at=handle_request
    exc=ValueError<-ConversionError len=69
    shape="Invalid json schema: one of `type`, `anyOf`, `$ref` field is required"

`type` is the error type the server set, when it is shaped like a name. `bytes`
is the response body's size, `exc` the exception being handled (and
what it was raised from), `at` the function that built the response. `shape`
is the first line of the error message reduced to its wording: a quoted span
is kept only when it is a protocol or JSON Schema keyword, a bracketed value
never, and an unquoted word only when it is plain ASCII letters; everything
else (names, numbers, ids, values) becomes `_`. A request that fails Pydantic
validation logs each error's location and Pydantic error type instead, never
its input.
"""

import logging
import os
import re
import sys
from typing import Any, Optional

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_LOG_CLIENT_ERRORS", "").strip().lower() in (
    "1",
    "true",
    "yes",
)

_MAX_SHAPE = 200
_MAX_WORD = 24
_MAX_ERRORS = 6
_MAX_CHAIN = 4

# Field names and keywords of the chat protocol and JSON Schema. A quoted span
# is kept only when it is one of these; anything else is the client's.
_VOCABULARY = frozenset(
    """
    $defs $ref additionalProperties allOf anyOf arguments array assistant boolean
    const content date date-time developer duration email enum file format function
    high hostname id image_url integer ipv4 ipv6 items json json_object json_schema
    latest_reminder low max max_completion_tokens max_tokens medium messages minimal
    name none null number object oneOf parameters pattern properties reasoning_effort
    required response_format role schema strict string system text time tool
    tool_call_id tool_calls tool_choice tools type user uuid xhigh
    frequency_penalty logit_bias logprobs max_new_tokens min_new_tokens min_p n
    presence_penalty regex repetition_penalty sampling_seed stop stream temperature
    tool_call_ids top_k top_logprobs top_p
    """.split()
)
_QUOTED = re.compile(r"'([^'\n]*)'|\"([^\"\n]*)\"|`([^`\n]*)`")
_BRACKETED = re.compile(r"\[[^\[\]]*\]|\{[^{}]*\}")
_PLAIN_WORD = re.compile(r"[A-Za-z]{1,%d}(?:'[a-z]{1,2})?" % _MAX_WORD)
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,47}")
_ROUTE = re.compile(r"[A-Za-z0-9_/.-]{1,64}")
_EDGES = "'\"`()<>.,:;!?"


def _keep(token: str) -> bool:
    core = token.strip(_EDGES)
    return core in ("", "_") or core in _VOCABULARY or bool(_PLAIN_WORD.fullmatch(core))


def message_shape(message: Any) -> str:
    """The first line of `message` with request content replaced by `_`."""
    lines = str(message).splitlines()
    line = lines[0] if lines else ""

    def quoted(match: "re.Match[str]") -> str:
        quote = match.group(0)[0]
        span = next(group for group in match.groups() if group is not None)
        return match.group(0) if span in _VOCABULARY else f"{quote}_{quote}"

    for _ in range(4):  # nested lists and objects, innermost first
        line, replaced = _BRACKETED.subn("_", line)
        if not replaced:
            break
    line = _QUOTED.sub(quoted, line)
    line = " ".join(token if _keep(token) else "_" for token in line.split())
    return line[:_MAX_SHAPE]


def _exception_chain(exc: Optional[BaseException]) -> str:
    names = []
    while exc is not None and len(names) < _MAX_CHAIN:
        names.append(type(exc).__name__)
        exc = exc.__cause__
    return "<-".join(names) or "None"


def _body_bytes(response: Any) -> int:
    body = getattr(response, "body", None)
    return len(body) if isinstance(body, (bytes, bytearray)) else -1


def _name(part: Any) -> str:
    """A field name, list index, union member or Pydantic error type; `_` for
    anything that is not shaped like one (a client's dictionary key)."""
    if isinstance(part, int):
        return str(part)
    part = str(part).split("[", 1)[0]  # function-after[validator(), Model]
    return part if _NAME.fullmatch(part) else "_"


def log_client_error(response: Any, err_type: Any, message: Any) -> None:
    """Log an error response a handler built; call it from where the response is
    built, so an exception being handled there is the one reported."""
    if not ENABLED:
        return
    try:
        status = getattr(response, "status_code", 0)
        if not 400 <= status < 500:
            return
        frame = sys._getframe(1)
        while frame.f_back is not None and frame.f_code.co_name == "create_error_response":
            frame = frame.f_back
        caller = frame.f_code.co_name
        logger.info(
            'client_error status=%d type=%s bytes=%d at=%s exc=%s len=%d shape="%s"',
            status,
            _name(err_type),  # set by the server, e.g. BadRequestError
            _body_bytes(response),
            caller,
            _exception_chain(sys.exc_info()[1]),
            len(str(message)),
            message_shape(message),
        )
    except Exception:  # noqa: BLE001 - diagnostics must never fail a response
        logger.debug("client_error logging failed", exc_info=False)


def log_validation_error(response: Any, route: str, errors: Any) -> None:
    """Log a request Pydantic rejected: where each error is and its type."""
    if not ENABLED:
        return
    try:
        status = getattr(response, "status_code", 0)
        if not 400 <= status < 500:
            return
        errors = list(errors)
        shown = []
        for error in errors[:_MAX_ERRORS]:
            loc = ".".join(_name(part) for part in error.get("loc", ()))
            shown.append(f"{loc}:{_name(error.get('type', ''))}")
        logger.info(
            "client_error status=%d type=RequestValidationError bytes=%d route=%s "
            "errors=%d %s",
            status,
            _body_bytes(response),
            route if _ROUTE.fullmatch(route) else "_",
            len(errors),
            " ".join(shown),
        )
    except Exception:  # noqa: BLE001 - diagnostics must never fail a response
        logger.debug("client_error logging failed", exc_info=False)
