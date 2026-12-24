"""Low-cardinality counters of the HTTP front's 4xx answers.

Labels are a fixed route set, the status and a fixed error class; paths and
error text are never exported.
"""

import json
import re
from functools import cache

_ROUTES = frozenset(
    {
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/embeddings",
        "/generate",
    }
)
_READ_BYTES = 16384
_STATUS_CLASSES = {
    401: "auth",
    403: "auth",
    405: "method_not_allowed",
    413: "too_large",
    415: "media_type",
    422: "validation",
    429: "rate_limit",
}

# Match engine diagnostics, not arbitrary fields such as a tool name or input.
# More specific failures precede generic wrappers.
_MESSAGES = (
    (
        "adaptive_thinking",
        r"requires adaptive thinking|always-on and cannot be disabled via Anthropic thinking",
    ),
    ("reasoning", r"thinking[._](type|mode) must be|reasoning[_ ]effort"),
    ("messages_empty", r"messages cannot be empty|prompt cannot be empty"),
    ("messages_shape", r"root message must be the first"),
    ("too_many_media", r"(image|video|audio) count \d+ exceeds limit"),
    (
        "context_too_long",
        r"max_completion_tokens is too large|maximum context length|exceeds the model's context length|exceeds the KV memory budget|is longer than the model|exceeds the maximum number of tokens",
    ),
    (
        "tool_history",
        r"missing tool outputs|have no tool message|tool message must follow|unanswered tool call|function\.arguments must be|(?:duplicate|unmatched) tool (?:call|output) id",
    ),
    ("tool_choice", r"tool[_ ]choice|not declared in tools|not found in tools list"),
    ("tool_names", r"tool names must be unique|function tools must include a name"),
    (
        "tool_schema",
        r"function has invalid .parameters.|schema is too deeply nested|invalid tool schema",
    ),
    ("chat_template", r"chat_template is not allowed|chat_template_kwargs cannot set"),
    ("grammar", r"grammar|json_schema|structural_tag|xgrammar"),
    ("model_not_found", r"^(?:the )?model .* (?:not found|does not exist)"),
    (
        "sampling",
        r"temperature|top_p|top_k|min_p|frequency_penalty|presence_penalty|max_tokens|max_completion_tokens",
    ),
    (
        "media",
        r"multimodal|media URL|video data|audio data|image placeholder|image tokens",
    ),
)
_PATTERNS = tuple((key, re.compile(pattern, re.I)) for key, pattern in _MESSAGES)


def _classify(status, body):
    if status in _STATUS_CLASSES:
        return _STATUS_CLASSES[status]
    if body.startswith((b"decompress failed", b"unsupported x-body-compressed")):
        return "decompression"
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        # Pydantic includes rejected input, so its JSON can exceed the read cap.
        return "validation" if b" validation error" in body[:256] else "other"
    if not isinstance(data, dict):
        return "other"
    # Chat Completions has a flat envelope, Responses and Messages nest errors.
    error = data.get("error", data)
    if not isinstance(error, dict):
        return "other"
    message = error.get("message", "")
    if not isinstance(message, str):
        return "other"
    if re.match(r"\d+ validation errors?\b", message) or ": Field required" in message:
        return "validation"
    if re.search(
        r"loading image data|decode image|identify image file|^image[_ ]url|error while loading data imagedata",
        message,
        re.I,
    ):
        if re.search(r"timed out|timeout", message, re.I):
            return "image_timeout"
        if re.search(
            r"decode image|identify image file|invalid base64|non-base64 digit|incorrect padding|decompressionbomb",
            message,
            re.I,
        ):
            return "image_decode"
        if re.search(
            r"media URL|connectionpool|failed to (fetch|download)|(?:client|server) error:",
            message,
            re.I,
        ):
            return "image_fetch"
        return "image_load"
    for label, pattern in _PATTERNS:
        if pattern.search(message):
            return label
    return "other"


@cache
def _counter():
    # Import only after SGLang sets PROMETHEUS_MULTIPROC_DIR for tokenizer workers.
    from prometheus_client import Counter

    return Counter(
        "sglang:gang_client_error_total",
        "4xx answers of the HTTP front by route, status and class",
        ["route", "status", "class"],
    )


class ClientErrorClassMiddleware:
    """Observe only a bounded prefix of 4xx replies, forwarding every ASGI event."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        status = 0
        body = None

        async def counted(event):
            nonlocal status, body
            if event["type"] == "http.response.start":
                status = event["status"]
                if 400 <= status < 500:
                    body = bytearray()
            elif body is not None and event["type"] == "http.response.body":
                try:
                    room = _READ_BYTES - len(body)
                    if room:
                        body.extend(event.get("body", b"")[:room])
                    if not event.get("more_body"):
                        path = scope.get("path", "")
                        route = path if path in _ROUTES else "other"
                        _counter().labels(
                            route, str(int(status)), _classify(status, body)
                        ).inc()
                        body = None
                except Exception:
                    # Telemetry must not affect a response or log rejected inputs.
                    body = None
            await send(event)

        return await self.app(scope, receive, counted)
