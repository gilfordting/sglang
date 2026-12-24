"""The HTTP front's 4xx counter: labels stay low-cardinality and reads bounded."""

import asyncio
import json
from unittest.mock import Mock, patch

import pytest

from sglang.srt.observability import client_errors as errors
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    ("message", "label"),
    [
        ('model "m" requires adaptive thinking', "adaptive_thinking"),
        ("thinking.type must be 'adaptive' or 'enabled'.", "reasoning"),
        (
            "An exception occurred while loading IMAGE data at index 0: "
            "HTTPSConnectionPool: Read timed out.",
            "image_timeout",
        ),
        (
            "Error while loading data ImageData(url='private'): Could not decode "
            "image: cannot identify image file",
            "image_decode",
        ),
        (
            "An exception occurred while loading IMAGE data at index 0: "
            "404 Client Error: Not Found",
            "image_fetch",
        ),
        (
            "An exception occurred while loading IMAGE data at index 0: private",
            "image_load",
        ),
        ("Image count 201 exceeds limit 200 per request.", "too_many_media"),
        (
            "Requested token count exceeds the model's maximum context length",
            "context_too_long",
        ),
        ("Tool 0 function has invalid 'parameters' schema: private", "tool_schema"),
        ("Missing tool outputs for parallel tool calls", "tool_history"),
        ("Tool 0 function has invalid 'parameters' schema: image_url", "tool_schema"),
        ("max_completion_tokens is too large: 1048577.", "context_too_long"),
        ("messages: Field required", "validation"),
        ("Messages cannot be empty.", "messages_empty"),
        ("Tool calls ['private'] have no tool message answering them.", "tool_history"),
        ("The model 'private' does not exist", "model_not_found"),
        (
            "1 validation error for Request\ninput_value='requires adaptive thinking'",
            "validation",
        ),
        ("private", "other"),
    ],
)
def test_error_envelopes(message, label):
    error = {"message": message, "type": "private"}
    for body in (error, {"error": error}):
        assert errors._classify(400, json.dumps(body).encode()) == label


def replay(status, chunks, path="/v1/chat/completions", fail=False):
    counter = Mock()
    if fail:
        counter.labels.side_effect = RuntimeError("unavailable")
    events = [{"type": "http.response.start", "status": status, "headers": []}]
    events.extend(
        {"type": "http.response.body", "body": chunk, "more_body": i < len(chunks) - 1}
        for i, chunk in enumerate(chunks)
    )
    sent = []

    async def capture(event):
        sent.append(event)

    async def app(scope, receive, send):
        for i, event in enumerate(events):
            await send(event)
            # Every event is forwarded unchanged, as it arrives.
            assert sent == events[: i + 1]

    scope = {"type": "http", "path": path}
    with patch.object(errors, "_counter", lambda: counter):
        asyncio.run(errors.ClientErrorClassMiddleware(app)(scope, None, capture))
    return counter


def test_split_4xx_body_counted_once():
    counter = replay(400, [b'{"message":"requires adap', b'tive thinking"}', b""])
    counter.labels.assert_called_once_with(
        "/v1/chat/completions", "400", "adaptive_thinking"
    )
    counter.labels.return_value.inc.assert_called_once_with()


def test_labels_and_reads_are_bounded(caplog, capsys):
    body = b'{"message":"secret' + b"x" * errors._READ_BYTES
    with patch.object(errors, "_classify", wraps=errors._classify) as classify:
        counter = replay(400, [body, body], "/secret")
    assert len(classify.call_args.args[1]) == errors._READ_BYTES
    counter.labels.assert_called_once_with("other", "400", "other")
    assert "secret" not in caplog.text + str(capsys.readouterr())


@pytest.mark.parametrize("status", [200, 302, 500])
def test_does_not_inspect_other_responses(status):
    with patch.object(errors, "_classify") as classify:
        counter = replay(status, [b"data: first\n\n", b"data: [DONE]\n\n"])
    classify.assert_not_called()
    counter.labels.assert_not_called()


def test_counter_failure_preserves_response():
    counter = replay(403, [b"forbidden"], fail=True)
    counter.labels.assert_called_once_with("/v1/chat/completions", "403", "auth")


def test_plain_decompression_error():
    counter = replay(400, [b"decompress failed"])
    counter.labels.assert_called_once_with(
        "/v1/chat/completions", "400", "decompression"
    )


def test_http_server_registers_the_middleware_inside_the_api_key_check():
    from sglang.srt.entrypoints import http_server

    classes = [m.cls for m in http_server.app.user_middleware]
    assert classes[0].__name__ == "_ApiKeyASGIMiddleware"
    assert classes[1] is errors.ClientErrorClassMiddleware
