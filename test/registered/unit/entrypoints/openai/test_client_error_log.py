import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.entrypoints.openai import client_error_log as error_log
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _response(status=400, body=b"x" * 144):
    return SimpleNamespace(status_code=status, body=body)


class ClientErrorLogTestCase(CustomTestCase):
    def test_shape_keeps_the_wording_and_drops_request_content(self):
        shapes = {
            "Invalid json schema: field `type`: unknown variant `object`, expected "
            "one of `string`, `number`": "Invalid json schema: field `type`: unknown "
            "variant `object`, expected one of `string`, `number`",
            "Invalid schema for function 'mcp__acme__lookup': schema must be a JSON "
            "Schema of 'type: \"object\"', got 'type: null'.": "Invalid schema for "
            "function '_': schema must be a JSON Schema of '_', got '_'.",
            "Tool 3 function has invalid 'parameters' schema: [{'k': 'secret'}, "
            "{'a': [1, 2]}] is not of type 'object'\n\nFailed validating 'type' in "
            "{'secret': 1}": "Tool _ function has invalid 'parameters' schema: _ is "
            "not of type 'object'",
            "Unknown tool acme_lookup_v2 for call_9f3a, key sk-abc123": "Unknown tool "
            "_ for _ key _",
            "top_k must be -1 or 0 (disable) or at least 1, got -5.": "top_k must be "
            "_ or _ (disable) or at least _ got _",
            "The input (1200345 tokens) is longer than the model's context length "
            "(1048576 tokens).": "The input _ tokens) is longer than the model's "
            "context length _ tokens).",
        }
        for message, shape in shapes.items():
            with self.subTest(message=message):
                self.assertEqual(error_log.message_shape(message), shape)
        self.assertLessEqual(len(error_log.message_shape("word " * 500)), 200)

    def test_off_by_default(self):
        self.assertFalse(error_log.ENABLED)
        with mock.patch.object(error_log.logger, "info") as info:
            error_log.log_client_error(_response(), "BadRequest", "top_k is bad")
            error_log.log_validation_error(_response(), "/v1/chat/completions", [])
        info.assert_not_called()

    def test_logs_status_size_exception_chain_and_shape(self):
        def handle_request():
            try:
                try:
                    raise KeyError("secret")
                except KeyError as error:
                    raise ValueError("Invalid 'tools[3].function.name'") from error
            except ValueError as error:
                error_log.log_client_error(_response(), "BadRequest", str(error))

        with mock.patch.object(error_log, "ENABLED", True), self.assertLogs(
            error_log.logger, "INFO"
        ) as logs:
            handle_request()
            error_log.log_client_error(_response(status=200), "x", "not an error")
            error_log.log_client_error(_response(status=500), "x", "server error")
        self.assertEqual(len(logs.output), 1)
        line = logs.output[0]
        for part in (
            "client_error status=400 type=BadRequest bytes=144 at=handle_request",
            "exc=ValueError<-KeyError",
            "len=32",
            "shape=\"Invalid '_'\"",
        ):
            self.assertIn(part, line)
        self.assertNotIn("secret", line)
        self.assertNotIn("tools[3]", line)

    def test_validation_errors_log_locations_and_types_only(self):
        errors = [
            {
                "loc": ("body", "messages", 3, "content"),
                "type": "string_type",
                "msg": "Input should be a valid string",
                "input": {"secret": "value"},
            },
            {"loc": ("body", "logit_bias", "customer key 1"), "type": "float_parsing"},
        ]
        with mock.patch.object(error_log, "ENABLED", True), self.assertLogs(
            error_log.logger, "INFO"
        ) as logs:
            error_log.log_validation_error(
                _response(body=b"y" * 371), "/v1/chat/completions", errors
            )
        line = logs.output[0]
        self.assertIn("type=RequestValidationError bytes=371", line)
        self.assertIn("errors=2 body.messages.3.content:string_type", line)
        self.assertIn("body.logit_bias._:float_parsing", line)
        self.assertNotIn("secret", line)
        self.assertNotIn("customer", line)

    def test_a_logging_failure_never_fails_the_response(self):
        with mock.patch.object(error_log, "ENABLED", True), mock.patch.object(
            error_log, "message_shape", side_effect=RuntimeError
        ):
            error_log.log_client_error(_response(), "BadRequest", "x")
            error_log.log_validation_error(_response(), "/v1/x", [{"loc": ("a",)}])


class ClientErrorLogSitesTestCase(CustomTestCase):
    """The places that build 4xx responses log them, without their content."""

    @staticmethod
    def _request(path="/v1/responses"):
        from starlette.requests import Request

        return Request(
            {
                "type": "http",
                "method": "POST",
                "path": path,
                "root_path": "",
                "headers": [],
                "query_string": b"",
            }
        )

    def test_http_exception_and_validation_handlers(self):
        import asyncio

        from fastapi import HTTPException
        from fastapi.exceptions import RequestValidationError

        from sglang.srt.entrypoints import http_server

        validation = RequestValidationError(
            errors=[
                {
                    "loc": ("body", "input", 0, "secret key"),
                    "msg": "Input should be a valid string",
                    "type": "string_type",
                    "input": "secret prompt",
                }
            ]
        )
        with mock.patch.object(error_log, "ENABLED", True), self.assertLogs(
            error_log.logger, "INFO"
        ) as logs, self.assertNoLogs(http_server.logger, "INFO"):
            not_found = asyncio.run(
                http_server.http_exception_handler(
                    self._request(),
                    HTTPException(404, detail="Unknown model 'secret-model'"),
                )
            )
            asyncio.run(
                http_server.http_exception_handler(
                    self._request(), HTTPException(503, detail="busy")
                )
            )
            rejected = asyncio.run(
                http_server.logged_validation_exception_handler(
                    self._request(), validation
                )
            )
        self.assertEqual((not_found.status_code, rejected.status_code), (404, 400))
        self.assertEqual(len(logs.output), 2)
        self.assertIn("status=404 type=HTTPException", logs.output[0])
        self.assertIn("at=http_exception_handler", logs.output[0])
        self.assertIn("shape=\"Unknown model '_'\"", logs.output[0])
        self.assertIn("route=/v1/responses errors=1", logs.output[1])
        self.assertIn("body.input.0._:string_type", logs.output[1])
        self.assertNotIn("secret", "".join(logs.output))

    def test_handler_error_responses(self):
        from sglang.srt.entrypoints.openai import serving_base
        from sglang.srt.entrypoints.openai.serving_responses import (
            OpenAIServingResponses,
        )

        def reject(cls):
            return cls.create_error_response(None, "Unknown tool secret_tool_v2")

        with mock.patch.object(error_log, "ENABLED", True), self.assertLogs(
            error_log.logger, "INFO"
        ) as logs, self.assertNoLogs(serving_base.logger, "INFO"):
            reject(serving_base.OpenAIServingBase)
            reject(OpenAIServingResponses)
        self.assertEqual(len(logs.output), 2)
        self.assertIn("status=400 type=BadRequestError", logs.output[0])
        self.assertIn("status=400 type=invalid_request_error", logs.output[1])
        for line in logs.output:
            self.assertIn('at=reject exc=None len=27 shape="Unknown tool _"', line)
            self.assertNotIn("secret", line)


if __name__ == "__main__":
    unittest.main()
