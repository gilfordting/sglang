import itertools
import json
import unittest
from unittest.mock import patch

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.environ import ToolStrictLevel
from sglang.srt.function_call import tool_grammar_check
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.tool_grammar_check import (
    UNCHECKED,
    grammar_key,
    tool_grammar_error,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(1.0, "base-a-test-cpu")

PARSERS = ("qwen", "glm47", "kimi_k3", "deepseekv41")
SCHEMA_TAG_PARSERS = ("qwen", "kimi_k3", "deepseekv41")


def _tool(name, parameters, strict=True):
    return Tool(
        type="function",
        function=Function(name=name, parameters=parameters, strict=strict),
    )


BROKEN = _tool(
    "broken",
    {
        "type": "object",
        "properties": {"a": {"$ref": "#/$defs/missing"}},
        "required": ["a"],
        "additionalProperties": False,
    },
)
COUNT = _tool(
    "count",
    {
        "type": "object",
        "properties": {"n": {"type": "integer", "minimum": 7319}},
        "required": ["n"],
        "additionalProperties": False,
    },
)


def _dump(constraint):
    if constraint is None:
        return None
    kind, value = constraint
    return kind, json.dumps(
        value.model_dump(by_alias=True) if hasattr(value, "model_dump") else value
    )


def _constraint(parser, tools, tool_choice, level=ToolStrictLevel.OFF):
    function_call_parser = FunctionCallParser(tools, parser)
    function_call_parser.tool_strict_level = level
    return function_call_parser.get_structure_constraint(
        tool_choice, parallel_tool_calls=True, thinking_mode=False
    )


class TestToolGrammarFallback(unittest.TestCase):
    def test_compilable_constraint_is_unchanged(self):
        for parser in PARSERS:
            with self.subTest(parser=parser):
                function_call_parser = FunctionCallParser([COUNT], parser)
                self.assertEqual(
                    _dump(function_call_parser.get_structure_constraint("auto")),
                    _dump(function_call_parser._get_structure_constraint("auto")),
                )

    def test_only_the_uncompilable_tool_loses_its_schema(self):
        for parser in PARSERS:
            for tool_choice in ("auto", "required"):
                with self.subTest(parser=parser, tool_choice=tool_choice):
                    raw = FunctionCallParser(
                        [BROKEN, COUNT], parser
                    )._get_structure_constraint(tool_choice)
                    self.assertIsNotNone(tool_grammar_error(raw))

                    constraint = _constraint(parser, [BROKEN, COUNT], tool_choice)

                    self.assertIsNotNone(constraint)
                    self.assertIsNone(tool_grammar_error(constraint))
                    self.assertIn("7319", _dump(constraint)[1])
                    self.assertNotIn("missing", _dump(constraint)[1])

    def test_a_lone_uncompilable_tool_is_served_as_non_strict(self):
        loose = BROKEN.model_copy(
            update={"function": BROKEN.function.model_copy(update={"strict": False})}
        )
        for parser in SCHEMA_TAG_PARSERS:
            for tool_choice in ("auto", "required"):
                with self.subTest(parser=parser, tool_choice=tool_choice):
                    self.assertEqual(
                        _dump(_constraint(parser, [BROKEN], tool_choice)),
                        _dump(_constraint(parser, [loose], tool_choice)),
                    )

    def test_strict_level_parameter_keeps_the_other_schemas(self):
        loose = [
            tool.model_copy(
                update={"function": tool.function.model_copy(update={"strict": False})}
            )
            for tool in (BROKEN, COUNT)
        ]
        for parser in SCHEMA_TAG_PARSERS:
            with self.subTest(parser=parser):
                constraint = _constraint(
                    parser, loose, "auto", ToolStrictLevel.PARAMETER
                )

                self.assertIsNone(tool_grammar_error(constraint))
                self.assertIn("7319", _dump(constraint)[1])

    def test_each_argument_reaches_the_builder(self):
        names = ("parallel_tool_calls", "thinking_mode")
        for parser in ("glm47", "kimi_k3", "deepseekv41"):
            function_call_parser = FunctionCallParser([COUNT], parser)
            for tool_choice in ("auto", "required"):
                built = set()
                for values in itertools.product((True, False), repeat=len(names)):
                    arguments = dict(zip(names, values))
                    with self.subTest(
                        parser=parser, tool_choice=tool_choice, **arguments
                    ):
                        constraint = _dump(
                            function_call_parser.get_structure_constraint(
                                tool_choice, **arguments
                            )
                        )
                        self.assertEqual(
                            constraint,
                            _dump(
                                function_call_parser._get_structure_constraint(
                                    tool_choice, **arguments
                                )
                            ),
                        )
                        built.add(constraint)
                self.assertGreater(len(built), 1)


class TestToolGrammarCheckCost(unittest.TestCase):
    def _tools(self, prefix):
        return [
            _tool(f"{prefix}_broken", BROKEN.function.parameters),
            _tool(f"{prefix}_count", COUNT.function.parameters),
        ]

    def test_a_repeated_tool_set_is_not_converted_again(self):
        for parser in PARSERS:
            with self.subTest(parser=parser):
                tools = self._tools(f"repeat_{parser}")
                first = _constraint(parser, tools, "auto")
                with patch.object(
                    tool_grammar_check, "_convert", side_effect=AssertionError
                ):
                    second = _constraint(parser, tools, "auto")

                self.assertEqual(_dump(first), _dump(second))

    def test_each_schema_is_converted_at_most_once(self):
        convert = tool_grammar_check._convert
        for parser in PARSERS:
            converted = []

            def record(kind, unit):
                converted.append(json.dumps(unit))
                convert(kind, unit)

            with (
                self.subTest(parser=parser),
                patch.object(tool_grammar_check, "_convert", side_effect=record),
            ):
                _constraint(parser, self._tools(f"once_{parser}"), "required")

                self.assertEqual(len(converted), len(set(converted)))

    def test_errors_are_cached_as_text_in_bounded_caches(self):
        cache = tool_grammar_check._BoundedCache(2)
        for index in range(3):
            cache.put(bytes([index]), str(index))

        self.assertIs(cache.get(bytes([0])), UNCHECKED)
        self.assertEqual(cache.get(bytes([2])), "2")
        self.assertIsInstance(
            tool_grammar_error(
                FunctionCallParser([BROKEN], "kimi_k3")._get_structure_constraint(
                    "required"
                )
            ),
            str,
        )

    def test_generated_ebnf_grammars_are_not_reconverted(self):
        for kind in ("ebnf", "full_assistant_ebnf"):
            with self.subTest(kind=kind):
                self.assertIsNone(grammar_key((kind, "root ::= (")))


if __name__ == "__main__":
    unittest.main()
