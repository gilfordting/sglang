import hashlib
import json
import threading
from collections import OrderedDict
from typing import Any, Iterator, List, NamedTuple, Optional, Tuple

from xgrammar import Grammar

from sglang.srt.constrained.json_schema_validation import validate_xgrammar_json_schema
from sglang.srt.constrained.utils import is_legacy_structural_tag
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
from sglang.srt.entrypoints.openai.protocol import convert_json_schema_to_str

UNCHECKED = object()
_SCHEMA_FORMATS = ("json_schema", "qwen_xml_parameter")
_MAX_ERROR_CHARS = 1000


class GrammarKey(NamedTuple):
    digest: bytes
    kind: str
    text: str


class _BoundedCache:
    def __init__(self, max_entries: int):
        self._max_entries = max_entries
        self._entries: OrderedDict[bytes, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: bytes) -> Any:
        with self._lock:
            value = self._entries.get(key, UNCHECKED)
            if value is not UNCHECKED:
                self._entries.move_to_end(key)
            return value

    def put(self, key: bytes, value: Any) -> None:
        with self._lock:
            self._entries[key] = value
            self._entries.move_to_end(key)
            if len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)


_schema_errors = _BoundedCache(32768)
_decisions = _BoundedCache(4096)


def _digest(*parts: str) -> bytes:
    hasher = hashlib.blake2b(digest_size=16)
    for part in parts:
        hasher.update(part.encode("utf-8", "surrogatepass"))
        hasher.update(b"\0")
    return hasher.digest()


def grammar_key(constraint: Any) -> Optional[GrammarKey]:
    if constraint is None:
        return None
    kind, value = constraint
    if kind == "structural_tag":
        if hasattr(value, "model_dump"):
            value = value.model_dump(by_alias=True)
    elif kind != "json_schema":
        return None
    text = convert_json_schema_to_str(value)
    return GrammarKey(_digest(kind, text), kind, text)


def cached_decision(key: GrammarKey) -> Any:
    return _decisions.get(key.digest)


def store_decision(key: GrammarKey, decision: Optional[Tuple[str, ...]]) -> None:
    _decisions.put(key.digest, decision)


def _schema_formats(node: Any) -> Iterator[dict]:
    if isinstance(node, list):
        for item in node:
            yield from _schema_formats(item)
    elif isinstance(node, dict):
        if node.get("type") in _SCHEMA_FORMATS:
            yield node
            return
        for value in node.values():
            yield from _schema_formats(value)


def _units(key: GrammarKey) -> List[Tuple[str, Any]]:
    parsed = json.loads(key.text)
    if key.kind == "json_schema":
        return [("json_schema", parsed)]
    if is_legacy_structural_tag(parsed):
        XGrammarGrammarBackend._sanitize_structural_tag_structures(parsed)
        return [("schema", structure["schema"]) for structure in parsed["structures"]]
    return [("format", node) for node in _schema_formats(parsed.get("format"))]


def _convert(kind: str, unit: Any) -> None:
    if kind == "format":
        XGrammarGrammarBackend._sanitize_structural_format(unit)
        Grammar.from_structural_tag(
            json.dumps({"type": "structural_tag", "format": unit})
        )
        return
    if kind == "json_schema":
        validate_xgrammar_json_schema(unit)
    Grammar.from_json_schema(json.dumps(unit))


def _unit_error(kind: str, unit: Any) -> Optional[str]:
    digest = _digest(kind, json.dumps(unit))
    error = _schema_errors.get(digest)
    if error is UNCHECKED:
        try:
            _convert(kind, unit)
            error = None
        except Exception as e:
            error = str(e)[:_MAX_ERROR_CHARS]
        _schema_errors.put(digest, error)
    return error


def key_error(key: Optional[GrammarKey]) -> Optional[str]:
    if key is None:
        return None
    for kind, unit in _units(key):
        error = _unit_error(kind, unit)
        if error is not None:
            return error
    return None


def tool_grammar_error(constraint: Any) -> Optional[str]:
    return key_error(grammar_key(constraint))
