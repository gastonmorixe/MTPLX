"""The Qwen3-Coder XML strict tool-call grammar, without a model tokenizer.

These tests build the grammar text with ``_tool_call_xml_lark_grammar`` and
run it in llguidance with a byte-level stand-in tokenizer (one token per
byte, plus the special tokens the grammar names). They need only
llguidance, so they also run where the Qwen4 pack is not installed (see
``test_constrained_qwen_xml.py`` for the real-tokenizer checks).
"""

from __future__ import annotations

import json

import pytest

from mtplx import constrained
from mtplx.constrained import ResponseFormatError, _tool_call_xml_lark_grammar

if not constrained.LLGUIDANCE_AVAILABLE:
    pytest.skip("llguidance is not installed", allow_module_level=True)

import llguidance as llg  # noqa: E402

_SPECIAL = ("<tool_call>", "</tool_call>", "<think>", "</think>", "<eos>")


class _ByteTokenizer:
    """One token per byte, then the special tokens (0xFF + name)."""

    eos_token_id = 256 + _SPECIAL.index("<eos>")
    bos_token_id = None
    tokens = [bytes([i]) for i in range(256)] + [b"\xff" + s.encode() for s in _SPECIAL]
    special_token_ids = list(range(256, 256 + len(_SPECIAL)))

    def __call__(self, text):
        return list(text) if isinstance(text, bytes) else list(text.encode())


_LLTOK = llg.LLTokenizer(llg.TokenizerWrapper(_ByteTokenizer()))


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("MTPLX_THINK_PRELUDE_MAX_CHARS", raising=False)


def _ids(text):
    out = []
    i = 0
    while i < len(text):
        for k, special in enumerate(_SPECIAL):
            if text.startswith(special, i):
                out.append(256 + k)
                i += len(special)
                break
        else:
            out.extend(text[i].encode())
            i += 1
    return out


def _grammar(params, name="f"):
    grammar = _tool_call_xml_lark_grammar([(name, params)], include_think=True)
    assert llg.LLMatcher.validate_grammar(grammar) == "", grammar
    return grammar


def _legal(grammar, text):
    """(legal prefix length in tokens, total tokens)."""
    ids = _ids(text)
    matcher = llg.LLMatcher(_LLTOK, grammar)
    assert not matcher.is_error(), matcher.get_error()
    return matcher.validate_tokens(ids), len(ids)


def _value(value):
    """The template's text for one value: raw string, else tojson."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _call(args, name="f"):
    body = "".join(f"<parameter={k}>\n{_value(v)}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


def _accepts(params, args, name="f"):
    legal, total = _legal(_grammar(params, name), _call(args, name))
    return legal == total


def _rejects(params, good, bad, name="f"):
    """``good`` is a legal prefix and ``good + bad`` dies inside ``bad``."""
    grammar = _grammar(params, name)
    legal, total = _legal(grammar, good)
    assert legal == total, good
    legal, total = _legal(grammar, good + bad)
    return total > legal >= len(_ids(good))


def test_byte_tokenizer_sanity():
    grammar = _grammar({"type": "object", "properties": {"s": {"type": "string"}}})
    legal, total = _legal(grammar, "plan</think>\n\nok" + _call({"s": "x"}) + "\nDone.")
    assert legal == total
    assert _rejects({"type": "object"}, "<tool_call>\n<function=", "g>\n")


# --- B1: open objects take any parameters ------------------------------------


@pytest.mark.parametrize(
    "params",
    [
        pytest.param({"type": "object"}, id="type-object"),
        pytest.param({}, id="empty"),
        pytest.param({"type": "object", "properties": {}}, id="empty-properties"),
        pytest.param(
            {"type": "object", "additionalProperties": {"type": "string"}},
            id="additional-schema",
        ),
        pytest.param({"type": "object", "additionalProperties": True}, id="additional-true"),
    ],
)
def test_open_schema_takes_generic_parameters(params):
    assert _accepts(params, {})
    assert _accepts(params, {"k": "v", "n": 3, "mcp.tool-arg_1": {"a": [1, "z"]}})
    assert _accepts(params, {"multi": "line 1\nline 2 </parameter> x\n"})


def test_extra_parameters_follow_declared_ones():
    params = {
        "type": "object",
        "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}},
        "required": ["command"],
    }
    assert _accepts(params, {"command": "ls", "extra": "x"})
    assert _accepts(params, {"command": "ls", "timeout": 3, "extra": "x", "more": "y"})
    # A key that is a prefix of a declared key is an extra, not a typo trap.
    assert _accepts(params, {"command": "ls", "time": "soon"})
    # Required keys still come first.
    head = "<tool_call>\n<function=f>\n"
    assert _rejects(params, head, "</function>\n</tool_call>")
    assert _rejects(params, head + "<parameter=", "extra>\nx\n</parameter>\n")
    # A declared key keeps its type.
    good = head + "<parameter=command>\nls\n</parameter>\n<parameter=timeout>\n"
    assert _rejects(params, good, "thirty\n</parameter>\n")


def test_additional_properties_false_stays_strict():
    params = {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "additionalProperties": False,
    }
    assert _accepts(params, {"command": "ls"})
    head = "<tool_call>\n<function=f>\n<parameter=command>\nls\n</parameter>\n"
    assert _rejects(params, head, "<parameter=extra>\nx\n</parameter>\n")
    closed = {"type": "object", "additionalProperties": False}
    assert _accepts(closed, {})
    assert _rejects(closed, "<tool_call>\n<function=f>\n", "<parameter=k>\nv\n")


def test_generic_key_matches_parser_key_class():
    # The server parser reads "<parameter=([^>\s]+)>", so the generic key
    # has no '>' or whitespace and cannot be empty.
    head = "<tool_call>\n<function=f>\n<parameter="
    assert _rejects({"type": "object"}, head, "a b>\nv\n")
    assert _rejects({"type": "object"}, head, ">\nv\n")


# --- S1: raw string when the type could be a string --------------------------

_DEFS = {"M": {"type": "string", "enum": ["a", "b"]}}


@pytest.mark.parametrize(
    "sub",
    [
        pytest.param({"description": "anything"}, id="description-only"),
        pytest.param({}, id="empty"),
        pytest.param(True, id="bool-true"),
        pytest.param({"enum": ["a", None]}, id="enum-with-null"),
        pytest.param({"enum": ["a", 3]}, id="enum-with-int"),
        pytest.param({"anyOf": [{"$ref": "#/$defs/S"}, {"type": "integer"}]}, id="ref-string"),
        pytest.param({"$ref": "#/$defs/Missing"}, id="ref-missing"),
        pytest.param({"$ref": "#/$defs/Loop"}, id="ref-cycle"),
        pytest.param({"allOf": [{"description": "x"}]}, id="allof-untyped"),
    ],
)
def test_untyped_or_string_capable_value_is_raw(sub):
    params = {
        "type": "object",
        "properties": {"u": sub},
        "$defs": {"S": {"type": "string"}, "Loop": {"$ref": "#/$defs/Loop"}},
        "additionalProperties": False,
    }
    grammar = _grammar(params)
    assert '"u>\\n" XML_STRVAL' in grammar
    assert _accepts(params, {"u": "hello world"})
    assert _accepts(params, {"u": 3})


def test_required_key_without_properties_entry_is_raw():
    params = {"type": "object", "required": ["a"], "additionalProperties": False}
    assert _accepts(params, {"a": "text"})
    assert _accepts(params, {"a": 3})


def test_ref_to_string_enum_is_the_literal_set():
    params = {
        "type": "object",
        "properties": {"m": {"$ref": "#/$defs/M"}},
        "$defs": _DEFS,
        "additionalProperties": False,
    }
    assert _accepts(params, {"m": "a"})
    head = "<tool_call>\n<function=f>\n<parameter=m>\n"
    assert _rejects(params, head, "c\n</parameter>\n")


def test_pydantic_optional_enum_is_raw():
    # Optional[Enum] in pydantic v2: anyOf[{$ref}, {type: null}].
    params = {
        "type": "object",
        "properties": {"m": {"anyOf": [{"$ref": "#/$defs/M"}, {"type": "null"}], "default": None}},
        "$defs": _DEFS,
        "additionalProperties": False,
    }
    assert '"m>\\n" XML_STRVAL' in _grammar(params)
    assert _accepts(params, {"m": "a"})
    assert _accepts(params, {"m": None})


def test_non_string_types_stay_json():
    params = {
        "type": "object",
        "properties": {"n": {"type": ["integer", "null"]}, "o": {"$ref": "#/$defs/P"}},
        "$defs": {"P": {"type": "object", "properties": {"x": {"type": "integer"}}}},
        "additionalProperties": False,
    }
    assert _accepts(params, {"n": None, "o": {"x": 1}})
    head = "<tool_call>\n<function=f>\n<parameter=n>\n"
    assert _rejects(params, head, "many\n</parameter>\n")


# --- S2: a malformed schema is a clean 400 ------------------------------------


@pytest.mark.parametrize(
    "sub",
    [
        pytest.param({"anyOf": 5}, id="anyOf-int"),
        pytest.param({"oneOf": {"type": "string"}}, id="oneOf-dict"),
        pytest.param({"allOf": "x"}, id="allOf-str"),
        pytest.param({"type": ["integer", 5]}, id="type-list-non-str"),
        pytest.param({"type": 5}, id="type-int"),
        pytest.param({"enum": "a"}, id="enum-str"),
        pytest.param({"$ref": 5}, id="ref-int"),
    ],
)
def test_malformed_keyword_raises_response_format_error(sub):
    functions = [("f", {"type": "object", "properties": {"v": sub}})]
    with pytest.raises(ResponseFormatError):
        _tool_call_xml_lark_grammar(functions, include_think=True)
    # The JSON path refuses the same schema (it compiles to an error).
    json_grammar = constrained._tool_call_lark_grammar(functions, include_think=True)
    assert llg.LLMatcher.validate_grammar(json_grammar) != ""


def test_root_x_guidance_must_be_an_object():
    functions = [("f", {"type": "object", "properties": {"a": {"type": "integer"}}, "x-guidance": 5})]
    with pytest.raises(ResponseFormatError):
        _tool_call_xml_lark_grammar(functions, include_think=True)
    with pytest.raises(ResponseFormatError):
        constrained._tool_call_lark_grammar(functions, include_think=True)


# --- S3: %json subschemas keep the root context -------------------------------


def test_ref_into_root_properties_resolves():
    params = {
        "type": "object",
        "properties": {
            "a": {"type": "object", "properties": {"x": {"type": "integer"}}},
            "b": {"$ref": "#/properties/a"},
        },
        "additionalProperties": False,
    }
    assert _accepts(params, {"b": {"x": 1}})
    head = "<tool_call>\n<function=f>\n<parameter=b>\n"
    assert _rejects(params, head, '{"x": "s"}\n</parameter>\n')


def test_recursive_root_ref_compiles():
    params = {
        "type": "object",
        "properties": {
            "node": {
                "type": "object",
                "properties": {"v": {"type": "integer"}, "child": {"$ref": "#/properties/node"}},
            }
        },
    }
    assert _accepts(params, {"node": {"v": 1, "child": {"v": 2}}})


def test_root_x_guidance_reaches_subschema():
    params = {
        "type": "object",
        "properties": {"o": {"type": "object", "properties": {"a": {"type": "integer"}}}},
        "x-guidance": {"whitespace_flexible": False, "item_separator": ", ", "key_separator": ": "},
        "additionalProperties": False,
    }
    grammar = _grammar(params)
    assert '"whitespace_flexible":false' in grammar
    assert _accepts(params, {"o": {"a": 1}})
    head = "<tool_call>\n<function=f>\n<parameter=o>\n"
    assert _rejects(params, head, '{\n  "a": 1\n}\n</parameter>\n')


def test_ref_to_root_defs_in_subschema():
    params = {
        "type": "object",
        "properties": {"p": {"type": "array", "items": {"$ref": "#/definitions/P"}}},
        "definitions": {"P": {"type": "object", "properties": {"x": {"type": "integer"}}}},
    }
    assert _accepts(params, {"p": [{"x": 1}, {"x": 2}]})


# --- N1: names the parser cannot split are refused ----------------------------


@pytest.mark.parametrize("key", ["a>b", "a b", "a\nb", "a\tb", ""])
def test_unsplittable_parameter_key_is_refused(key):
    params = {"type": "object", "properties": {key: {"type": "string"}}}
    with pytest.raises(ResponseFormatError):
        _tool_call_xml_lark_grammar([("f", params)], include_think=True)


@pytest.mark.parametrize("name", ["a>b", "my tool", 'x" | /.*/ "', "a\nb"])
def test_unsplittable_tool_name_is_refused(name):
    with pytest.raises(ResponseFormatError):
        _tool_call_xml_lark_grammar([(name, {"type": "object"})], include_think=True)


@pytest.mark.parametrize("key", ['a"b\\c', "名字", "k😀", "mcp.server-tool_1"])
def test_unusual_but_splittable_keys_work(key):
    params = {"type": "object", "properties": {key: {"type": "string"}}}
    assert _accepts(params, {key: "v"})
