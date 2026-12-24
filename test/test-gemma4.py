"""Gemma 4 checkpoint identity, native chat boundaries and strict rollout replay."""

import asyncio
import httpx
import json
import sys
from copy import deepcopy
from pathlib import Path
from pydantic import BaseModel
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offline_common import RecordingProvider, check
from proxyserver.model_registry import ModelRegistry
from proxyserver.service import LLMProxyServer, make_completion_handler
from proxyserver.token_stream import TokenStreamError, as_token_ids
from proxyserver.training import record_to_streams

# Measured with AutoTokenizer on the public base and instruction-tuned checkpoints.
FINGERPRINTS = {
    "Gemma-4-12B": "a6aad7e26d7412f94885cb3c66fa481d23371d343a59996bd50151780081e750",
    "Gemma-4-12B-it": "7e0b9820a32edb09f93e77bcd2c122c452d702c76dad4471c79b60c3f237a99f",
    "Gemma-4-31B": "0e9bcac202fb72c8132fae709a944a8e2e3eb2ad82bcc8695273463c2a4714d0",
    "Gemma-4-31B-it": "4fd758886db9e85c9ca2a8b1630ebe86868f8306bce94037721a8b67a149a2c0",
}
TOOLS = [{
    "type": "function",
    "function": {
        "name": name,
        "description": name,
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string"}, "postal code": {"type": "string"}},
        },
    },
} for name in ("lookup", "verify")]
CALL = '<|tool_call>call:lookup{code:<|"|>0123<|"|>}<tool_call|>'
SECOND = "<|tool_call>call:verify{}<tool_call|>"


def render_declaration(bundle, parameters, effort):
    function = {"name": "lookup", "description": "Lookup", "parameters": parameters}
    tools = [{"type": "function", "function": deepcopy(function)}]
    prompt = bundle.token_streams.build_prompt("schema", [{"role": "user", "content": "Lookup"}], tools, effort)
    assert tools[0]["function"] == function
    return bundle.tokenizer.decode(prompt).split("<|tool>")[1].split("<tool|>")[0]


def check_nullable_constraints(bundle):
    for constraints in (
        {"minimum": 1, "enum": [None, 5, 8], "anyOf": [{"type": "integer", "minimum": 5}, {"type": "null"}]},
        {"minimum": 1, "anyOf": [{"type": "integer", "minimum": 5}, {"type": "null"}]},
        {"enum": ["A", "B", None], "anyOf": [{"type": "null"}, {"type": "string", "enum": ["A"]}]},
        {"properties": {"a": {"type": "integer"}}, "anyOf": [
            {"type": "object", "properties": {"b": {"type": "string"}}}, {"type": "null"},
        ]},
    ):
        kind = next(b["type"] for b in constraints["anyOf"] if b["type"] != "null")
        params = {"type": "object", "properties": {"code": {"description": "Code.", **constraints}}}
        for effort in ("off", "high"):
            declaration = render_declaration(bundle, params, effort)
            assert "Code." in declaration and "nullable:true" in declaration
            assert f'type:<|"|>{kind.upper()}<|"|>' in declaration
            assert json.dumps(constraints, sort_keys=True, separators=(",", ":")) in declaration, declaration
            referenced = {"type": "object", "$defs": {"Code": constraints},
                          "properties": {"code": {"$ref": "#/$defs/Code", "description": "Code."}}}
            assert render_declaration(bundle, referenced, effort) == declaration
    check("Gemma keeps nullable alternatives and their sibling constraints together", True)


def check_pattern_properties(bundle):
    patterns = {"^tag_": {"type": "integer"}}
    for rules in (
        {"patternProperties": patterns, "additionalProperties": False, "required": ["tag_id"]},
        {"patternProperties": patterns, "additionalProperties": False},
        {"patternProperties": patterns, "additionalProperties": {"type": "string"}},
        {"patternProperties": patterns, "additionalProperties": True},
        {"patternProperties": patterns},
        {"patternProperties": patterns, "additionalProperties": False, "properties": {"name": {"type": "string"}}},
    ):
        obj = {"type": "object", **rules}
        ref = {"$ref": "#/$defs/Labels"}
        for params, use in ((obj, ref), ({"properties": {"labels": obj}}, {"properties": {"labels": ref}})):
            referenced = {"$defs": {"Labels": obj}, **use}
            for effort in ("off", "high"):
                declaration = render_declaration(bundle, params, effort)
                assert "No additional keys are allowed" not in declaration, declaration
                assert "Arbitrary string keys" not in declaration
                assert '"patternProperties":{"^tag_":{"type":"integer"}}' in declaration, declaration
                if "additionalProperties" in rules:
                    extra = json.dumps(rules["additionalProperties"], separators=(",", ":"))
                    assert '"additionalProperties":' + extra in declaration
                if "properties" in rules:
                    assert '"properties":{"name":' in declaration
                    assert 'name:{type:<|"|>STRING<|"|>}' in declaration
                assert render_declaration(bundle, referenced, effort) == declaration
    check("Gemma describes patterned, named and additional keys together at both levels", True)


def check_tool_schemas(bundle):
    class Lookup(BaseModel):
        loc: str | None = None

    class Maps(BaseModel):
        counts: dict[str, int] | None = None
        labels: dict[str, str]

    class Item(BaseModel):
        quantity: int

    class Inventory(BaseModel):
        item: Item
        maybe: Item | None = None
        items: list[Item]
        lookup: dict[str, Item]

    def tools(params, description="Lookup"):
        return [{"type": "function", "function": {"name": "lookup", "description": description, "parameters": params}}]

    def field(schema):
        return {"type": "object", "properties": {"tags": schema}}

    def array(schema):
        return field({"type": "array", "items": schema})

    def matrix(schema):
        return array({"type": "array", "items": schema})

    def with_ref(inherited, local, wrap=None):
        ref = {"$ref": "#/$defs/Base", **local}
        return {"$defs": {"Base": inherited}, **(wrap(ref) if wrap else ref)}

    def mapping(values):
        return {"type": "object", "additionalProperties": values}

    messages = [{"role": "user", "content": "Look up a place."}]
    native = {"type": "string", "nullable": True}
    props = {"loc": {"type": "string"}}
    nullable = {"type": "object", "properties": {"loc": native}}
    nested = {"type": "array", "items": {"type": "object", "properties": {
        "code": {"anyOf": [{"type": "null"}, {"type": "string", "enum": ["A", "B"]}], "description": "Code"},
        "scores": {"type": "object", "additionalProperties": {"type": "integer", "minimum": 0}},
    }}}
    expected = {"type": "array", "items": {"type": "object", "properties": {
        "code": {**native, "enum": ["A", "B"], "description": "Code"},
        "scores": {"type": "object", "properties": {},
                   "description": 'Values for additional keys must match the JSON schema {"minimum":0,"type":"integer"}.'},
    }}}
    complex_union = {"type": "object", "properties": {
        "loc": {"anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "null"}]},
    }}
    union = complex_union["properties"]["loc"]
    for supplied, expected_hint in (
        (complex_union, ('loc:{description:<|"|>Must match the JSON schema '
                         '{"anyOf":[{"type":"string"},{"type":"integer"},{"type":"null"}]}.')),
        (field({"description": "Count.", "type": "integer", "enum": [1, 2]}),
         'Count. Must match the JSON schema {"enum":[1,2]}.'),
        (field({"type": "string", "const": "abc"}), 'Must match the JSON schema {"const":"abc"}.'),
        ({"oneOf": [{"required": ["a"]}, {"required": ["b"]}]},
         'Lookup Must match the JSON schema {"oneOf":[{"required":["a"]},{"required":["b"]}]}.'),
        (with_ref(union, {"description": "Code."}, field), 'Code. Must match the JSON schema {"anyOf":'),
    ):
        request = tools(deepcopy(supplied))
        for effort in ("off", "high"):
            prompt = bundle.token_streams.build_prompt("schema", messages, request, effort)
            assert expected_hint in bundle.tokenizer.decode(prompt)
            assert request == tools(supplied)
    check("Gemma preserves constraints missing from native declarations", True)

    maps = {"type": "object", "required": ["labels"], "properties": {
        "counts": {"type": "object", "nullable": True, "properties": {},
                   "description": "Arbitrary string keys with integer values."},
        "labels": {"type": "object", "properties": {}, "description": "Arbitrary string keys with string values."},
    }}
    named = field({"type": "object", "properties": {
        "title": {"type": "string"}, "default": {"type": "boolean"}, "additionalProperties": {"type": "integer"},
    }})
    shorthand = field({"type": "object", "code": {"type": "integer"}})
    mixed = {"type": "object", "properties": {"name": {"type": "string"}}}
    for base, extra, hint in (
        (mixed, False, "No additional keys are allowed."),
        (mixed, True, "Additional keys may have any value."),
        (mixed, {"type": "integer"}, "Additional keys with integer values."),
        ({"type": "object"}, {"type": "integer"}, "Arbitrary string keys with integer values."),
        ({"type": "object"}, {"type": "string"}, "Arbitrary string keys with string values."),
    ):
        request = tools({**base, "additionalProperties": extra})
        prompt = bundle.token_streams.build_prompt("schema", messages, request)
        assert prompt == as_token_ids(bundle.tokenizer.apply_chat_template(
            messages, tools=tools(base, "Lookup " + hint), tokenize=True, add_generation_prompt=True,
        ), what="Gemma root key constraints")
        assert request == tools({**base, "additionalProperties": extra})

    referenced = Inventory.model_json_schema()
    inline = deepcopy(referenced)
    item = inline.pop("$defs")["Item"]
    fields = inline["properties"]
    fields["item"] = item
    fields["maybe"]["anyOf"][0] = item
    fields["items"]["items"] = item
    fields["lookup"]["additionalProperties"] = item
    escaped = {**field({"$ref": "#/definitions/a~1b~0c", "description": "Override"}),
               "definitions": {"a/b~c": {"type": "string", "description": "Original"}}}
    base = {"type": "object", "properties": {"amount": {"type": "integer"}}, "required": ["amount"]}
    extension = {"$ref": "#/$defs/Base", "properties": {"currency": {"type": "string"}},
                 "required": ["currency"], "description": "Price"}
    price = {"type": "object", "properties": {**base["properties"], **extension["properties"]},
             "required": ["amount", "currency"], "description": "Price"}
    combined = {**field(extension), "$defs": {"Base": base}}
    overlap = deepcopy(combined)
    overlap["properties"]["tags"]["properties"]["amount"] = {"description": "Total"}
    overlap["properties"]["tags"]["required"].append("amount")
    annotated = deepcopy(price)
    annotated["properties"]["amount"]["description"] = "Total"
    repeated = {"$defs": {"Base": base}, "$ref": "#/$defs/Base", "properties": {"other": {"$ref": "#/$defs/Base"}}}
    closed = {**base, "additionalProperties": False}
    optional = {"properties": {"currency": {"type": "string"}}}
    kinds = {"type": "string", "enum": ["A", "B"]}
    counts = mapping({"type": "integer"})
    total = {"properties": {"total": {"description": "Total"}}}
    typed_total = {**counts, "properties": {"total": {"type": "integer", "description": "Total"}}}
    labels = mapping(kinds)
    codes = {"properties": {"first": {"enum": ["A", "C"]}, "second": {}}}
    typed_codes = {**labels, "properties": {"first": {"type": "string", "enum": ["A"]}, "second": kinds}}
    maybe_total = {"properties": {"total": {"type": ["integer", "null"], "description": "Total"}}}
    nullable_code = {"anyOf": [{"type": "null"}, {"type": "string", "enum": ["B", "C"]}]}
    maybe_code = field(nullable_code)
    only_b = {**labels, **field({"type": "string", "enum": ["B"]})}
    untyped = {"anyOf": [{"enum": ["B", "C"]}, {"type": "null"}]}
    annotated_null = {"type": "null", "title": "Unset", "description": "No code", "default": None}
    annotated_code = {"anyOf": [annotated_null, {"type": "string", "enum": ["B", "C"]}]}
    mixed_code = {"anyOf": [{"enum": [1, True, "B", None]}, annotated_null]}
    multi = {"type": ["string", "integer", "null"]}
    concrete = {"type": ["integer", "string"]}
    conditional = {"anyOf": [{"type": "string", "if": {"type": "string"}, "else": False}, {"type": "null"}]}
    nullable_string = {"type": ["string", "null"]}
    restricted = {**nullable_string, "enum": ["A", "B"]}

    patterns = {"patternProperties": {"^tag_": {"type": "integer"}}}
    patterned = {**patterns, "additionalProperties": False}
    tag = {"properties": {"tag_id": {"minimum": 1}}, "required": ["tag_id"]}
    for left, right in ((closed, patterns), (mapping({"type": "string"}), patterns), (patterned, tag)):
        for inherited, local in ((left, right), (right, left)):
            for wrap in (None, field):
                declaration = render_declaration(bundle, with_ref(inherited, local, wrap), "high")
                scopes = [{k: v for k, v in side.items() if k != "type"} for side in (inherited, local)]
                assert json.dumps({"allOf": scopes}, sort_keys=True, separators=(",", ":")) in declaration, declaration
                assert "$ref" not in declaration
    nullable_closed = {**closed, "type": ["object", "null"]}
    declaration = render_declaration(bundle, with_ref(nullable_closed, patterns, field), "high")
    assert "nullable:true" in declaration and '"allOf"' in declaration and '"additionalProperties":false' in declaration
    check("Gemma keeps additional-key rules scoped to their own fields and patterns across references", True)

    bounded = {"minimum": 1, "anyOf": [{"type": "integer", "minimum": 5}, {"type": "null"}]}
    for kind in ("integer", ["integer", "null"]):
        for inherited, local in ((bounded, {"type": kind}), ({"type": kind}, bounded)):
            declaration = render_declaration(bundle, with_ref(inherited, local, field), "high")
            assert '"minimum":1' in declaration and '"minimum":5' in declaration
            assert 'type:<|"|>INTEGER<|"|>' in declaration
            assert ("nullable:true" in declaration) == isinstance(kind, list)
    lower = {"anyOf": [{"type": "integer", "minimum": 2}, {"type": "null"}]}
    upper = {"anyOf": [{"type": "integer", "maximum": 5}, {"type": "null"}]}
    for inherited, local in ((lower, upper), (upper, lower)):
        declaration = render_declaration(bundle, with_ref(inherited, local, field), "high")
        assert '"minimum":2' in declaration and '"maximum":5' in declaration
        assert 'type:<|"|>INTEGER<|"|>' in declaration and "nullable:true" in declaration
    check("Gemma preserves sibling bounds when a reference narrows a nullable union", True)

    mixed_enum = with_ref({"enum": [True, "A", {"key": [False]}, 2]}, {"enum": [1, "A", {"key": [0]}, 2.0]}, mapping)
    for params, expanded in (
        (referenced, inline),
        (escaped, field({"type": "string", "description": "Override"})),
        (combined, field(price)),
        (overlap, field(annotated)),
        ({**extension, "$defs": {"Base": base}}, price),
        (repeated, {**base, "properties": {**base["properties"], "other": base}}),
        (with_ref(closed, optional), closed),
        (with_ref(optional, closed), closed),
        (with_ref(closed, {"additionalProperties": True}), closed),
        (with_ref({"additionalProperties": {}}, closed), closed),
        (with_ref(closed, {**price, "required": ["amount"], "additionalProperties": False}),
         {**closed, "description": "Price"}),
        (with_ref(closed, {"properties": {"amount": {"description": "Total"}, **optional["properties"]}}, field),
         field({**closed, "properties": {"amount": {"type": "integer", "description": "Total"}}})),
        (with_ref(counts, total), typed_total),
        (with_ref(total, counts, field), field(typed_total)),
        (with_ref(counts, maybe_total), typed_total),
        (with_ref(maybe_total, counts), typed_total),
        (with_ref({"type": ["null", "number"]}, {"type": "integer"}, field), field({"type": "integer"})),
        (with_ref({"type": ["null", "number"]}, {"type": ["integer", "null"]}, field),
         field({"type": "integer", "nullable": True})),
        (with_ref(labels, maybe_code), only_b),
        (with_ref(maybe_code, labels), only_b),
        (with_ref(labels, field(untyped)), only_b),
        (with_ref(field(annotated_code), labels), only_b),
        (with_ref(untyped, kinds, field), field({"type": "string", "enum": ["B"]})),
        (with_ref(kinds, annotated_code, field), field({"type": "string", "enum": ["B"]})),
        (with_ref(mixed_code, kinds, field), field({"type": "string", "enum": ["B"]})),
        (with_ref(multi, concrete, array), array(concrete)),
        (with_ref(concrete, multi, mapping), mapping(concrete)),
        (with_ref(multi, {**concrete, "enum": ["B"]}, field), field({"type": "string", "enum": ["B"]})),
        (with_ref(conditional, nullable_string, mapping), mapping({**conditional, **nullable_string})),
        (with_ref(nullable_string, conditional, mapping), mapping({**conditional, **nullable_string})),
        (with_ref(conditional, nullable_string, array), array({**conditional, **nullable_string})),
        (with_ref(nullable_code, kinds, field), field({"type": "string", "enum": ["B"]})),
        (with_ref(nullable_code, {"description": "Code"}, field), field({**nullable_code, "description": "Code"})),
        (with_ref({"type": "string"}, {"enum": [1, "B", None, True]}, field),
         field({"type": "string", "enum": ["B"]})),
        (with_ref({"type": "integer"}, {"const": 1.0}, mapping), mapping({"type": "integer", "const": 1.0})),
        (with_ref(counts, {"properties": {"total": {"type": "number", "description": "Total"}}}), typed_total),
        (with_ref(counts, closed), closed),
        (with_ref(mapping({"type": "number"}), counts), counts),
        (with_ref(counts, {"properties": {"x": True}}), {**counts, "properties": {"x": {"type": "integer"}}}),
        (with_ref(labels, codes), typed_codes),
        (with_ref(codes, labels), typed_codes),
        (with_ref({**counts, **optional}, optional), {**counts, **optional}),
        (with_ref(kinds, {"enum": ["A"]}, field), field({"type": "string", "enum": ["A"]})),
        (with_ref(kinds, {"enum": ["B", "C"]}, field), field({"type": "string", "enum": ["B"]})),
        (with_ref(kinds, {"const": "A"}, field), field({"type": "string", "enum": ["A"]})),
        (mixed_enum, mapping({"enum": ["A", 2.0]})),
    ):
        request = tools(deepcopy(params))
        prompt = bundle.token_streams.build_prompt("schema", messages, request)
        assert request == tools(params)
        assert prompt == bundle.token_streams.build_prompt("schema", messages, tools(expanded))
        assert "$ref" not in bundle.tokenizer.decode(prompt)
    for ref in ("#", "#/$defs/missing", "other.json#/Item"):
        try:
            bundle.token_streams.build_prompt("schema", messages, tools(field({"$ref": ref})))
        except TokenStreamError as exc:
            assert "$ref" in str(exc)
        else:
            raise AssertionError(f"Accepted unusable schema reference {ref}")
    conflicting = deepcopy(combined)
    conflicting["properties"]["tags"]["properties"]["amount"] = {"type": "string"}
    for invalid in (
        conflicting,
        with_ref(multi, concrete, field),
        with_ref(concrete, multi, field),
        with_ref(multi, concrete),
        array(field(concrete)),
        field({**nullable_string, "enum": [1, True]}),
        with_ref(conditional, nullable_string, field),
        with_ref(nullable_string, conditional, field),
        with_ref(untyped, {"type": "string", "enum": ["A"]}, field),
        with_ref({"type": "integer"}, annotated_code, field),
        with_ref(closed, {**optional, "required": ["currency"]}),
        with_ref(base, {"additionalProperties": False}),
        with_ref(counts, optional),
        with_ref(optional, counts, field),
        with_ref(counts, {**optional, "required": ["currency"]}),
        with_ref(labels, {"properties": {"code": {"enum": ["C"]}}}),
        with_ref(counts, maybe_code),
        with_ref(counts, field({"const": "abc"})),
        with_ref(field({"const": "abc"}), counts),
        with_ref({"type": "string"}, {"enum": [1, 2]}, field),
        with_ref({"const": True}, {"type": "integer"}, field),
        with_ref({"type": "number"}, {"enum": [False, True]}, field),
        with_ref({"type": "integer"}, {"const": 1.5}, field),
        with_ref(kinds, {"enum": ["C"]}, field),
        with_ref(kinds, {"const": "C"}, field),
        with_ref({"enum": [True]}, {"enum": [1]}, field),
        with_ref({"const": False}, {"const": 0}, field),
        with_ref({"const": {"x": [1]}}, {"enum": [{"x": [True]}]}, field),
    ):
        try:
            bundle.token_streams.build_prompt("schema", messages, tools(invalid))
        except TokenStreamError as exc:
            assert "$ref" in str(exc)
        else:
            raise AssertionError(f"Accepted conflicting reference constraints {invalid}")

    # Each branch is acyclic. The budget must cover sibling references and all tools.
    leaf = {"type": "string", "description": "x" * 256}
    pair = {"type": "object", "properties": {key: {"$ref": "#/$defs/Leaf"} for key in ("a", "b")}}
    shared = {**field({"$ref": "#/$defs/Pair"}), "$defs": {"Leaf": leaf, "Pair": pair}}
    request = tools(shared)
    other = deepcopy(request)
    other[0]["function"]["name"] = "second"
    with patch("proxyserver.tokenization.gemma4_schema._MAX_REFERENCE_BYTES", 1024):
        bundle.token_streams.build_prompt("schema", messages, request)
        copied = with_ref(mapping(leaf), {"properties": {"a": {}, "b": {}, "c": {}}})
        for oversized in (request + other, tools(copied)):
            try:
                bundle.token_streams.build_prompt("schema", messages, oversized)
            except TokenStreamError as exc:
                assert "$ref" in str(exc) and "1024 bytes" in str(exc)
            else:
                raise AssertionError("Exceeded the shared reference expansion budget")
    for supplied, canonical in (
        ({"properties": props}, {"type": "object", "properties": props}),
        (Lookup.model_json_schema(), nullable),
        (field(untyped), field({**native, "enum": ["B", "C"]})),
        (field(annotated_code), field({**native, "enum": ["B", "C"]})),
        (field(restricted), field(kinds)),
        (with_ref(restricted, {}, field), field(kinds)),
        (with_ref(field(restricted), {}), field(kinds)),
        (field({**concrete, "enum": ["A", "B", False]}), field(kinds)),
        (array(restricted), array(kinds)),
        (matrix(field(concrete)), matrix(field(concrete))),
        (with_ref(field(concrete), {}, matrix), matrix(field(concrete))),
        (matrix(field(conditional)), matrix(field(conditional))),
        ({"properties": {"loc": {"type": ["null", "string"]}}}, nullable),
        ({"properties": {"rows": nested}}, {"type": "object", "properties": {"rows": expected}}),
        (Maps.model_json_schema(), maps),
        (field({"type": "object", "additionalProperties": {"type": "integer"}, "description": "Counts."}),
         field({"type": "object", "properties": {}, "description": "Counts. Arbitrary string keys with integer values."})),
        (field({"type": "object", "title": "Tags", "default": {}}), field({"type": "object", "properties": {}})),
        (field({"type": "object", "additionalProperties": True}),
         field({"type": "object", "properties": {}, "description": "Additional keys may have any value."})),
        (field({**mixed, "additionalProperties": False}), field({**mixed, "description": "No additional keys are allowed."})),
        (field({**mixed, "additionalProperties": {"type": "number"}}),
         field({**mixed, "description": "Additional keys with number values."})),
        (named, named), (shorthand, shorthand),
        ({}, {}), (nullable, nullable),
    ):
        original = tools(supplied)
        request = deepcopy(original)
        for effort in ("off", "high"):
            prompt = bundle.token_streams.build_prompt("schema", messages, request, effort)
            assert request == original
            assert prompt == as_token_ids(bundle.tokenizer.apply_chat_template(
                messages, tools=tools(canonical), tokenize=True, add_generation_prompt=True,
                enable_thinking=effort == "high",
            ), what="native Gemma tool schema")
    check("Gemma object and nullable parameters match native declarations without changing requests", True)


def check_parser(bundle):
    tok = bundle.tokenizer

    def parse(text, **kwargs):
        return bundle.tool_parser.decode_completion(tok.encode(text, add_special_tokens=False), **kwargs)

    result = parse('<|tool_call>call:write{items:[true,null,-2.5,{s:<|"|>a,\n"b":{c}<|"|>}]}<tool_call|><|tool_response>')
    call, = result.tool_calls
    assert json.loads(call.arguments) == {"items": [True, None, -2.5, {"s": 'a,\n"b":{c}'}]}
    result = parse('<|tool_call>call:lookup{ address :{ postal  code :<|"|>0123<|"|>}}<tool_call|>')
    assert json.loads(result.tool_calls[0].arguments) == {"address": {"postal  code": "0123"}}
    for bad in (CALL[:-1], '<|tool_call>call:x{k:1,k:2}<tool_call|>',
                '<|tool_call>call:x{   :1}<tool_call|>', '<|tool_call>call:x{a b:1, a b :2}<tool_call|>',
                '<|tool_call>call:x{k:<|"|>broken}<tool_call|>', "<|tool_call>" + CALL + "<tool_call|>"):
        result = parse(bad)
        assert result.content == bad and not result.tool_calls
    for header in ("<|channel>thought\n", " \n<|channel>thought\n", ""):
        result = parse(header + "plan" + CALL, reasoning_prefilled=not header)
        assert result.reasoning_content == "plan" + CALL and not result.tool_calls and not result.content
        result = parse(header + "plan<channel|>Done" + SECOND, reasoning_prefilled=True)
        assert result.reasoning_content == "plan" and result.content == "Done"
        assert [c.name for c in result.tool_calls] == ["verify"]
    nested = parse("outer<|channel>thought\ninner<channel|>" + CALL + "<channel|>Done", reasoning_prefilled=True)
    assert nested.content == "Done" and not nested.tool_calls and CALL in nested.reasoning_content
    for marker in ("<channel|>", "<|channel>"):
        thought = "Consider " + CALL.replace("0123", marker) + " or " + SECOND + " before answering."
        for header in ("<|channel>thought\n", ""):
            text = header + thought + "<channel|>Done"
            result = parse(text, reasoning_prefilled=not header)
            assert result.reasoning_content == thought and result.content == "Done" and not result.tool_calls
        assert bundle.reasoning.strip("<|channel>thought\n" + thought + "<channel|>Done") == "Done"
    result = parse("<|channel>thought\nunfinished <|tool_call>call:x{<channel|>Done" + SECOND)
    assert result.content == "Done" and [c.name for c in result.tool_calls] == ["verify"]
    prefix = "<|tool_call>oops"
    for thought in ("plan " + CALL, "end with <tool_call|> then " + CALL):
        text = prefix + "<|channel>thought\n" + thought + "<channel|>Done"
        result = parse(text)
        assert result.content == prefix + "Done" and result.reasoning_content == thought and not result.tool_calls
        assert bundle.reasoning.strip(text) == prefix + "Done"
        assert bundle.reasoning.extract(text) == thought
        assert [c.name for c in parse(text + SECOND).tool_calls] == ["verify"]
    hidden = "<|channel>thought\nhidden" + CALL + "<channel|>"
    outer = "<|tool_call>call:outer{arg:"
    interrupted = outer + hidden + CALL
    for ending in ("", "}<tool_call|>"):
        result = parse(interrupted + ending)
        assert result.reasoning_content == "hidden" + CALL and not result.tool_calls
        assert result.content == outer + CALL + ending
    result = parse(interrupted + "}<tool_call|>" + SECOND)
    assert [c.name for c in result.tool_calls] == ["verify"]
    assert result.content == outer + CALL + "}<tool_call|>"
    mixed = "before" + hidden + SECOND + "after<|channel>thought\nunfinished" + CALL
    result = parse(mixed)
    assert result.content == "beforeafter" and [c.name for c in result.tool_calls] == ["verify"]
    assert result.reasoning_content == "hidden" + CALL + "\n\nunfinished" + CALL
    assert bundle.tool_parser.reasoning.extract(mixed) == result.reasoning_content
    assert bundle.tool_parser.reasoning.strip(mixed) == "before" + SECOND + "after"
    assert bundle.tool_parser.parse_completion(mixed) == (result.content, result.tool_calls)
    assert bundle.tool_parser.parse_completion("<|tool_" + hidden + CALL[len("<|tool_"):]) == (CALL, [])
    result = parse("first<channel|>" + mixed, reasoning_prefilled=True)
    assert result.reasoning_content == "first\n\nhidden" + CALL + "\n\nunfinished" + CALL
    assert [c.name for c in result.tool_calls] == ["verify"]
    literal = "<|channel>thought\ntext<channel|>"
    result = parse(CALL.replace("0123", literal))
    assert json.loads(result.tool_calls[0].arguments) == {"code": literal} and not result.reasoning_content
    for value in (SECOND, "<tool_call|>", "<|tool_call>", "end <tool_call|> then " + SECOND + literal):
        quoted = CALL.replace("0123", value)
        result = parse(quoted + SECOND + hidden + "Done")
        assert [c.name for c in result.tool_calls] == ["lookup", "verify"]
        assert json.loads(result.tool_calls[0].arguments) == {"code": value}
        assert result.content == "Done" and result.reasoning_content == "hidden" + CALL
        assert bundle.reasoning.strip(quoted + hidden) == quoted
    unfinished = '<|tool_call>call:lookup{code:<|"|>end <tool_call|> then ' + SECOND
    result = parse(unfinished)
    assert result.content == unfinished and not result.tool_calls
    ids = [token for char in literal + CALL for token in tok.encode(char, add_special_tokens=False)]
    result = bundle.tool_parser.decode_completion(ids)
    assert result.content == literal + CALL and not result.tool_calls and not result.reasoning_content
    assert bundle.tool_parser.extract_reasoning(ids) is None
    assert bundle.tool_parser.parse(CALL) == bundle.tool_parser.parse_token_ids(
        tok.encode(CALL, add_special_tokens=False)
    )
    for skip in (False, True):
        result = parse("<|channel>thought\nplan<channel|>🚀world" + CALL,
                       stop_strings=("orld",), stop_skip_special_tokens=skip)
        assert result.content == "🚀w" and result.reasoning_content == "plan" and not result.tool_calls
        result = parse("visible<|channel>thought\nworld" + CALL, stop_strings=("orld",), stop_skip_special_tokens=skip)
        assert result.content == "visible" and result.reasoning_content == "w" and not result.tool_calls
    result = parse(CALL, stop_strings=("call|>",))
    assert not result.tool_calls and result.content.endswith("<tool_")
    assert parse("<|tool_response>", stop_strings=("<|tool_response>",)).content == ""
    assert parse("STOP<|tool_response>", stop_strings=("STOP",)).content == ""
    assert parse(CALL + "<turn|>", stop_strings=("<turn|>",)).content == CALL
    check("native arguments, malformed calls, truncated thinking and partial-token stops", True)


async def check_rollout(registry, model, thinking):
    provider = RecordingProvider()
    provider.models = registry
    tok = registry.resolve(model).tokenizer
    proxy = LLMProxyServer(api_key="test", save_rollout_sessions=False, completion_handler=make_completion_handler(provider))
    opening = [{"role": "user", "content": "Check the code."}]
    session = model.replace("-", "") + ("high" if thinking else "off")
    effort = "high" if thinking else None

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    def render(messages):
        return as_token_ids(tok.apply_chat_template(
            messages, tools=TOOLS, tokenize=True, add_generation_prompt=True, enable_thinking=thinking,
        ), what="canonical Gemma template")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://test") as http:
        async def chat(messages, mode=effort, segment=0, sid=session):
            return await http.post("/v1/chat/completions", headers={"Authorization": f"Bearer test|{sid}|agent"},
                                   json={"model": model, "messages": messages, "tools": TOOLS,
                                         "reasoning_effort": mode, "rollout": {"segment_index": segment}})

        assert (await chat(opening, "medium")).status_code == 400
        thought = "<|channel>thought\nplan\n<channel|>" if thinking else ""
        sample = thought + CALL.replace("code:", "postal code:") + SECOND + ("<|tool_response>" if thinking else "")
        first_ids = provider.next_tokens = encode(sample)
        first = await chat(opening)
        assert first.status_code == 200, first.text
        choice = first.json()["choices"][0]
        message = choice["message"]
        assert choice["finish_reason"] == "tool_calls" and message["content"] is None
        assert message.get("reasoning_content") == ("plan" if thinking else None)
        calls = message["tool_calls"]
        assert [json.loads(c["function"]["arguments"]) for c in calls] == [{"postal code": "0123"}, {}]
        assert (await chat(opening, effort or "off")).json()["choices"] == [choice]
        assert provider.prompts == [render(opening)]
        results = [{"role": "tool", "tool_call_id": c["id"], "content": value}
                   for c, value in zip(reversed(calls), ("yes", "found"))]
        history = [*opening, message, *results]
        assert (await chat(history, "off" if thinking else "high")).status_code == 400
        assert (await chat([*opening, message, {**results[0], "tool_call_id": "missing"}])).status_code == 400
        assert (await chat([*opening, message, {**results[0], "name": "lookup"}])).status_code == 400
        for partial in (history[:-1], [*history[:-1], {"role": "user", "content": "Continue."}]):
            rejected = await chat(partial)
            assert rejected.status_code == 400 and "every parallel call" in rejected.text
        assert len(provider.prompts) == 1
        second_ids = provider.next_tokens = encode(("checked\n<channel|>" if thinking else "") + "Done<turn|>")
        second = await chat(history)
        assert second.status_code == 200, second.text
        answer = second.json()["choices"][0]["message"]
        assert answer["content"] == "Done" and answer.get("reasoning_content") == ("checked" if thinking else None)
        assert (await chat(history)).json()["choices"] == second.json()["choices"]
        responses = ('<|tool_response>response:verify{value:<|"|>yes<|"|>}<tool_response|>'
                     '<|tool_response>response:lookup{value:<|"|>found<|"|>}<tool_response|>')
        suffix = responses.removeprefix("<|tool_response>") + "<|channel>thought\n" if thinking else responses
        assert provider.prompts[1] == provider.prompts[0] + first_ids + encode(suffix)
        follow = [*history, answer, {"role": "user", "content": "Again"}]
        provider.next_tokens = encode("OK<turn|>")
        assert (await chat(follow)).status_code == 200
        header = "<|turn>model\n" + ("" if thinking else "<|channel>thought\n<channel|>")
        assert provider.prompts[2] == provider.prompts[1] + second_ids + encode("\n<|turn>user\nAgain<turn|>\n" + header)
        # A fresh segment renders retained calls with argument objects.
        no_id = {"role": "tool", "content": "found"}
        anonymous = [{k: v for k, v in c.items() if k != "id"} for c in calls]
        verify = {"name": "verify", "response": "yes"}
        lookup = {"name": "lookup", "response": "found"}
        embedded = {**message, "tool_responses": [verify, lookup]}
        duplicate_id = {**calls[1], "id": calls[0]["id"]}
        bad_unicode = {**calls[0], "function": {"name": "lookup", "arguments": r'{"code":"\ud800"}'}}
        # The recursive Jinja macro reaches its nesting limit before the JSON decoder.
        nested = '{"data":' + "[" * 400 + "0" + "]" * 400 + "}"
        deep_call = {**calls[0], "function": {"name": "lookup", "arguments": nested}}
        retained = {**message, "tool_calls": [deep_call]}
        rejected = await chat([*opening, retained, no_id], segment=1)
        assert rejected.status_code == 400 and "nested" in rejected.text
        for bad in (None, lookup, {"name": "verify"}, {"response": "yes"}, {"name": 3, "response": "yes"},
                    {**verify, "tool_call_id": calls[0]["id"]}):
            invalid = {**message, "tool_responses": [bad, lookup]}
            assert (await chat([*opening, invalid], segment=1)).status_code == 400
        for invalid in ([message, results[0]], [message, no_id], [message, {**no_id, "tool_call_id": "missing"}],
                        [message, {**results[0], "name": "lookup"}], [message, results[0], results[0]],
                        [{**message, "tool_responses": [verify]}], [embedded, results[0]],
                        [{**embedded, "tool_calls": [calls[0], duplicate_id]}],
                        [{**message, "tool_calls": [bad_unicode]}, no_id],
                        [{**message, "tool_calls": anonymous}, no_id, no_id],
                        [{**message, "tool_calls": [calls[0], calls[0]]}, results[1]]):
            assert (await chat([*opening, *invalid], segment=1)).status_code == 400
        assert len(provider.prompts) == 3
        if thinking:
            # Sampling can split the same repeated channel header across extra tokens.
            provider.next_tokens = encode("\n<|channel>th") + encode("ought\nverified<channel|>Done" + SECOND)
            assert tok.decode(provider.next_tokens) == "\n<|channel>thought\nverified<channel|>Done" + SECOND
        fresh = await chat(history, segment=1)
        assert fresh.status_code == 200, fresh.text
        if thinking:
            reply = fresh.json()["choices"][0]["message"]
            assert reply["content"] == "Done" and reply["reasoning_content"] == "verified"
            assert [c["function"]["name"] for c in reply["tool_calls"]] == ["verify"]
        for call in calls:
            call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        assert provider.prompts[3] == render(history)
        if thinking:
            assert provider.prompts[1] == provider.prompts[3]
        assert (await http.post(f"/sessions/{session}/finalize")).status_code == 200
        record = (await http.get(f"/sessions/{session}")).json()
        streams = record_to_streams(record, roles={"agent": "worker"})
        assert len(streams) == 2 and streams[0].tokens == provider.prompts[2] + encode("OK<turn|>")
        assert streams[1].tokens == provider.prompts[3] + provider.next_tokens
        assert record["turns"][1]["request_messages"] == results
        assert (await chat([*opening, embedded], sid=session + "embedded")).status_code == 200
        assert provider.prompts[-1] == provider.prompts[3]
        check(f"{model} {effort or 'default'} parallel results, replay, compaction and training prefixes", True)

        sid = session + "repeated"
        provider.next_tokens = encode(thought + CALL + CALL.replace("0123", "4567") + "<|tool_response>")
        first = await chat(opening, sid=sid)
        message = first.json()["choices"][0]["message"]
        calls = message["tool_calls"]
        results = [{"role": "tool", "tool_call_id": c["id"], "content": value}
                   for c, value in zip(reversed(calls), ("second result", "first result"))]
        history = [*opening, message, *results]
        provider.next_tokens = second_ids
        for segment in (0, 1):
            assert (await chat(history, segment=segment, sid=sid)).status_code == 200
            prompt = tok.decode(provider.prompts[-1])
            assert prompt.index("first result") < prompt.index("second result")
        embedded = {**message, "tool_responses": [lookup, lookup]}
        assert (await chat([*opening, embedded], segment=2, sid=sid)).status_code == 400
        embedded["tool_responses"] = [{"name": "lookup", "response": r["content"], "tool_call_id": r["tool_call_id"]}
                                      for r in results]
        assert (await chat([*opening, embedded], segment=2, sid=sid)).status_code == 200
        assert provider.prompts[-1] == provider.prompts[-2]
        assert (await http.post(f"/sessions/{sid}/finalize")).status_code == 200
        record = (await http.get(f"/sessions/{sid}")).json()
        assert [t["request_messages"] for t in record["turns"]] == [opening, results, history, [*opening, embedded]]
        check(f"{model} repeated function results follow call order without changing recordings", True)

        sid = session + "pending"
        value = "end <tool_call|> then " + SECOND
        sampled = provider.next_tokens = encode(thought + CALL.replace("0123", value) + "<|tool_response>")
        first = await chat(opening, sid=sid)
        message = first.json()["choices"][0]["message"]
        call, = message["tool_calls"]
        assert call["function"]["name"] == "lookup" and json.loads(call["function"]["arguments"]) == {"code": value}
        assert (await chat(opening, sid=sid)).json()["choices"] == first.json()["choices"]
        pending = [*opening, message]
        user = {"role": "user", "content": "Continue."}
        count = len(provider.prompts)
        for segment in (0, 1):
            rejected = await chat([*pending, user], segment=segment, sid=sid)
            assert rejected.status_code == 400 and "tool result" in rejected.text
        assert (await chat(pending, segment=1, sid=sid)).status_code == 400
        assert len(provider.prompts) == count
        history = [*pending, no_id, user]
        provider.next_tokens = encode("Done<turn|>")
        for segment in (0, 1):
            response = await chat(history, segment=segment, sid=sid)
            assert response.status_code == 200, response.text
            prompt = tok.decode(provider.prompts[-1])
            assert prompt.count("<|tool_response>response:lookup{") == 1
            assert "<tool_response|><turn|>\n<|turn>user\nContinue." in prompt
        assert (await http.post(f"/sessions/{sid}/finalize")).status_code == 200
        record = (await http.get(f"/sessions/{sid}")).json()
        assert [turn["request_messages"] for turn in record["turns"]] == [opening, [no_id, user], history]
        streams = record_to_streams(record, roles={"agent": "worker"})
        assert streams[0].tokens == provider.prompts[count] + provider.next_tokens
        prefix = provider.prompts[count - 1] + sampled
        assert provider.prompts[count][:len(prefix)] == prefix
        check(f"{model} {effort or 'default'} pending results, retry and single-call name resolution", True)

        for i, (visible, ending, gap) in enumerate((
            ("Checking." + CALL, "<turn|>", "\n"),
            (CALL + SECOND, "<eos>", "<turn|>\n"),
            ("<|tool_call>call:lookup{code:bad}<tool_call|>", "<|tool_response>", "<tool_response|><turn|>\n"),
            ("Checking.", "<|tool_response>", "<tool_response|><turn|>\n"),
            ("", "<|tool_response>", "<tool_response|><turn|>\n"),
        )):
            sid = f"{session}recovery{i}"
            count = len(provider.prompts)
            sampled = provider.next_tokens = encode(thought + visible + ending)
            first = await chat(opening, sid=sid)
            choice = first.json()["choices"][0]
            message = choice["message"]
            assert choice["finish_reason"] == "stop" and not message.get("tool_calls")
            assert message["content"] == (visible or ending)
            assert message.get("reasoning_content") == ("plan" if thinking else None)
            assert (await chat(opening, sid=sid)).json()["choices"] == [choice]
            assert (await chat([*opening, message, no_id], sid=sid)).status_code == 400
            provider.next_tokens = encode("Done<turn|>")
            history = [*opening, message, user]
            follow = await chat(history, sid=sid)
            assert follow.status_code == 200, follow.text
            assert (await chat(history, sid=sid)).json()["choices"] == follow.json()["choices"]
            assert len(provider.prompts) == count + 2
            assert provider.prompts[-1] == provider.prompts[count] + sampled + encode(
                gap + "<|turn>user\nContinue.<turn|>\n" + header
            )
            if not visible:
                compacted = await chat(history, segment=1, sid=sid)
                assert compacted.status_code == 200, compacted.text
                assert (await chat(history, segment=1, sid=sid)).json()["choices"] == compacted.json()["choices"]
                assert len(provider.prompts) == count + 3
                prompt = tok.decode(provider.prompts[-1])
                assert prompt.count("<|tool_response>") == prompt.count("<tool_response|>") == 1
                assert "<|tool_response><tool_response|><turn|>\n<|turn>user\nContinue." in prompt
            assert (await http.post(f"/sessions/{sid}/finalize")).status_code == 200
            record = (await http.get(f"/sessions/{sid}")).json()
            assert record["turns"][0]["completion_token_ids"] == sampled
            assert record["turns"][1]["request_messages"] == [user]
            streams = record_to_streams(record, roles={"agent": "worker"})
            assert streams[0].tokens == provider.prompts[count + 1] + provider.next_tokens
            if not visible:
                assert record["turns"][2]["request_messages"] == history
                assert record["turns"][2]["request_messages"][1]["content"] == ending
                assert streams[1].tokens == provider.prompts[-1] + provider.next_tokens
        check(f"{model} {effort or 'default'} closed calls and stray response headers recover in place", True)

        # A retained, completed action may still include prose before the call.
        prose = {"role": "assistant", "content": "Checking."}
        result = {**no_id, "tool_call_id": call["id"]}
        history = [*opening, {**prose, "tool_calls": [call]}, result]
        provider.next_tokens = second_ids
        assert (await chat(history, sid=session + "prose")).status_code == 200
        native = {**call, "function": {"name": "lookup", "arguments": json.loads(call["function"]["arguments"])}}
        action = {"role": "assistant", "content": "", "tool_calls": [native]}
        assert provider.prompts[-1] == render([*opening, prose, action, result])
        check(f"{model} retained prose before calls", True)


async def main():
    registry = ModelRegistry()
    for model, fingerprint in FINGERPRINTS.items():
        bundle = registry.resolve(model)
        assert bundle.sampling_defaults == {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
        assert bundle.stop_token_ids == (1, 106, 50)
        payload = registry.fingerprint_payload(model)
        assert payload["fingerprint"] == fingerprint
        assert payload["template_pin"] == "f95c62096ea678a16e19666dac8f6abe79fef0e6bfb0e44c73c1b1448fe7fc31"
        check(f"{model} public tokenizer and canonical chat template", True)
        check_tool_schemas(bundle)
        check_nullable_constraints(bundle)
        check_pattern_properties(bundle)
        check_parser(bundle)
        for thinking in (False, True):
            await check_rollout(registry, model, thinking)


if __name__ == "__main__":
    asyncio.run(main())
