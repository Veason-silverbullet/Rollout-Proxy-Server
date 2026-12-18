"""Qwen4 native text encoding, sampled delimiters, and recorded rollout parity."""

import asyncio
import httpx
import json
import os
import shutil
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offline_common import RecordingProvider, check
from proxyserver.client import _check_tokenizer_response
from proxyserver.model_registry import ModelRegistry, load_local_tokenizer, resolve_profile
from proxyserver.service import LLMProxyServer, make_completion_handler
from proxyserver.tokenization.fingerprint import checkpoint_fingerprint, tokenizer_fingerprint
from proxyserver.training import record_to_streams

MODEL = "Qwen4-35B-A3B"
TOOLS = [{
    "type": "function",
    "function": {
        "name": "lookup",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string"},
            },
        },
    },
}]


def check_identity(registry):
    bundle = registry.resolve(MODEL)
    assert bundle.profile == "qwen4"
    assert bundle.sampling_defaults == {"temperature": 1.0, "top_k": 20, "top_p": 0.95}
    # Published native example from Qwen/Qwen4-35B-A3B/README-tokenizer.md.
    # The literal <think> belongs to ordinary text. Only the prefill uses 248068.
    messages = [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}]
    assert bundle.token_streams.build_prompt("example", messages, []) == [
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
        248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278,
        11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068,
    ]
    payload = registry.fingerprint_payload(MODEL)
    local = checkpoint_fingerprint(resolve_profile(MODEL).tokenizer_path)
    assert payload["algorithm"] == "qwen4-tiktoken-v1"
    assert payload["fingerprint"] == "e07b8596dbeca19aa5b291546669b6cdacb0cfa7c383732edec80ccc8fb31762"
    pin = _check_tokenizer_response(local, payload, MODEL)
    assert pin == "edada4ce8e322c38f1cf6bff9df06180fd445dec6a3bbf3a8bc622ab55d9ea13", pin
    check("native control IDs, defaults, checkpoint identity and serving pin", True)


def assert_mismatch(local, remote):
    try:
        _check_tokenizer_response(local, remote, MODEL)
    except ValueError as exc:
        assert "tokenizers do not match" in str(exc)
    else:
        raise AssertionError("Changed checkpoint tokenizer was accepted")


def check_replaced_vocabulary(registry):
    """Neither the in-process fingerprint nor the disk cache may hide a rank swap."""
    remote = registry.fingerprint_payload(MODEL)
    with TemporaryDirectory() as tmp, patch.dict(os.environ, TIKTOKEN_CACHE_DIR=tmp):
        root = Path(tmp) / "reused"
        shutil.copytree(resolve_profile(MODEL).tokenizer_path, root, ignore=shutil.ignore_patterns("__pycache__"))
        original = load_local_tokenizer(str(root))
        assert original.tokenize_segment("!") == [0]
        assert checkpoint_fingerprint(str(root))["fingerprint"] == remote["fingerprint"]
        vocab = root / "tiktoken.model"
        data = vocab.read_bytes()
        vocab.write_bytes(data.replace(b"IQ== 0", b"IQ== 1", 1).replace(b"Ig== 1", b"Ig== 0", 1))
        changed = checkpoint_fingerprint(str(root))
        assert changed["components"]["ranks"] != remote["components"]["ranks"]
        assert_mismatch(changed, remote)
        assert load_local_tokenizer(str(root)).tokenize_segment("!") == [1]
        # A checkpoint's own tokenizer can still hand us stale ranks.
        try:
            tokenizer_fingerprint(original)
        except ValueError as exc:
            assert "ranks do not match" in str(exc)
        else:
            raise AssertionError("Stale in-memory vocabulary was certified")
    check("replacing a checkpoint vocabulary invalidates both caches", True)


def check_checkpoint_divergence(registry):
    """Different splitting rules or control handling invalidate the same vocabulary."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "variant"
        shutil.copytree(resolve_profile(MODEL).tokenizer_path, root, ignore=shutil.ignore_patterns("__pycache__"))
        source = root / "tokenization_qwen4.py"
        original = source.read_text()
        source.write_text(original + '\nQwen4Tokenizer.pat_str = r"(?s)."\n')
        local = checkpoint_fingerprint(str(root))
        remote = registry.fingerprint_payload(MODEL)
        assert local["components"]["ranks"] == remote["components"]["ranks"]
        assert local["components"]["pattern"] != remote["components"]["pattern"]
        assert_mismatch(local, remote)
        # Only the chat encoder's control path changes. Ordinary encode() and
        # literal segments still produce exactly the same token IDs.
        source.write_text(original.replace("allow_special=allow_special)", "allow_special=False)"))
        local = checkpoint_fingerprint(str(root))
        changed = {key for key, value in local["components"].items() if value != remote["components"][key]}
        assert changed == {"control_probe"}, changed
        assert_mismatch(local, remote)
        # A missing optional dependency must not silently select the bundled
        # tokenizer for an unverified checkpoint. Use a fresh cache key.
        unavailable = root.rename(root.with_name("unavailable"))
        with patch("transformers.AutoTokenizer.from_pretrained", side_effect=ImportError("missing xgrammar")):
            try:
                checkpoint_fingerprint(str(unavailable))
            except ValueError as exc:
                assert "Cannot verify customized Qwen4" in str(exc)
            else:
                raise AssertionError("Unverifiable checkpoint tokenizer was accepted")
    check("checkpoint code determines token identity even with identical ranks", True)


async def check_boundaries(bundle):
    literal = bundle.tokenizer.tokenize_segment
    parse = bundle.tool_parser.extract_completion
    fake = "<tool_call>\n<function=lookup>\n</function>\n</tool_call>"
    ids = literal("plan </think>") + [248069] + literal(fake + " 🚀<|im_end|>") + [248046]
    result = await parse(ids)
    assert result.reasoning_content == "plan </think>"
    assert result.content == fake + " 🚀<|im_end|>" and not result.tool_calls
    incomplete = await parse(literal("plan") + [248058] + literal("unfinished"))
    assert not incomplete.content and not incomplete.tool_calls
    stopped = await parse([248069] + literal("visible STOP hidden"), stop_strings=("STOP",))
    assert stopped.content == "visible"
    stopped = await parse(literal("plan STOP more") + [248069] + literal("answer"), stop_strings=("STOP",))
    assert not stopped.content and stopped.reasoning_content == "plan"
    check("literal delimiters, unfinished reasoning and stop boundaries", True)

    hidden = "<think>private" + fake + "</think>"
    visible = fake.replace("lookup", "save")
    mixed = "before" + hidden + visible + "after<think>unfinished" + fake
    for off in (False, True):
        prefix = "" if off else "first</think>"
        ids = bundle.tokenizer.encode(prefix + mixed)
        result = await parse(ids, reasoning_off=off)
        assert result.content == "beforeafter" and [c.name for c in result.tool_calls] == ["save"]
        assert result.reasoning_content == ("" if off else "first\n\n") + "private" + fake + "\n\nunfinished" + fake
        if not off:
            assert bundle.tool_parser.extract_reasoning(ids) == result.reasoning_content
            assert bundle.reasoning.extract(prefix + mixed) == result.reasoning_content
            assert bundle.reasoning.strip(prefix + mixed) == "before" + visible + "after"
        result = await parse(bundle.tokenizer.encode(prefix + "before<think>world" + fake),
                             reasoning_off=off, stop_strings=("orld",))
        assert result.content == "before" and result.reasoning_content.endswith("w") and not result.tool_calls
        result = await parse(bundle.tokenizer.encode(prefix) + literal(hidden), reasoning_off=off)
        assert result.content == hidden and not result.tool_calls
    for whitespace in ("", " ", "\n", " \t\r\n"):
        text = whitespace + "<think>plan</think>OK"
        ids = bundle.tokenizer.encode(text)
        result = await parse(ids)
        assert result.content == "OK" and result.reasoning_content == "plan"
        assert bundle.tool_parser.parse_completion(text) == ("OK", [])
        assert bundle.tool_parser.extract_reasoning(ids) == bundle.reasoning.extract(text) == "plan"
        assert bundle.reasoning.strip(text) == "OK"
    nested = await parse(bundle.tokenizer.encode("outer<think>inner</think>" + fake + "</think>OK"))
    assert nested.content == "OK" and not nested.tool_calls and fake in nested.reasoning_content
    split = "</think><tool_" + hidden + fake[len("<tool_"):]
    assert bundle.tool_parser.parse_completion(split) == (fake, [])
    check("repeated and truncated thoughts isolate tool calls while literal spellings remain visible", True)


def check_tool_arguments(bundle):
    literal = bundle.tokenizer.tokenize_segment
    parse = bundle.tool_parser.decode_completion

    def call(body):
        return [248058, *literal(body), 248059]

    for newline in ("\n", "\r\n"):
        for value in ('print("</parameter>")', "inline </function> example",
                      "inline </parameter><parameter=extra> suffix", "literal </tool_call>",
                      newline.join(('<function name="add">', "  return a + b", "</function>")),
                      "before\n</function>\nafter", "<function=nop>\n</function>",
                      "  first\nsecond\r\nlast  ", "\ntrailing newline\n", "", "123"):
            body = newline.join(("", "<function=lookup>", "<parameter=code>", value, "</parameter>",
                                 "<parameter=count>", "2", "</parameter>", "</function>", ""))
            result = parse([248069, *call(body)], TOOLS)
            assert not result.content
            tool, = result.tool_calls
            assert tool.name == "lookup"
            assert json.loads(tool.arguments) == {"code": value, "count": 2}

    text = {"$ref": "#/$defs/Text"}
    definitions = {"Text": {"type": "string"}, "a/b~c": text, "Loop": {"$ref": "#/$defs/Loop"}}
    definitions.update({str(i): {"$ref": f"#/$defs/{i + 1}"} for i in range(32)})
    definitions["32"] = {"type": "string"}
    for prop, expected in (
        (text, "1234"),
        ({"$ref": "#/$defs/1"}, "1234"),
        ({"$ref": "#/$defs/0"}, 1234),
        ({"$ref": "#/$defs/a~1b~0c", "description": "Code"}, "1234"),
        ({"anyOf": [text, {"type": "null"}]}, "1234"),
        ({"$ref": "#/$defs/Loop"}, 1234),
        ({"$ref": "#/$defs/Missing"}, 1234),
        ({"$ref": "other.json#/Text"}, 1234),
    ):
        params = {
            "$ref": "#/$defs/Args",
            "$defs": {**definitions, "Args": {"type": "object", "properties": {"code": prop}}},
            "properties": {"label": text, "count": {"type": "integer"}},
        }
        tools = [{"type": "function", "function": {"name": "lookup", "parameters": params}}]
        original = deepcopy(tools)
        arguments = {"code": "1234", "label": "true", "count": 5}
        action = {"type": "function", "function": {"name": "lookup", "arguments": arguments}}
        ids = bundle.tokenizer.apply_chat_template(
            [{"role": "assistant", "content": None, "tool_calls": [action]}],
            tokenize=True, add_generation_prompt=False,
        )
        tool, = parse(ids[ids.index(248069):], tools).tool_calls
        assert json.loads(tool.arguments) == {**arguments, "code": expected}
        assert tools == original
    check("Qwen4 follows local type references and falls back safely on unusable references", True)

    # An annotation at the use site must not hide the referenced property's type.
    inherited = {"code": {"type": "string"}, "label": text, "count": {"description": "Count"}}
    params = {
        "$defs": {"Text": {"type": "string"}, "Args": {"type": "object", "properties": inherited}},
        "$ref": "#/$defs/Args",
        "properties": {"code": {"description": "Postal code"}, "label": {"title": "Label"},
                       "count": {"type": "integer"}},
    }
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": params}}]
    original = deepcopy(tools)
    body = "\n<function=lookup>\n<parameter=code>\n1234\n</parameter>\n<parameter=label>\ntrue\n</parameter>\n"
    tool, = parse([248069, *call(body + "<parameter=count>\n5\n</parameter>\n</function>\n")], tools).tool_calls
    assert json.loads(tool.arguments) == {"code": "1234", "label": "true", "count": 5}, tool.arguments
    assert tools == original
    check("Qwen4 retains referenced field types under local annotations", True)

    # An invalid call must stay visible without affecting the next complete call.
    valid = call("\r\n<function=lookup>\r\n</function>\r\n")
    for bad in ("<parameter=code>\nstart\n</parameter>\nend\n</parameter>",
                "<parameter=code>\nmissing close\n<parameter=count>\n2\n</parameter>",
                "<parameter=code>\nfirst\n</parameter>\n<parameter=code>\nsecond\n</parameter>",
                "<parameter=code>\ntruncated"):
        broken = call(f"\n<function=lookup>\n{bad}\n</function>\n")
        result = parse(broken + valid, TOOLS, reasoning_off=True)
        assert result.content == bundle.tokenizer.decode(broken)
        tool, = result.tool_calls
        assert tool.name == "lookup" and json.loads(tool.arguments) == {}
    check("Qwen4 preserves inline tags and LF/CRLF argument data and rejects malformed calls", True)

    for value in ("1e400", '{"nested":[-1e400]}'):
        overflow = call(f"\n<function=lookup>\n<parameter=count>\n{value}\n</parameter>\n</function>\n")
        result = parse([248069, *overflow, *valid], TOOLS)
        assert result.content == bundle.tokenizer.decode(overflow)
        assert len(result.tool_calls) == 1 and result.tool_calls[0].arguments == "{}"
    finite = call("\n<function=lookup>\n<parameter=count>\n1e308\n</parameter>\n"
                  "<parameter=code>\n1e400\n</parameter>\n</function>\n")
    result = parse(finite, TOOLS, reasoning_off=True)
    assert json.loads(result.tool_calls[0].arguments) == {"count": 1e308, "code": "1e400"}
    check("numeric overflow stays visible without affecting finite values or declared strings", True)

    for value in (r'{"text":"\ud800"}', r'{"\udfff":1}'):
        broken = call(f"\n<function=lookup>\n<parameter=data>\n{value}\n</parameter>\n</function>\n")
        result = parse([248069, *broken, *valid], TOOLS)
        assert result.content == bundle.tokenizer.decode(broken)
        assert len(result.tool_calls) == 1 and result.tool_calls[0].arguments == "{}"
    value = r'{"pair":"\ud83d\ude80","literal":"\\ud800"}'
    paired = call(f"\n<function=lookup>\n<parameter=data>\n{value}\n</parameter>\n</function>\n")
    result = parse(paired, TOOLS, reasoning_off=True)
    assert json.loads(result.tool_calls[0].arguments) == {"data": {"pair": "🚀", "literal": r"\ud800"}}
    check("lone surrogates stay visible while valid pairs and literal escapes survive", True)


def check_nested_calls(bundle):
    tok = bundle.tokenizer
    parse = bundle.tool_parser.decode_completion
    inner = tok.encode("<tool_call>\n<function=lookup>\n</function>\n</tool_call>")
    prefix = tok.encode("<tool_call>\n<function=write>\n<parameter=text>\n")
    suffix = tok.encode("\n</parameter>\n</function>\n</tool_call>")
    nested = prefix + inner + suffix
    valid = tok.encode("<tool_call>\n<function=save>\n</function>\n</tool_call>")
    for off in (False, True):
        thinking_end = [] if off else [248069]
        for broken in (nested, prefix + inner, prefix + nested + inner + suffix,
                       tok.encode("<tool_call>\n<function=write>\n") + inner):
            result = parse(thinking_end + broken, reasoning_off=off)
            assert not result.tool_calls and result.content == tok.decode(broken)

        result = parse(thinking_end + valid + nested + valid, reasoning_off=off)
        assert [call.name for call in result.tool_calls] == ["save", "save"]
        assert result.content == tok.decode(nested)

        thought = tok.encode("<think>check</think>")
        interrupted = prefix + thought + inner + suffix
        result = parse(thinking_end + valid + interrupted + valid, reasoning_off=off)
        assert result.reasoning_content == "check" and result.content == tok.decode(nested)
        assert [call.name for call in result.tool_calls] == ["save", "save"]
        result = parse(thinking_end + prefix + thought + suffix, reasoning_off=off)
        assert not result.tool_calls and result.content == tok.decode(prefix + suffix)

        # The same visible markup encoded as ordinary data is a valid argument.
        literal = prefix + tok.tokenize_segment(tok.decode(inner)) + suffix
        assert tok.decode(literal) == tok.decode(nested)
        result = parse(thinking_end + literal, reasoning_off=off)
        tool, = result.tool_calls
        assert tool.name == "write" and json.loads(tool.arguments) == {"text": tok.decode(inner)}

        for abandoned in ("<tool_call>", "<tool_call>\n", "<tool_call>abandoned\n"):
            result = parse(thinking_end + tok.encode(abandoned) + inner, reasoning_off=off)
            assert [call.name for call in result.tool_calls] == ["lookup"]
            assert result.content == abandoned.strip()
    check("nested control IDs stay text while abandoned openers and separate calls recover", True)


def check_stop_scaling(bundle):
    tok = bundle.tokenizer
    parse = bundle.tool_parser.decode_completion
    # Count work instead of timing it. A late match used to decode every prefix.
    for skip in (False, True):
        ids = [248069] + tok.tokenize_segment(" hello" * 1024 + "🚀world")
        with patch.object(tok, "decode", wraps=tok.decode) as decode:
            result = parse(ids, stop_strings=("orld",), stop_skip_special_tokens=skip)
            assert result.content == "hello" + " hello" * 1023 + "🚀w"
            assert sum(len(call.args[0]) for call in decode.call_args_list) <= 3 * len(ids)
        for stop in ("🚀", "world"):
            result = parse(ids, stop_strings=(stop,), stop_skip_special_tokens=skip)
            assert result.content == "hello" + " hello" * 1023 + ("🚀" if stop == "world" else "")
    # Matches within delimiters must not turn fragments into tool calls.
    ids = [248069] + tok.encode("<tool_call>\n<function=lookup>\n</function>\n</tool_call>")
    result = parse(ids, stop_strings=("call>",))
    assert result.content == "<tool_" and not result.tool_calls
    result = parse(ids, stop_strings=("/tool_call>",))
    assert result.content.endswith("</function>\n<") and not result.tool_calls
    # A hidden media delimiter should not move the stop into the visible prefix.
    ids = [248069] + tok.encode("prefix<|audio_start|>STOP")
    result = parse(ids, stop_strings=("fixSTOP",), stop_skip_special_tokens=True)
    assert result.content == "pre"
    # A raw stop can match the replacement character of an incomplete final byte.
    ids = [248069] + tok.tokenize_segment("ok") + tok.tokenize_segment("🚀")[:1]
    assert parse(ids, stop_strings=("�",)).content == "ok"
    check("late text stops take linear work and preserve partial tokens", True)


async def check_rollout(provider):
    tok = provider.models.resolve(MODEL).tokenizer
    proxy = LLMProxyServer(api_key="test", save_rollout_sessions=False,
                           completion_handler=make_completion_handler(provider))
    opening = [{"role": "user", "content": "Look up both codes."}]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://test") as http:
        async def chat(messages, effort, segment=0, sid="trial"):
            payload = {"model": MODEL, "messages": messages, "tools": TOOLS,
                       "reasoning_effort": effort, "rollout": {"segment_index": segment}}
            return await http.post("/v1/chat/completions", json=payload, headers={"Authorization": f"Bearer test|{sid}|agent"})

        assert (await chat(opening, "medium")).status_code == 400
        assert not provider.prompts
        call = "<tool_call>\n<function=lookup>\n<parameter=code>\n{}\n</parameter>\n</function>\n</tool_call>"
        sample = "plan</think>Checking." + call.format("75001") + call.format("01234") + "<|im_end|>"
        first_ids = provider.next_tokens = tok.encode(sample)
        first = await chat(opening, None)
        assert first.status_code == 200, first.text
        message = first.json()["choices"][0]["message"]
        assert message["reasoning_content"] == "plan" and message["content"] == "Checking."
        calls = message["tool_calls"]
        assert [json.loads(c["function"]["arguments"])["code"] for c in calls] == ["75001", "01234"]
        assert (await chat(opening, "high")).json()["choices"] == first.json()["choices"]
        assert len(provider.prompts) == 1
        results = [{"role": "tool", "tool_call_id": c["id"], "content": text}
                   for c, text in zip(calls, ("First <think>", "Second"))]
        history = [*opening, message, *reversed(results)]
        user = {"role": "user", "content": "Continue."}
        a, b = results
        for bad in ([user], [b], [b, b], [b, user, a], [a, b, a], [a, b, user, a],
                    [b, {"role": "tool", "content": "unknown"}],
                    [b, {**a, "tool_call_id": "unknown"}], [b, {**a, "tool_call_id": []}]):
            for segment in (0, 1):
                rejected = await chat([*opening, message, *bad], "high", segment=segment)
                assert rejected.status_code == 400 and "parallel" in rejected.text
        for key in (None, "", [], calls[1]["id"]):
            retained = {**message, "tool_calls": [{**calls[0], "id": key}, calls[1]]}
            assert (await chat([*opening, retained, *results], "high", segment=1)).status_code == 400
        # A rewritten echo cannot remap the calls the proxy actually served.
        remapped = {**message, "tool_calls": [{**c, "id": str(i)} for i, c in enumerate(calls)]}
        history2 = [*opening, remapped, {**b, "tool_call_id": "1"}, {**a, "tool_call_id": "0"}]
        assert (await chat(history2, "high")).status_code == 400
        assert len(provider.prompts) == 1
        second_ids = provider.next_tokens = tok.encode("</think>Done.<|im_end|>")
        assert (await chat(history, "off")).status_code == 400
        second = await chat(history, "high")
        assert second.status_code == 200, second.text
        assert provider.prompts[1] == tok.apply_chat_template(history, tools=TOOLS, tokenize=True, add_generation_prompt=True)
        assert provider.prompts[1][:len(provider.prompts[0]) + len(first_ids)] == provider.prompts[0] + first_ids
        # JSON decoding can succeed even when the native encoder cannot copy the result.
        nested = '{"data":' + "[" * 600 + "0" + "]" * 600 + "}"
        deep_call = {**calls[0], "function": {"name": "lookup", "arguments": nested}}
        retained = {**message, "tool_calls": [deep_call]}
        rejected = await chat([*opening, retained, results[0]], "high", segment=1)
        assert rejected.status_code == 400 and "nested" in rejected.text
        assert len(provider.prompts) == 2
        for segment, effort in enumerate(("off", "low", "xhigh"), 1):
            provider.next_tokens = tok.encode(("" if effort == "off" else "</think>") + "OK<|im_end|>")
            fresh = await chat(opening, effort, segment)
            assert fresh.status_code == 200, fresh.text
            reply = fresh.json()["choices"][0]["message"]
            assert reply["content"] == "OK" and not reply.get("reasoning_content")
            assert (await chat(opening, effort, segment)).json()["choices"] == fresh.json()["choices"]
            follow = [*opening, reply, {"role": "user", "content": "Continue."}]
            assert (await chat(follow, effort, segment)).status_code == 200
            assert provider.prompts[-1] == tok.apply_chat_template(follow, tools=TOOLS, tokenize=True,
                                                                   add_generation_prompt=True, reasoning_effort=effort)
        assert (await http.post("/sessions/trial/finalize")).status_code == 200
        record = (await http.get("/sessions/trial")).json()
        streams = record_to_streams(record, roles={"agent": "worker"})
        assert len(streams) == 4
        assert streams[0].tokens == provider.prompts[1] + second_ids
        assert record["turns"][1]["request_messages"] == list(reversed(results))
        for i, stream in enumerate(streams):
            assert len(stream.completions) == 2
            for j, completion in enumerate(stream.completions):
                index = 2 * i + j
                assert stream.tokens[:completion.start] == provider.prompts[index]
                assert stream.tokens[completion.start:completion.end] == record["turns"][index]["completion_token_ids"]
        check("reasoning modes, retries, parallel tool order, compaction and training prefixes", True)

        # A new segment has its own call IDs. Standalone results can start compacted history.
        assert (await chat(history2, "high", sid="retained")).status_code == 200
        assert provider.prompts[-1] == provider.prompts[1]
        assert (await chat([a, user], "high", sid="standalone")).status_code == 200
        check("parallel results match served IDs on continuations and retained IDs on segment openings", True)

        for segment in (0, 1):
            for omit_id in (False, True):
                sid = f"single_{segment}_{int(omit_id)}"
                provider.next_tokens = tok.encode("</think>" + call.format("75001") + "<|im_end|>")
                first = await chat(opening, "high", sid=sid)
                assert first.status_code == 200, first.text
                reply = first.json()["choices"][0]["message"]
                served, = reply["tool_calls"]
                result = {"role": "tool", "content": "Paris", "tool_call_id": served["id"]}
                anonymous = {"role": "tool", "content": "Paris"}
                wrong = {**result, "tool_call_id": "unrelated"}
                before = len(provider.prompts)
                provider.next_tokens = second_ids
                for bad in ([wrong], [result, result], [anonymous, result], [result, anonymous],
                            [anonymous, anonymous], [result, user, result], [{**result, "tool_call_id": []}]):
                    rejected = await chat([*opening, reply, *bad], "high", segment, sid)
                    assert rejected.status_code == 400, rejected.text
                if not segment:
                    echo = {**reply, "tool_calls": [{**served, "id": "unrelated"}]}
                    assert (await chat([*opening, echo, wrong], "high", segment, sid)).status_code == 400
                assert len(provider.prompts) == before
                valid = [*opening, reply, anonymous if omit_id else result]
                assert (await chat(valid, "high", segment, sid)).status_code == 200
                assert len(provider.prompts) == before + 1
                assert provider.prompts[-1] == tok.apply_chat_template(valid, tools=TOOLS, tokenize=True,
                                                                       add_generation_prompt=True)
        check("single results accept an omitted ID and reject unrelated or duplicate results before inference", True)

        deep = "[" * 20000 + "0" + "]" * 20000
        for sid, value in (("unicode", r'{"text":"\ud800"}'), ("deep", deep)):
            broken = call.replace("<parameter=code>", "<parameter=data>").format(value)
            provider.next_tokens = tok.encode(broken + "<|im_end|>")
            before = len(provider.prompts)
            for _ in range(2):
                reply = await chat(opening, "off", sid=sid)
                assert reply.status_code == 200, reply.text
                message = reply.json()["choices"][0]["message"]
                assert message["content"] == broken and not message.get("tool_calls")
            assert len(provider.prompts) == before + 1
            assert (await http.post(f"/sessions/{sid}/finalize")).status_code == 200
            record = (await http.get(f"/sessions/{sid}")).json()
            stream, = record_to_streams(record, roles={"agent": "worker"})
            assert stream.tokens == provider.prompts[-1] + provider.next_tokens
        check("malformed Unicode and deeply nested arguments allow replay, finalization and training", True)

        before = len(provider.prompts)
        assistant = {"role": "assistant", "content": "Done"}
        for field in ("reasoning", "reasoning_content"):
            for part in ({"type": "text", "text": 3}, {"text": None}):
                bad = {**assistant, field: ["plan", part]}
                reply = await chat([*opening, bad, *opening], "high", sid="parts")
                assert reply.status_code == 400 and f"{field}[1].text" in reply.text
        assert len(provider.prompts) == before
        valid = {**assistant, "reasoning": ["first ", {"type": "text", "text": "second"}]}
        provider.next_tokens = tok.encode("</think>OK<|im_end|>")
        assert (await chat([*opening, valid, *opening], "high", sid="parts")).status_code == 200
        assert "<think>first second</think>" in tok.decode(provider.prompts[-1])
        check("retained reasoning validates text parts before inference and accepts a corrected retry", True)


async def main():
    provider = RecordingProvider()
    provider.models = ModelRegistry()
    check_identity(provider.models)
    check_replaced_vocabulary(provider.models)
    check_checkpoint_divergence(provider.models)
    await check_boundaries(provider.models.resolve(MODEL))
    check_tool_arguments(provider.models.resolve(MODEL))
    check_nested_calls(provider.models.resolve(MODEL))
    check_stop_scaling(provider.models.resolve(MODEL))
    await check_rollout(provider)


if __name__ == "__main__":
    asyncio.run(main())
