"""Gemma 4 text chat with tool results inside the current model turn."""

import asyncio
import json
import re
from ..token_stream import TokenStreamError, as_token_ids, tool_call_ids
from .base import ModelProfile
from . import gemma4_schema
from .stops import special_token_ids, stop_boundary, stop_text
from .tool_parser import BaseToolParser, DecodedCompletion, ToolCall

_MODEL = "<|turn>model\n"
_THOUGHT = "<|channel>thought\n"
_QUOTE = '<|"|>'
_CALL_START, _CALL_END, _RESPONSE_START = 48, 49, 50
_CHANNEL_START, _CHANNEL_END = 100, 101
_TURN_ENDS = (1, 106)
_STOPS = (*_TURN_ENDS, _RESPONSE_START)
_MARKERS = {"<|channel>": _CHANNEL_START, "<channel|>": _CHANNEL_END,
            "<|tool_call>": _CALL_START, "<tool_call|>": _CALL_END}
_MARKER_RE = re.compile("|".join(map(re.escape, _MARKERS)))


def _resolve_results(messages, start, calls, *, embedded=False):
    """Match a run of tool results to the preceding assistant in either render path."""
    names = [call["function"]["name"] for call in calls]
    repeated = len(set(names)) != len(names)
    by_name = embedded and not any("tool_call_id" in result for result in messages)
    if by_name and repeated:
        raise TokenStreamError("Gemma requires tool_call_id for repeated calls to the same function")
    ids = tool_call_ids(calls, required=not by_name and len(calls) > 1)
    keys = names if by_name else ids
    pending = dict(zip(keys, names))
    results = {}
    for i in range(start, len(messages)):
        message = messages[i]
        if not embedded and message["role"] != "tool":
            break
        key = message["name"] if by_name else message.get("tool_call_id")
        if key is None and len(calls) == 1:
            key = keys[0]
        name = pending.pop(key, None) if key is None or isinstance(key, str) else None
        if name is None:
            raise TokenStreamError("Gemma tool result must identify a preceding function call")
        if message.get("name") and message["name"] != name:
            raise TokenStreamError("Gemma tool result name disagrees with its tool_call_id")
        results[key] = {**message, "name": name}
    if pending and len(calls) > 1:
        raise TokenStreamError("Gemma requires a tool result for every parallel call in the same request")
    if pending:
        raise TokenStreamError("Gemma requires a tool result for the preceding call")
    # Gemma renders names but omits IDs. Repeated names need positional alignment.
    return [results[key] for key in keys] if repeated else list(results.values())


def prepare_delta_messages(messages, assistant):
    """Resolve result names from the calls actually served, before rendering."""
    results = _resolve_results(messages, 0, assistant.get("tool_calls") or [])
    remaining = messages[len(results):]
    if any(message["role"] != "user" for message in remaining):
        raise TokenStreamError("Gemma expects tool results followed by user messages within a segment")
    return results + remaining


def _template_messages(messages):
    """Give standalone results a model turn so Gemma's forward scan keeps them."""
    rendered = []
    standalone = None
    i = 0
    while i < len(messages):
        message = messages[i]
        i += 1
        if message["role"] == "tool":
            if standalone is None:
                standalone = []
                rendered.append({"role": "assistant", "content": "", "tool_responses": standalone})
            name = message.get("name") or "unknown"
            if not isinstance(name, str):
                raise TokenStreamError("Gemma tool result name must be a string")
            standalone.append({"name": name, "response": message.get("content")})
            continue

        standalone = None
        if any(message.get(key) and not isinstance(message[key], str) for key in ("reasoning", "reasoning_content")):
            raise TokenStreamError("Gemma reasoning must be text")
        calls = message.get("tool_calls")
        if message["role"] == "assistant" and not calls and message.get("content") == "<|tool_response>":
            # Rebalance the lone header echoed by a text client on segment opening.
            message = {**message, "content": "<|tool_response><tool_response|>"}
        if calls and (message.get("content") or "").strip():
            # Gemma renders results before prose. Adjacent assistant messages share one turn.
            rendered.append({"role": "assistant", "content": message["content"],
                             "reasoning": message.get("reasoning") or message.get("reasoning_content")})
            message = {**message, "content": "", "reasoning": None, "reasoning_content": None}
        responses = message.get("tool_responses")
        if responses is not None and not isinstance(responses, list):
            raise TokenStreamError("Gemma tool_responses must be a list")
        if responses:
            if not calls or len(responses) != len(calls):
                raise TokenStreamError("Gemma requires one embedded tool result per call")
            if i < len(messages) and messages[i]["role"] == "tool":
                raise TokenStreamError("Gemma cannot mix embedded results with following tool messages")
            if any(not isinstance(r, dict) or not isinstance(r.get("name"), str) or not r["name"].strip()
                   or "response" not in r for r in responses):
                raise TokenStreamError("Gemma embedded tool results require a name and response")
            message = {**message, "tool_responses": _resolve_results(responses, 0, calls, embedded=True)}
        rendered.append(message)
        if calls and not responses:
            results = _resolve_results(messages, i, calls)
            rendered.extend(results)
            i += len(results)
    return rendered


def render_prompt(manager, messages, tools, reasoning_effort, *, stream=None):
    """Render only new messages. Tool responses resume the open model turn."""
    thinking = reasoning_effort == "high"
    results = messages[0]["role"] == "tool"
    ids = as_token_ids(manager.tokenizer.apply_chat_template(
        _template_messages(messages), tools=gemma4_schema.template_tools(tools), tokenize=True,
        enable_thinking=thinking and stream is None, add_generation_prompt=stream is None,
    ), what="Gemma prompt")
    if stream is None:
        return ids

    # Deltas have no system block. Remove the BOS and any synthetic model header.
    prefix = [manager.tokenizer.bos_token_id]
    if results:
        if stream[-1] in _TURN_ENDS:
            raise TokenStreamError("Gemma model turn already closed. Start a new segment to submit tool results.")
        prefix += manager._tokenize(_MODEL, what="Gemma model header")
        if stream[-1] == _RESPONSE_START:
            prefix.append(_RESPONSE_START)
    if ids[:len(prefix)] != prefix:
        raise TokenStreamError("Unexpected Gemma inter-turn prefix")
    delta = ids[len(prefix):]
    if not results:
        delta = manager._turn_gap_ids(stream) + delta
        if stream[-1] == _RESPONSE_START:
            # _resolve_results ruled out pending calls. Close the stray header
            # in the prompt without inventing a tool result or editing sampled IDs.
            delta = manager._tokenize("<tool_response|>", what="Gemma empty response end") + delta
    if messages[-1]["role"] == "tool":
        return delta + (manager._tokenize(_THOUGHT, what="Gemma tool continuation") if thinking else [])
    return delta + manager._generation_prompt_ids(reasoning_effort or manager.default_reasoning_effort)


def _sections(markers, decode, prefilled=False, tail=""):
    """Keep calls inside thoughts and quoted markers inside arguments as data."""
    start = opener = last_boundary = 0
    thoughts = int(prefilled)
    calls = suspended = 0
    quoted = False
    for i, end, marker in markers:
        # An example inside a thought can also contain quoted channel markers.
        if calls and decode(last_boundary, i).count(_QUOTE) % 2:
            quoted = not quoted
        last_boundary = end
        if quoted:
            continue
        if marker == _CHANNEL_START:
            if not thoughts:
                # Keep a started call open for nesting, but abandon a stray opener.
                suspended = calls
                if calls and opener is not None:
                    prefix = decode(opener, i).removeprefix("<|tool_call>").lstrip()
                    if not prefix.startswith("call:"):
                        suspended = 0
                opener = i
            calls = 0
            thoughts += 1
        elif marker == _CHANNEL_END and thoughts:
            calls = 0
            thoughts -= 1
            if not thoughts:
                yield None, decode(start, opener)
                yield _CHANNEL_START, decode(opener, i).removeprefix(_THOUGHT).strip()
                start = end
                # An interrupted call can close but cannot itself be dispatched.
                calls, opener = suspended, None
        elif marker == _CALL_START:
            if not thoughts:
                # A nested or incomplete call cannot dispatch an inner call.
                opener = i if not calls else None
            calls += 1
        elif marker == _CALL_END and calls:
            calls -= 1
            if not thoughts and not calls and opener is not None:
                yield None, decode(start, opener)
                yield _CALL_START, decode(opener, end)
                start = end
    if thoughts:
        yield None, decode(start, opener)
        yield _CHANNEL_START, (decode(opener, None) + tail).removeprefix(_THOUGHT).strip()
    else:
        yield None, decode(start, None) + tail


def _text_sections(text):
    markers = ((m.start(), m.end(), _MARKERS[m[0]]) for m in _MARKER_RE.finditer(text))
    return _sections(markers, lambda start, end: text[start:end])


def _split_at_stop(token_ids):
    for i, token in enumerate(token_ids):
        if token in _STOPS:
            return token_ids[:i], token
    return token_ids, None


def _token_sections(token_ids, tokenizer, prefilled=False, tail=""):
    def decode(start, end):
        return tokenizer.decode(token_ids[start:end])

    # A repeated thought header after tool results opens the already prefilled channel.
    if prefilled and _CHANNEL_START in token_ids:
        i = token_ids.index(_CHANNEL_START)
        # The ASCII header can be sampled one character per token.
        if not decode(0, i).strip() and decode(i, i + len(_THOUGHT)).startswith(_THOUGHT):
            prefilled = False

    marker_ids = _MARKERS.values()
    markers = ((i, i + 1, token) for i, token in enumerate(token_ids) if token in marker_ids)
    return _sections(markers, decode, prefilled, tail)


class Gemma4Reasoning:
    # A thinking tool continuation already has the channel header in its prompt.
    prefill_ids = (100, 45518, 107)

    def extract(self, text):
        return self._extract(_text_sections(text))

    def extract_tokens(self, token_ids, tokenizer):
        token_ids, _ = _split_at_stop(token_ids)
        return self._extract(_token_sections(token_ids, tokenizer))

    @staticmethod
    def _extract(sections):
        return "\n\n".join(body for kind, body in sections if kind == _CHANNEL_START and body) or None

    def strip(self, text):
        return "".join(body for kind, body in _text_sections(text) if kind != _CHANNEL_START)


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate Gemma tool argument")
    return obj


def _parse_call(body):
    """Translate Gemma's bare keys and literal string delimiters to JSON."""
    head, brace, args = body.strip().partition("{")
    if not brace or not re.fullmatch(r"call:[^\s{}:]+", head):
        return None
    parts = (brace + args).split(_QUOTE)
    if len(parts) % 2 == 0:
        return None
    for i, part in enumerate(parts):
        if i % 2:
            parts[i] = json.dumps(part, ensure_ascii=False)
        elif '"' in part:
            return None
        else:
            # The template renders keys bare, including their internal spaces.
            parts[i] = re.sub(r'([{,]\s*)([^\s{}\[\],:][^{}\[\],:]*)(?=:)',
                              lambda m: m[1] + json.dumps(m[2].rstrip()), part)
    try:
        arguments = json.loads("".join(parts), object_pairs_hook=_unique_object)
        return ToolCall(head[5:], json.dumps(arguments, ensure_ascii=False, allow_nan=False))
    except (ValueError, RecursionError):
        return None


class Gemma4ToolParser(BaseToolParser):
    NAME = "gemma4"

    def parse_completion(self, text, tools=None):
        return self.parse(text, tools)

    def parse(self, text, tools=None):
        return self.parse_token_ids(self.tokenizer.encode(text, add_special_tokens=False), tools)

    async def extract_completion(self, token_ids, tools=None, *, completion_text=None, stop_strings=(),
                                 stop_skip_special_tokens=False, reasoning_prefilled=False):
        return await asyncio.to_thread(self.decode_completion, token_ids, stop_strings,
                                       stop_skip_special_tokens, reasoning_prefilled)

    def parse_token_ids(self, token_ids, tools=None):
        result = self.decode_completion(token_ids)
        return result.content, result.tool_calls

    def decode_completion(self, token_ids, stop_strings=(), stop_skip_special_tokens=False, reasoning_prefilled=False):
        tok = self.tokenizer
        ids, stop = _split_at_stop(token_ids)
        response_header = stop == _RESPONSE_START
        tail = ""
        if stop_strings:
            text = tok.decode(token_ids, skip_special_tokens=stop_skip_special_tokens)
            visible = stop_text(text, stop_strings)
            if len(visible) < len(text):
                before, _, fragment, _ = stop_boundary(
                    token_ids, tok, text, len(visible), stop_skip_special_tokens, special_token_ids(tok),
                )
                if before <= len(ids):
                    ids, tail = token_ids[:before], fragment
                    response_header = False

        content, reasoning, calls = [], [], []
        for kind, body in _token_sections(ids, tok, reasoning_prefilled, tail):
            if kind == _CHANNEL_START:
                if body:
                    reasoning.append(body)
                continue
            # A closed model turn cannot accept results. Keep the call as text.
            if kind == _CALL_START and stop not in _TURN_ENDS:
                call = _parse_call(body.removeprefix("<|tool_call>").removesuffix("<tool_call|>"))
                if call:
                    calls.append(call)
                    continue
            content.append(body)
        text = "".join(content).strip()
        if response_header and not text and not calls:
            # Preserve a bare malformed action so text clients can echo this turn.
            text = tok.decode([_RESPONSE_START])
        return DecodedCompletion(text, "\n\n".join(reasoning) or None, calls)


class Gemma4(ModelProfile):
    reasoning_efforts = ("off", "high")
    default_reasoning_effort = "off"
    generation_prompt = _MODEL
    generation_prompt_off = _MODEL + _THOUGHT + "<channel|>"
    assistant_turn_end = "<turn|>\n"
    stop_token_ids = _STOPS
    prepare_delta_messages = staticmethod(prepare_delta_messages)
    render_prompt = staticmethod(render_prompt)
    render_dependencies = (gemma4_schema, gemma4_schema.reference_target, _template_messages, _resolve_results, tool_call_ids)
    tool_call_parser = Gemma4ToolParser
    reasoning = Gemma4Reasoning()
