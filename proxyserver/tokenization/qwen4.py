"""Qwen4's native text protocol. Only control IDs delimit reasoning and calls."""

import asyncio
import codecs
import json
import re
from ..token_stream import TokenStreamError, tool_call_ids
from .base import ModelProfile
from .Qwen4.encoding_qwen4 import Qwen4ChatEncoder
from .stops import stop_text
from .tool_parser import DecodedCompletion, Qwen3CoderToolParser, ToolCall, _parameter_schemas

# A literal spelling in user text, tool output, or generated code is ordinary BPE.
_THINK_START, _THINK_END = 248068, 248069
_CALL_START, _CALL_END = 248058, 248059
_ENDINGS = (248046, 248044)


def _validate_results(messages, start, calls):
    """Qwen4 renders results positionally, without names or association IDs."""
    if not calls:
        return
    parallel = len(calls) > 1
    pending = set(tool_call_ids(calls, required=parallel))
    for i in range(start, len(messages)):
        message = messages[i]
        if message["role"] == "assistant":
            break
        if message["role"] != "tool":
            if parallel and pending:
                break
            continue
        key = message.get("tool_call_id", message.get("id"))
        if not parallel and key is None and pending:
            pending.pop()
        elif isinstance(key, str) and key in pending:
            pending.remove(key)
        elif parallel:
            raise TokenStreamError("Qwen4 parallel tool results must identify distinct preceding calls")
        else:
            raise TokenStreamError("Qwen4 expects at most one result matching the preceding tool call")
    if parallel and pending:
        raise TokenStreamError("Qwen4 requires a tool result for every parallel call in the same request")


def prepare_delta_messages(messages: list[dict], assistant: dict) -> list[dict]:
    """Match the native encoder's parallel result order using the served calls."""
    _validate_results(messages, 0, assistant.get("tool_calls") or [])
    return Qwen4ChatEncoder._reorder_tool_results([assistant, *messages])[1:]


def _cut_at_stop(tokenizer, token_ids: list[int], visible: str, skip_special_tokens: bool) -> tuple[list[int], str]:
    """Keep full control IDs and a literal fragment if the stop splits a token."""
    # Mirror Qwen4Tokenizer's HF decode view, including split UTF-8 code points.
    # A prefix ending mid-character cannot be decoded independently.
    skipped = set(tokenizer.all_special_ids) if skip_special_tokens else set()
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    chars = boundary = boundary_chars = 0
    for i, token in enumerate(token_ids):
        if token not in skipped:
            chars += len(decoder.decode(tokenizer.model.decode_single_token_bytes(token)))
        if chars > len(visible):
            break
        if not decoder.getstate()[0]:
            boundary, boundary_chars = i + 1, chars
    return token_ids[:boundary], visible[boundary_chars:]


def _sections(markers, prefix, prefilled=True):
    """Yield separate reasoning and visible spans so calls cannot cross a thought."""
    start = 0
    depth = int(prefilled)
    for i, end, opening in markers:
        if prefilled:
            prefilled = False
            if opening and not prefix(i).strip():
                # A repeated prompt opener still takes just one closing token.
                start = end
                continue
        if opening:
            if not depth:
                yield False, start, i
                start = end
            depth += 1
        elif depth:
            depth -= 1
            if not depth:
                yield True, start, i
                start = end
    yield bool(depth), start, None


def _token_sections(token_ids, tokenizer, prefilled=True):
    markers = ((i, i + 1, token == _THINK_START) for i, token in enumerate(token_ids)
               if token in (_THINK_START, _THINK_END))
    return _sections(markers, lambda i: tokenizer.decode(token_ids[:i]), prefilled)


def _text_sections(text):
    markers = ((m.start(), m.end(), m[0] == "<think>") for m in re.finditer(r"</?think>", text))
    return _sections(markers, lambda i: text[:i])


class Qwen4Reasoning:
    """Default generations start inside the prompt's open think block."""

    def extract(self, text: str) -> str | None:
        parts = (text[start:end].strip() for thinking, start, end in _text_sections(text) if thinking)
        return "\n\n".join(filter(None, parts)) or None

    def strip(self, text: str) -> str:
        return "".join(text[start:end] for thinking, start, end in _text_sections(text) if not thinking)

    def extract_tokens(self, token_ids, tokenizer) -> str | None:
        parts = (tokenizer.decode(token_ids[start:end], skip_special_tokens=True).strip()
                 for thinking, start, end in _token_sections(token_ids, tokenizer) if thinking)
        return "\n\n".join(filter(None, parts)) or None


class Qwen4ToolParser(Qwen3CoderToolParser):
    """Use the Qwen XML argument dialect inside ID-delimited calls only."""

    NAME = "qwen4"

    def parse_completion(self, text, tools=None):
        return self.parse_token_ids(self.tokenizer.encode(text, add_special_tokens=False), tools)

    def _param_schemas(self, tools):
        return _parameter_schemas(tools, resolve_refs=True)

    def _parse_block(self, block, param_schemas):
        """Parse one function per control-ID pair. Inline tags are argument data."""
        lines = block.split("\n")
        header = re.fullmatch(r"<function=([^<>\r\n]+)>\r?", lines[0])
        if not header or lines[-1] != "</function>":
            return None
        name = header[1].strip()
        if not name:
            return None
        declared = param_schemas.get(name, {})
        arguments = {}
        key = None
        for i in range(1, len(lines) - 1):
            line = lines[i].removesuffix("\r")
            if key is None:
                opening = re.fullmatch(r"<parameter=([^<>\r\n]+)>", line)
                if not opening:
                    return None
                key = opening[1].strip()
                if not key or key in arguments:
                    return None
                start = i + 1
            elif line == "</parameter>":
                if i == start:
                    return None
                # Only the final newline frames the value. Keep interior CRLFs.
                value = "\n".join(lines[start:i]).removesuffix("\r")
                try:
                    arguments[key] = self._coerce(value, declared.get(key))
                except RecursionError:
                    return None
                key = None
            elif re.fullmatch(r"<parameter=[^<>\r\n]+>", line):
                # A second parameter is ambiguous. Function tags inside a value
                # are data because the enclosing function ends on the last line.
                return None
        if key is not None:
            return None
        try:
            encoded = json.dumps(arguments, ensure_ascii=False, allow_nan=False)
            # JSON escapes can decode to lone surrogates that the recorder cannot store.
            encoded.encode("utf-8")
        except (ValueError, RecursionError):
            return None
        return [ToolCall(name=name, arguments=encoded)]

    async def extract_completion(self, token_ids, tools=None, *, completion_text=None,
                                 stop_strings=(), stop_skip_special_tokens=False, reasoning_off=False):
        return await asyncio.to_thread(self.decode_completion, token_ids, tools,
                                       stop_strings, stop_skip_special_tokens, reasoning_off)

    def parse_token_ids(self, token_ids, tools=None):
        decoded = self.decode_completion(token_ids, tools)
        return decoded.content, decoded.tool_calls

    def decode_completion(self, token_ids, tools=None, stop_strings=(),
                          stop_skip_special_tokens=False, reasoning_off=False):
        tok = self.tokenizer
        tail = ""
        if stop_strings:
            text = tok.decode(token_ids, skip_special_tokens=stop_skip_special_tokens)
            visible = stop_text(text, stop_strings)
            if len(visible) < len(text):
                token_ids, tail = _cut_at_stop(tok, token_ids, visible, stop_skip_special_tokens)

        for i, token in enumerate(token_ids):
            if token in _ENDINGS:
                token_ids, tail = token_ids[:i], ""
                break

        content, reasoning, calls = [], [], []
        schemas = self._param_schemas(tools)
        call_depth = 0
        for thinking, start, end in _token_sections(token_ids, tok, not reasoning_off):
            ids = token_ids[start:end]
            fragment = tail if end is None else ""
            if thinking:
                thought = (tok.decode(ids, skip_special_tokens=end is not None) + fragment).strip()
                if thought:
                    reasoning.append(thought)
            else:
                call_depth = self._parse_visible(ids, schemas, content, calls, call_depth)
                content.append(fragment)
        return DecodedCompletion("".join(content).strip(), "\n\n".join(reasoning) or None, calls)

    def _parse_visible(self, token_ids, schemas, content, calls, depth):
        tok = self.tokenizer
        start = 0
        # An interrupted call remains open for nesting but cannot be dispatched.
        opener = None
        for i in range(start, len(token_ids)):
            if token_ids[i] == _CALL_START:
                if opener is not None:
                    # Recover an abandoned opener only before any function or
                    # parameter markup. Otherwise keep the entire nest as text.
                    prefix = tok.decode(token_ids[opener + 1:i])
                    if "<function=" not in prefix and "<parameter=" not in prefix:
                        opener = i
                        continue
                depth += 1
                opener = i if depth == 1 else None
            elif token_ids[i] == _CALL_END and depth:
                depth -= 1
                if opener is None:
                    continue
                parsed = self._parse_block(tok.decode(token_ids[opener + 1:i]).strip(), schemas)
                if parsed:
                    content.append(tok.decode(token_ids[start:opener]))
                    calls.extend(parsed)
                    start = i + 1
                opener = None
        content.append(tok.decode(token_ids[start:]))
        return depth


class Qwen4(ModelProfile):
    name = "qwen4"
    tokenizer_dir = "Qwen4"
    reasoning_efforts = ("off", "low", "high", "xhigh")
    default_reasoning_effort = "high"
    generation_prompt = "<|im_start|>assistant\n<think>"
    generation_prompt_off = generation_prompt + "</think>"
    assistant_turn_end = "<|im_end|>\n"
    prepare_delta_messages = staticmethod(prepare_delta_messages)
    render_dependencies = (_validate_results, tool_call_ids)
    tool_call_parser = Qwen4ToolParser
    reasoning = Qwen4Reasoning()

    @staticmethod
    def validate_retained_assistant(messages, index):
        message = messages[index]
        _validate_results(messages, index + 1, message.get("tool_calls") or [])
        field = "reasoning_content" if "reasoning_content" in message else "reasoning"
        parts = message.get(field)
        if isinstance(parts, list):
            for i, part in enumerate(parts):
                if (isinstance(part, dict) and part.get("type") in (None, "text")
                        and not isinstance(part.get("text", ""), str)):
                    raise TokenStreamError(f"messages[{index}].{field}[{i}].text must be a string")


PROFILE = Qwen4()
