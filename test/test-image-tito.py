"""Offline Qwen3.5 image trajectory across HTTP, retry, collection and replay."""
import asyncio
import base64
import httpx
import io
import json
import numpy as np
import tempfile
from copy import deepcopy
from proxyserver.engines import EngineError
from proxyserver.images import END, PAD, START, expand_images
from proxyserver.rollout_sglang import _sglang_generate
from proxyserver.rollout_vllm import VLLMRolloutProvider
from proxyserver.service import LLMProxyServer, make_completion_handler
from proxyserver.token_stream import TokenStreamError
from proxyserver.training import record_to_streams
from unittest.mock import patch


def collect(record):
    return record_to_streams(record, roles={"agent": "agent"})


URL = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
PART = {"type": "image_url", "image_url": {"url": URL}}
USER = {"role": "user", "content": [{"type": "text", "text": "what?"}, PART]}
ACTION = [479, 3770]  # decode and re-encode would merge these into a single token.


async def main():
    calls = []

    def router(request):
        body = json.loads(request.content)
        assert body["return_token_ids"] is True
        parts = body["content_parts"]
        assert all(p["type"] == "image_url" and p["url"].startswith("data:image/png;base64,") for p in parts)
        ids, ranges = [], []
        for token in body["token_ids"]:
            if token == PAD:
                ranges.append({"offset": len(ids), "length": 64})
                ids.extend([PAD] * 64)
            else:
                ids.append(token)
        assert len(parts) == len(ranges)
        calls.append(ids)
        routes = io.BytesIO()
        start = body["sampling_params"]["routed_experts_prompt_start"]
        np.save(routes, np.zeros((len(ids) + 1 - start, 2, 2), dtype=np.int32))
        assert body["sampling_params"]["max_tokens"] == 1024 - len(ids)
        choice = {"token_ids": ACTION, "finish_reason": "stop",
                  "routed_experts": base64.b64encode(routes.getvalue()).decode(),
                  "logprobs": {"content": [{"token_id": t, "logprob": -0.5} for t in ACTION]}}
        if len(calls) == 1:
            ids = ids[:-1]
        elif len(calls) == 2:
            ranges[0]["offset"] += 1
        return httpx.Response(200, json={"choices": [choice], "weight_version": 1,
                                         "prompt_token_ids": ids, "mm_placeholders": {"image": ranges}})

    provider = VLLMRolloutProvider("http://router", context_length=1024, return_routed_experts=True)
    await provider.aclose()
    provider._http = httpx.AsyncClient(base_url="http://router", transport=httpx.MockTransport(router))
    with tempfile.TemporaryDirectory() as root:
        proxy = LLMProxyServer(api_key="test", completion_handler=make_completion_handler(provider),
                               on_session_deleted=provider.release_session, session_dir=root, error_log_dir=root,
                               get_routed_experts_config=provider.get_routed_experts_config)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://proxy") as client:
            async def send(messages, segment=0, model="Qwen3.5-9B"):
                return await client.post("/v1/chat/completions", headers={"Authorization": "Bearer test|trial|agent"},
                                         json={"model": model, "messages": messages, "max_tokens": 2048,
                                               "rollout": {"segment_index": segment}})

            for bad in ("https://example.org/x.png", "data:image/png;base64,iVBO!"):
                assert (await send([{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": bad}}]}])).status_code == 400
            ambiguous = deepcopy(USER)
            ambiguous["content"][0]["text"] = "<|vision_start|><|image_pad|><|vision_end|>"
            assert (await send([ambiguous])).status_code == 400
            literal = {"role": "user", "content": "<|image_pad|>"}
            assert (await send([literal])).status_code == 400
            streams = provider.models.resolve("Qwen3.5-9B").token_streams
            opening = [{"role": "user", "content": "hello"}]
            with patch.object(provider, "_call_engine", return_value=([PAD], [-0.5], "stop", {})):
                try:
                    await provider.generate(opening, "sampled", model="Qwen3.5-9B")
                except EngineError as exc:
                    assert "visual token" in str(exc)
                else:
                    raise AssertionError("engine returned an unbound placeholder")
            prompt, _ = streams.prepare_prompt("text", opening)
            try:
                streams.commit("text", opening, prompt, [PAD])
            except TokenStreamError:
                pass
            else:
                raise AssertionError("sampled placeholder accepted")
            streams.commit("text", opening, prompt, ACTION)
            try:
                streams.prepare_prompt("text", [*opening, {"role": "assistant", "content": "ok"}, literal])
            except TokenStreamError as exc:
                assert "visual token" in str(exc)
            else:
                raise AssertionError("unbound placeholder accepted in continuation")
            assert not calls
            for _ in range(2):
                failed = await send([USER])
                assert failed.status_code == 500, failed.text
                assert not (await client.get("/sessions/trial")).json()["turns"]
            response = await send([USER])
            assert response.status_code == 200, response.text
            assert (await send([USER])).status_code == 200 and len(calls) == 3
            echo = {"role": "assistant", "content": "different assistant echo"}
            tool = {"role": "tool", "content": [PART, {"type": "text", "text": "again"}]}
            history = [USER, echo, tool]
            edited = deepcopy(history)
            edited[0]["content"][0]["text"] = "changed"
            assert (await send(edited)).status_code == 400
            edited = deepcopy(history)
            edited[0]["content"][1]["image_url"]["url"] = expand_images([START, PAD, END], [URL], 0)[1][0].url
            assert (await send(edited)).status_code == 400
            response = await send(history)
            assert response.status_code == 200, response.text
            assert calls[-1][:len(calls[-2]) + 2] == calls[-2] + ACTION
            assert calls[-1].count(PAD) == 128
            assert (await send([USER], segment=1)).status_code == 200
            assert calls[-1].count(PAD) == 64
            record = (await client.get("/sessions/trial")).json()
            assert [len(t["image_spans"]) for t in record["turns"]] == [1, 1, 1]
            first, second = collect(record)
            assert first.tokenizer_profile == second.tokenizer_profile == "qwen3_5"
            assert len(first.image_spans) == 2 and len(second.image_spans) == 1
            assert first.tokens == calls[3] + ACTION and sum(first.loss_mask) == 4
            assert first.routed_experts["rows"] == len(first.tokens) - 1
            assert first.image_spans[1]["offset"] == calls[3].index(PAD, len(calls[2]))
            assert first.image_spans[0]["url"] == URL
            first.image_spans[0]["grid_thw"][1] = 999
            assert record["turns"][0]["image_spans"][0]["grid_thw"] == [1, 16, 16]
            stripped = deepcopy(record)
            del stripped["turns"][0]["image_spans"], stripped["turns"][0]["request_messages"]
            try:
                collect(stripped)
            except ValueError as exc:
                assert "placeholder" in str(exc)
            else:
                raise AssertionError("accepted an image without metadata")
            for field, bad in (("offset", 1), ("image_id", "x"), ("length", 65), ("grid_thw", [1, 1, 1])):
                tampered = deepcopy(record)
                tampered["turns"][0]["image_spans"][0][field] = bad
                try:
                    collect(tampered)
                except ValueError:
                    pass
                else:
                    raise AssertionError(field)
    await provider.aclose()

    # Gemma renders these two ordinary Unicode characters as the numeric
    # Qwen vision-start and image-pad IDs. Collection must preserve them.
    gemma = provider.models.resolve("Gemma-4-31B-it")
    messages = [{"role": "user", "content": "ῥᏲ"}]
    prompt, _ = gemma.token_streams.prepare_prompt("gemma", messages)
    assert prompt[prompt.index(START) + 1] == PAD
    turn = dict(agent_id="agent", segment_index=0, request_messages=messages,
                prompt_token_ids=prompt, completion_token_ids=ACTION,
                completion_logprobs=[-0.5, -0.5], tokenizer_profile=gemma.profile)
    text_record = dict(session_id="gemma", turns=[turn])
    stream, = collect(text_record)
    assert stream.tokenizer_profile == gemma.profile and stream.tokens == prompt + ACTION
    qwen = dict(record["turns"][0], agent_id="observer")
    mixed = dict(session_id="mixed", turns=[qwen, turn])
    vision, text = record_to_streams(mixed, roles={"observer": "observer", "agent": "agent"})
    assert vision.tokenizer_profile == "qwen3_5" and vision.image_spans
    assert text.tokenizer_profile == gemma.profile and text.tokens == prompt + ACTION
    try:
        collect(dict(session_id="changed", turns=[dict(qwen, agent_id="agent"), turn]))
    except ValueError as exc:
        assert "profile changed" in str(exc)
    else:
        raise AssertionError("accepted a tokenizer change within one stream")

    del turn["tokenizer_profile"]
    legacy, = collect(text_record)
    assert legacy.tokens == stream.tokens
    turn["prompt_token_ids"] = [START, PAD, PAD, END]
    try:
        collect(text_record)
    except ValueError as exc:
        assert "placeholder" in str(exc)
    else:
        raise AssertionError("legacy image run accepted without metadata")

    # A wire PNG must survive the same resize policy on a second pass.
    from PIL import Image

    for size, grid in [((6600, 34), [1, 2, 400]), ((34, 6600), [1, 400, 2]), ((6600, 64), [1, 4, 412])]:
        buf = io.BytesIO()
        Image.new("RGB", size).save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        original, (prepared,) = expand_images([START, PAD, END], [url], 0)
        replay, (again,) = expand_images([START, PAD, END], [prepared.url], 0)
        assert original == replay and prepared.metadata["grid_thw"] == again.metadata["grid_thw"] == grid
        assert prepared.metadata["pixel_sha256"] == again.metadata["pixel_sha256"]

    ids, images = expand_images([START, PAD, END, *ACTION], [URL], 0)

    def sglang(request):
        body = json.loads(request.content)
        assert body["input_ids"][:4] == [START, PAD, END, ACTION[0]]
        assert body["return_prompt_token_ids"] and len(body["image_data"]) == 1
        return httpx.Response(200, json={"prompt_token_ids": ids, "output_ids": [17],
                                         "meta_info": {"output_token_logprobs": [[-0.2, 17]]}})

    async with httpx.AsyncClient(base_url="http://engine", transport=httpx.MockTransport(sglang)) as engine:
        result = await _sglang_generate(engine, ids, {"logprobs": True}, "test", images=images)
        assert result[:2] == ([17], [-0.2])
        try:
            await _sglang_generate(engine, ids[:-1] + [42], {}, "test", images=images)
        except EngineError:
            pass
        else:
            raise AssertionError("SGLang drift accepted")
    print("Image TITO HTTP, recording, masks, routing and replay passed")


if __name__ == "__main__":
    asyncio.run(main())
