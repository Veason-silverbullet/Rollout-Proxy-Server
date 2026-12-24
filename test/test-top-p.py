"""Offline top-p capture through both native HTTP protocols and both clients."""

import base64
import httpx
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from offline_common import FakeTokenizer
from proxyserver.client import AsyncProxyClient, synchronize_proxy
from proxyserver.rollout_provider import DirectRolloutProvider, SGLangRolloutProvider, VLLMRolloutProvider
from proxyserver.service import LLMProxyServer, make_completion_handler
from proxyserver.training import record_to_streams

SAMPLING = {"top_p": 0.95, "top_k": -1, "min_p": 0}
LP = math.log(0.5)


def encode(fmt, *values):
    return base64.b64encode(struct.pack("<" + fmt, *values)).decode("ascii")


class CaptureTests(unittest.IsolatedAsyncioTestCase):
    def test_sync_echo(self):
        def upstream(request):
            assert request.url.params["top_p_capture"] == "ids"
            return httpx.Response(200, json=response)

        response = {"runtime": SAMPLING, "effective": SAMPLING}
        with httpx.Client(transport=httpx.MockTransport(upstream)) as http, patch.object(httpx, "put", http.put):
            with self.assertRaisesRegex(ValueError, "capture mode"):
                synchronize_proxy("http://proxy", api_key="key", sampling=SAMPLING, top_p_capture="ids")
            response["top_p_capture"] = "ids"
            synchronize_proxy("http://proxy", api_key="key", sampling=SAMPLING, top_p_capture="ids")

    async def test_controls(self):
        direct = DirectRolloutProvider("http://engine")
        self.addAsyncCleanup(direct.aclose)
        with self.assertRaisesRegex(ValueError, "native generate"):
            direct.set_runtime_sampling_overrides(SAMPLING, top_p_capture="ids")
        provider = SGLangRolloutProvider("http://engine", context_length=4096)
        self.addAsyncCleanup(provider.aclose)
        before = provider.set_runtime_sampling_overrides(SAMPLING, top_p_capture="ids")
        for bad in ({"top_p": 1}, {"top_k": 20}, {"min_p": 0.1}):
            with self.assertRaisesRegex(ValueError, "Top-p capture"):
                provider.set_runtime_sampling_overrides(SAMPLING | bad, top_p_capture="logprobs")
            self.assertEqual(provider.get_sampling_overrides(), before)
        self.assertNotIn("top_p_capture", provider.set_runtime_sampling_overrides(SAMPLING))

    async def test_capture(self):
        for cls in (SGLangRolloutProvider, VLLMRolloutProvider):
            with tempfile.TemporaryDirectory() as directory:
                await self.exercise(cls, Path(directory))

    async def exercise(self, cls, directory):
        ids = encode("3i", 900, 333, 901)
        offsets = encode("3i", 0, 2, 3)
        probs = encode("3f", LP, LP, 0)

        def upstream(request):
            params = json.loads(request.content)["sampling_params"]
            self.assertEqual(params["top_p"], 0.95)
            if cls is SGLangRolloutProvider:
                custom = params["custom_params"]
                self.assertTrue(custom["return_top_p_token_ids"])
                self.assertEqual(custom.get("return_top_p_log_probs", False), mode == "logprobs")
                meta = {"finish_reason": {"type": "stop"}, "output_token_logprobs": [[LP, 900], [0, 901]]}
                if mode != "missing":
                    meta.update(top_p_token_ids=ids, top_p_token_offsets=offsets, top_p_log_probs=probs)
                return httpx.Response(200, json={"output_ids": [900, 901], "meta_info": meta})
            rows = [{"token_id": 900, "logprob": LP}, {"token_id": 901, "logprob": 0}]
            choice = {"token_ids": [900, 901], "logprobs": {"content": rows}, "finish_reason": "stop"}
            if mode != "missing":
                choice.update(sampling_mask=[[900, 333], [901]], sampling_mask_logprobs=[[LP, LP], [0]])
            return httpx.Response(200, json={"choices": [choice]})

        provider = cls("http://engine", context_length=4096, tokenizer_loader=lambda path: FakeTokenizer())
        await provider._http.aclose()
        provider._http = httpx.AsyncClient(base_url="http://engine", transport=httpx.MockTransport(upstream))
        self.addAsyncCleanup(provider.aclose)
        server = LLMProxyServer(
            api_key="key", session_dir=directory, error_log_dir=directory, save_rollout_logprobs=False,
            completion_handler=make_completion_handler(provider), on_session_deleted=provider.release_session,
            set_sampling_overrides=provider.set_runtime_sampling_overrides,
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(server.app), base_url="http://proxy") as http:
            proxy = AsyncProxyClient("http://proxy", "key", http_client=http)
            await proxy.bind_instance()
            for mode in ("ids", "logprobs", "missing"):
                await proxy.synchronize(sampling=SAMPLING, top_p_capture="ids" if mode == "missing" else mode)
                response = await http.post(
                    "/v1/chat/completions", headers={"Authorization": "Bearer " + proxy.agent_key(mode)},
                    json={"model": "Qwen3.5-9B", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
                )
                if mode == "missing":
                    self.assertEqual(response.status_code, 500)
                    self.assertFalse((await proxy.collect(mode))["turns"])
                    continue
                self.assertEqual(response.status_code, 200, response.text)
                self.assertNotIn("top_p_support", response.text)
                await proxy.finalize(mode)
                record = await proxy.collect(mode)
                stream, = record_to_streams(record, roles={"agent": "agent"})
                disk = json.loads((server.session_store.run_dir / f"{mode}.json").read_text())["turns"][0]
                expected = {"ids": ids, "offsets": offsets}
                self.assertNotIn("completion_logprobs", disk)
                self.assertEqual(disk["top_p_support"], expected)
                if mode == "logprobs":
                    expected["logprobs"] = probs
                self.assertEqual(stream.completions[0].top_p_support, expected)
                await proxy.close(mode)


if __name__ == "__main__":
    unittest.main()
