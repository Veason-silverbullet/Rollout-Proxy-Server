"""Offline test of the training-side sampling-override layers.

The sampling precedence contract, highest to lowest:

    runtime overrides (PUT /sampling_overrides)
    > config sampling_overrides
    > request-provided params
    > the model's bundled generation_config.json

Drives the real provider stack (fake tokenizer, scripted engine) and the
real proxy HTTP surface, and pins:

1. **Config parsing** — ``sampling_overrides`` accepts distribution keys
   only; ``max_tokens``/``stop``, non-mappings and non-numeric values are
   refused at load time with the config path in the error.
2. **Layering** — each layer beats the ones below it in the params the
   engine actually receives; ``max_tokens`` stays request-owned even with
   overrides active; an empty runtime push falls back to the config layer.
3. **Endpoints** — ``GET /sampling_overrides`` is open and reports
   ``{config, runtime, effective}``; ``PUT`` requires the **bare** real API
   key (the keyed per-session form agents hold is refused), rejects
   disallowed keys with 400, and both endpoints answer 501 when provider
   callbacks are not supplied.
4. **End to end** — a PUT over HTTP changes the sampling params of the next
   completion served through the proxy.

Run:
    python test/test-sampling-overrides.py
"""

from __future__ import annotations
import asyncio
import httpx
import json
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from offline_common import FakeTokenizer, check, load_yaml_config
from proxyserver.client import AsyncProxyClient
from proxyserver.model_registry import MIN_TEMPERATURE
from proxyserver.rollout_provider import BaseRolloutProvider
from proxyserver.service import LLMProxyServer, make_completion_handler
from proxyserver.validation import validate_session_record

# Any model in tokenization/mapping.json; the tokenizer itself is faked but
# the bundled generation_config.json of its profile is real (Qwen3.5:
# temperature=1.0, top_p=0.95, top_k=20 — the bottom layer of the tests).
MODEL = "Qwen3.5-9B"
PROXY_API_KEY = "sampling-overrides-test-key"
DELIMITER = "|"


class SamplingProvider(BaseRolloutProvider):
    """Real generate flow over a scripted engine, recording sampling params."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(tokenizer_loader=lambda path: FakeTokenizer(), **kwargs)
        self.seen: list[dict[str, Any]] = []

    async def _call_engine(self, prompt_ids, sampling_params, session_id):
        self.seen.append(dict(sampling_params))
        tokens = [900, 901, 902]
        return tokens, [-0.1] * len(tokens), "stop", {"weight_version": "7"}


async def one_turn(provider: SamplingProvider, session_id: str, **request_params: Any) -> dict[str, Any]:
    """One first-turn generate; returns the sampling params the engine saw."""
    await provider.generate(
        messages=[{"role": "user", "content": "hi"}],
        session_id=session_id,
        model=MODEL,
        max_tokens=8,
        **request_params,
    )
    return provider.seen[-1]


# ---------------------------------------------------------------------------
# 1. Config parsing
# ---------------------------------------------------------------------------

BASE_YAML = "inference_engine: sglang\ntransport_mode: sglang_generate\n"


def test_config_parsing() -> None:
    cfg = load_yaml_config(BASE_YAML + "sampling_overrides:\n  temperature: 1.0\n  top_p: 1.0\n")
    check("config: valid overrides parse", cfg.sampling_overrides == {"temperature": 1.0, "top_p": 1.0})

    cfg = load_yaml_config(BASE_YAML)
    check("config: absent overrides stay None", cfg.sampling_overrides is None)

    # The removed sampling_defaults field is refused, not ignored: unknown
    # keys are normally skipped, and a stale config would otherwise change
    # sampling behavior silently.
    try:
        load_yaml_config(BASE_YAML + "sampling_defaults:\n  presence_penalty: 1.2\n")
    except ValueError as e:
        check("config: removed sampling_defaults key refused loudly", "has been removed" in str(e))
    else:
        raise AssertionError("FAIL: config accepted the removed sampling_defaults key")

    for label, body in [
        ("non-mapping", "sampling_overrides: 1.0\n"),
        ("max_tokens", "sampling_overrides:\n  max_tokens: 64\n"),
        ("stop", "sampling_overrides:\n  stop: ['x']\n"),
        ("non-numeric value", "sampling_overrides:\n  temperature: warm\n"),
    ]:
        try:
            load_yaml_config(BASE_YAML + body)
        except ValueError as e:
            check(f"config: {label} refused, error names the file", "sampling_overrides" in str(e))
        else:
            raise AssertionError(f"FAIL: config accepted {label}")


# ---------------------------------------------------------------------------
# 2. Layering
# ---------------------------------------------------------------------------


async def test_layering() -> None:
    # Bottom layer: the bundled generation_config.json fills request-omitted
    # params.  Its top_p (0.95 for Qwen3.5) is the value everything above
    # must beat.
    provider = SamplingProvider()
    params = await one_turn(provider, "gen-config")
    baseline_top_p = params["top_p"]
    check("gen_config fills omitted params", baseline_top_p is not None and baseline_top_p != 0.5)

    # Request beats gen_config.
    params = await one_turn(provider, "request", top_p=0.5)
    check("request > generation_config", params["top_p"] == 0.5)

    # Config sampling_overrides beat the request.
    provider = SamplingProvider(sampling_overrides={"top_p": 1.0})
    params = await one_turn(provider, "config-override", top_p=0.5)
    check("config sampling_overrides > request", params["top_p"] == 1.0)
    check("override leaves unrelated keys to lower layers", params["temperature"] is not None)

    # Runtime push beats the config layer; an empty push falls back to it.
    state = provider.set_runtime_sampling_overrides({"top_p": 0.7})
    check("set returns the layers", state["runtime"] == {"top_p": 0.7} and state["config"] == {"top_p": 1.0})
    check("effective = runtime over config", state["effective"] == {"top_p": 0.7})
    params = await one_turn(provider, "runtime-override", top_p=0.5)
    check("runtime > config sampling_overrides", params["top_p"] == 0.7)
    provider.set_runtime_sampling_overrides({})
    params = await one_turn(provider, "runtime-cleared", top_p=0.5)
    check("cleared runtime falls back to config layer", params["top_p"] == 1.0)

    # max_tokens stays request-owned whatever the override layers hold.
    check("max_tokens stays request-owned", params["max_tokens"] == 8)

    # The RL policy must neutralize every request-controlled distribution knob,
    # including zero-valued overrides. Conflicting YAML defaults must lose too.
    requested = {
        "temperature": 0.7, "top_p": 0.9, "top_k": 20, "min_p": 0.1,
        "repetition_penalty": 1.2, "presence_penalty": 0.5, "frequency_penalty": 0.5,
    }
    neutral = {
        "temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0,
        "repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
    }
    provider = SamplingProvider(sampling_overrides=requested)
    provider.set_runtime_sampling_overrides(neutral)
    params = await one_turn(provider, "neutral-rl-policy", stop=["END"], **requested)
    check("all neutral RL overrides beat config and request", all(params[k] == v for k, v in neutral.items()))
    check("neutral RL policy preserves token limits and stops", params["max_tokens"] == 8 and params["stop"] == ["END"])

    # The setter enforces the same contract as the config.
    for label, bad in [("max_tokens", {"max_tokens": 64}), ("non-numeric", {"temperature": "warm"}), ("non-mapping", [1.0])]:
        try:
            provider.set_runtime_sampling_overrides(bad)  # type: ignore[arg-type]
        except ValueError:
            check(f"runtime setter refuses {label}", True)
        else:
            raise AssertionError(f"FAIL: runtime setter accepted {label}")

    # A disallowed config layer fails at construction, not at request time.
    try:
        SamplingProvider(sampling_overrides={"max_tokens": 64})
    except ValueError:
        check("constructor refuses disallowed config overrides", True)
    else:
        raise AssertionError("FAIL: constructor accepted max_tokens override")


async def test_temperature_floor() -> None:
    cases = [
        # request, config, runtime, bundled default, expected
        (0, {}, {}, 1.0, MIN_TEMPERATURE),
        (1e-12, {}, {}, 1.0, MIN_TEMPERATURE),
        (0.009, {}, {}, 1.0, MIN_TEMPERATURE),
        (MIN_TEMPERATURE, {}, {}, 1.0, MIN_TEMPERATURE),
        (0.7, {}, {}, 1.0, 0.7),
        (None, {}, {}, 0.0, MIN_TEMPERATURE),
        (None, {}, {}, 1e-6, MIN_TEMPERATURE),
        (None, {}, {}, None, 1.0),
        (0.8, {"temperature": 0}, {}, 1.0, MIN_TEMPERATURE),
        (0, {"temperature": 0.8}, {}, 1.0, 0.8),
        (0.8, {"temperature": 0.7}, {"temperature": 0}, 1.0, MIN_TEMPERATURE),
        (0, {"temperature": 0}, {"temperature": 0.8}, 1.0, 0.8),
    ]
    for request, config, runtime, default, expected in cases:
        provider = SamplingProvider(sampling_overrides=config)
        defaults = provider.models.resolve(MODEL).sampling_defaults
        if default is None:
            defaults.pop("temperature", None)
        else:
            defaults["temperature"] = default
        state = provider.set_runtime_sampling_overrides(runtime)
        assert state["config"] == config and state["runtime"] == runtime
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            await one_turn(provider, "floor", temperature=request)
        supplied = runtime.get("temperature", config.get("temperature", request if request is not None else default))
        assert len(caught) == int(supplied is not None and supplied < MIN_TEMPERATURE)
        if caught:
            assert "normalizing to 0.01" in str(caught[0].message)
        assert provider.seen[-1]["temperature"] == expected
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            retry = await provider.generate([{"role": "user", "content": "hi"}], "floor", model=MODEL)
        assert not caught
        assert retry[-1]["sampling_params"]["temperature"] == expected
        assert len(provider.seen) == 1
    check("temperature floor follows precedence, covers all input layers, and is cached with sampling metadata", True)


async def test_temperature_floor_recording() -> None:
    cfg = load_yaml_config(BASE_YAML + "sampling_overrides:\n  temperature: 0\n")
    provider = SamplingProvider(sampling_overrides=cfg.sampling_overrides)
    with tempfile.TemporaryDirectory() as directory:
        proxy = training_proxy(provider, session_dir=directory)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(proxy.app)) as http:
            async with AsyncProxyClient("http://proxy", PROXY_API_KEY, http_client=http) as collector:
                assert provider.get_sampling_overrides() == {
                    "config": {"temperature": 0}, "runtime": {},
                    "effective": {"temperature": MIN_TEMPERATURE},
                }
                settings = await collector.synchronize(sampling={"temperature": 1e-6})
                assert settings["sampling_overrides"]["runtime"] == {"temperature": 1e-6}
                policy = settings["sampling_overrides"]["effective"]
                assert policy == {"temperature": MIN_TEMPERATURE}
                body = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "temperature": 0, "max_tokens": 8}
                headers = {"Authorization": f"Bearer {collector.agent_key('floor')}"}
                response = await http.post("http://proxy/v1/chat/completions", headers=headers, json=body)
                response.raise_for_status()
                await collector.synchronize(sampling={"temperature": 0.8})
                retry = await http.post("http://proxy/v1/chat/completions", headers=headers, json=body)
                retry.raise_for_status()
                assert retry.json()["choices"] == response.json()["choices"]
                await collector.finalize("floor")
                record = await collector.collect("floor", expected_sampling=policy, require_logprobs=True)
                assert len(record["turns"]) == len(provider.seen) == 1
                persisted = json.loads((proxy.session_store.run_dir / "floor.json").read_text())
                assert persisted["turns"][0]["sampling_params"]["temperature"] == MIN_TEMPERATURE
                try:
                    validate_session_record(record, expected_sampling={"temperature": 0})
                except ValueError:
                    pass
                else:
                    raise AssertionError("collection silently normalized an exact temperature expectation")
                cleared = await collector.synchronize(sampling={})
                assert cleared["sampling_overrides"]["effective"] == {"temperature": MIN_TEMPERATURE}
    check("HTTP setup, recording, disk, and retries agree on the floored policy; collection expectations stay exact", True)


# ---------------------------------------------------------------------------
# 3 + 4. Endpoints and end-to-end
# ---------------------------------------------------------------------------


async def test_endpoints() -> None:
    provider = SamplingProvider(sampling_overrides={"top_p": 1.0})
    proxy = LLMProxyServer(
        api_key=PROXY_API_KEY, key_delimiter=DELIMITER,
        completion_handler=make_completion_handler(provider),
        on_session_deleted=provider.release_session,
        get_sampling_overrides=provider.get_sampling_overrides,
        set_sampling_overrides=provider.set_runtime_sampling_overrides,
        save_rollout_sessions=False,
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://test") as http:
        url = "/sampling_overrides"
        bare = {"Authorization": f"Bearer {PROXY_API_KEY}"}

        resp = await http.get(url)
        check("GET is open", resp.status_code == 200)
        check("GET reports the layers", resp.json() == {"config": {"top_p": 1.0}, "runtime": {}, "effective": {"top_p": 1.0}})

        resp = await http.put(url, json={"temperature": 0.8})
        check("PUT without auth -> 401", resp.status_code == 401)
        keyed = {"Authorization": f"Bearer {PROXY_API_KEY}{DELIMITER}sess{DELIMITER}agent"}
        resp = await http.put(url, headers=keyed, json={"temperature": 0.8})
        check("PUT with keyed per-session api_key -> 401 (bare key required)", resp.status_code == 401)

        resp = await http.put(url, headers=bare, json={"temperature": 0.8})
        check("PUT with bare key -> 200", resp.status_code == 200)
        check("PUT echoes the effective policy", resp.json()["effective"] == {"temperature": 0.8, "top_p": 1.0})

        resp = await http.put(url, headers=bare, json={"max_tokens": 64})
        check("PUT with request-owned key -> 400", resp.status_code == 400)
        resp = await http.put(url, headers=bare, json=[1.0])
        check("PUT with non-object body -> 400", resp.status_code == 400)
        resp = await http.get(url)
        check("rejected PUTs leave the layers untouched", resp.json()["runtime"] == {"temperature": 0.8})

        # End to end: the pushed policy shapes the next completion served
        # through the proxy.
        agent = {"Authorization": f"Bearer {PROXY_API_KEY}{DELIMITER}e2e{DELIMITER}agentA"}
        resp = await http.post(
            "/v1/chat/completions", headers=agent,
            json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}],
                  "max_tokens": 8, "temperature": 0.2, "top_p": 0.5},
        )
        check("completion through the proxy succeeds", resp.status_code == 200)
        seen = provider.seen[-1]
        check("pushed override beats the agent's temperature", seen["temperature"] == 0.8)
        check("config override beats the agent's top_p", seen["top_p"] == 1.0)
        check("agent keeps max_tokens", seen["max_tokens"] == 8)

        # Clearing over HTTP falls back to the config layer.
        resp = await http.put(url, headers=bare, json={})
        check("PUT {} clears the runtime layer", resp.json()["effective"] == {"top_p": 1.0})


async def test_missing_callbacks_501() -> None:
    proxy = LLMProxyServer(host="127.0.0.1", port=0, api_key=PROXY_API_KEY,
                           key_delimiter=DELIMITER, save_rollout_sessions=False,
                           completion_handler=make_completion_handler(SamplingProvider()))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://test") as http:
        resp = await http.get("/sampling_overrides")
        check("missing callback GET -> 501", resp.status_code == 501)
        resp = await http.put("/sampling_overrides",
                              headers={"Authorization": f"Bearer {PROXY_API_KEY}"},
                              json={"temperature": 1.0})
        check("missing callback PUT -> 501", resp.status_code == 501)


def training_proxy(provider, **kwargs):
    return LLMProxyServer(
        api_key=PROXY_API_KEY,
        completion_handler=make_completion_handler(provider),
        on_session_deleted=provider.release_session,
        get_sampling_overrides=provider.get_sampling_overrides,
        set_sampling_overrides=provider.set_runtime_sampling_overrides,
        **kwargs,
    )


async def chat(http, session_id, messages=None):
    response = await http.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {PROXY_API_KEY}|{session_id}|trained"},
        json={"model": MODEL, "messages": messages or [{"role": "user", "content": "hi"}],
              "max_tokens": 8, "stop": ["END"], "seed": 17},
    )
    response.raise_for_status()
    return response.json()


async def push_policy(http, policy):
    response = await http.put("/sampling_overrides", json=policy,
                              headers={"Authorization": f"Bearer {PROXY_API_KEY}"})
    response.raise_for_status()
    assert response.json()["effective"] == policy


async def collect(http, session_id):
    response = await http.get(f"/sessions/{session_id}")
    response.raise_for_status()
    return response.json()


async def test_sampling_provenance_and_restart():
    policy = {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0,
              "repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}
    with tempfile.TemporaryDirectory() as directory:
        provider = SamplingProvider()
        proxy = training_proxy(provider, session_dir=directory, save_rollout_logprobs=False)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(proxy.app), base_url="http://proxy") as http:
            await push_policy(http, policy)
            await chat(http, "before")
            record = await collect(http, "before")
            validate_session_record(record, expected_sampling=policy, expected_weight_version="7")
            assert record["turns"][0]["sampling_params"] == policy
            assert record["turns"][0]["completion_logprobs"] == [-0.1] * 3
            persisted = json.loads((proxy.session_store.run_dir / "before.json").read_text())
            assert persisted["turns"][0]["sampling_params"] == policy
            assert "completion_logprobs" not in persisted["turns"][0]
            check("resolved sampling reaches API and disk without request-owned controls", True)
        # A fresh provider loses runtime overrides. Queued sessions and retries
        # on fresh IDs can still generate, but must fail training collection.
        restarted = SamplingProvider()
        proxy = training_proxy(restarted, save_rollout_sessions=False)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(proxy.app), base_url="http://proxy") as http:
            for session_id in ("queued", "retried"):
                await chat(http, session_id)
                record = await collect(http, session_id)
                assert all(turn["weight_version"] == "7" for turn in record["turns"])
                try:
                    validate_session_record(record, expected_sampling=policy)
                except ValueError as error:
                    assert "sampling policy" in str(error)
                else:
                    raise AssertionError("Restart drift entered collection")
            await push_policy(http, policy)
            await chat(http, "resynchronized")
            validate_session_record(await collect(http, "resynchronized"), expected_sampling=policy)
            check("restart drift is rejected for queued/retry trials; resynchronized fresh trials pass", True)


async def test_inflight_and_replay_sampling():
    class GatedProvider(SamplingProvider):
        def __init__(self):
            super().__init__()
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def _call_engine(self, prompt_ids, sampling_params, session_id):
            result = await super()._call_engine(prompt_ids, sampling_params, session_id)
            self.started.set()
            await self.release.wait()
            return result

    provider = GatedProvider()
    proxy = training_proxy(provider, save_rollout_sessions=False)
    initial = {"top_p": 1.0, "temperature": 1.0}
    changed = {"top_p": 0.7, "temperature": 0.8}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(proxy.app), base_url="http://proxy") as http:
        await push_policy(http, initial)
        generation = asyncio.create_task(chat(http, "inflight"))
        try:
            await asyncio.wait_for(provider.started.wait(), timeout=5)
            await push_policy(http, changed)
        finally:
            provider.release.set()
        original = await generation
        validate_session_record(await collect(http, "inflight"), expected_sampling=initial)
        await chat(http, "inflight")
        record = await collect(http, "inflight")
        assert len(provider.seen) == len(record["turns"]) == 1
        validate_session_record(record, expected_sampling=initial)
        await chat(http, "inflight", [
            {"role": "user", "content": "hi"}, original["choices"][0]["message"],
            {"role": "user", "content": "continue"},
        ])
        record = await collect(http, "inflight")
        assert record["turns"][0]["sampling_params"]["top_p"] == 1.0
        assert record["turns"][1]["sampling_params"]["top_p"] == 0.7
        try:
            validate_session_record(record, expected_sampling=initial)
        except ValueError as error:
            assert "turn 1" in str(error)
        else:
            raise AssertionError("Mixed sampling in a stream entered collection")
    check("in-flight changes and exact retries retain original sampling; later turns record changes", True)


async def test_sampling_cache_copies():
    provider = SamplingProvider()
    messages = [{"role": "user", "content": "hi"}]
    first = await provider.generate(messages, "copies", model=MODEL, top_p=0.9)
    first[-1]["sampling_params"]["top_p"] = 0.1
    second = await provider.generate(messages, "copies", model=MODEL)
    assert second[-1]["sampling_params"]["top_p"] == 0.9
    second[-1]["sampling_params"]["top_p"] = 0.2
    third = await provider.generate(messages, "copies", model=MODEL)
    assert third[-1]["sampling_params"]["top_p"] == 0.9 and len(provider.seen) == 1
    check("callers cannot mutate the cached sampling distribution", True)


async def main() -> None:
    await test_temperature_floor()
    await test_temperature_floor_recording()
    print("config parsing:")
    test_config_parsing()
    print("layering:")
    await test_layering()
    print("endpoints + end to end:")
    await test_endpoints()
    await test_missing_callbacks_501()
    await test_sampling_provenance_and_restart()
    await test_inflight_and_replay_sampling()
    await test_sampling_cache_copies()
    print("ALL SAMPLING-OVERRIDE TESTS PASS")


if __name__ == "__main__":
    asyncio.run(main())
