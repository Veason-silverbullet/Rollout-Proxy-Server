"""Map patched SGLang and vLLM sampler metadata to one compact wire format."""

import base64
import numpy as np
from .engines import EngineError
from .protocol import finite


def _array(blob, name, dtype):
    value = blob.get(name)
    if not isinstance(value, str):
        raise ValueError(f"Missing top-p {name}")
    try:
        return np.frombuffer(base64.b64decode(value, validate=True), dtype=dtype)
    except ValueError as exc:
        raise ValueError(f"Invalid top-p {name} encoding") from exc


def decode_support(blob, tokens, sampled, mode, *, vocab_size=None):
    """Validate candidate sets against each sampled token and its log probability."""
    ids = _array(blob, "ids", "<i4")
    offsets = _array(blob, "offsets", "<i4")
    probs = _array(blob, "logprobs", "<f4") if mode == "logprobs" else None
    if len(sampled) != len(tokens):
        raise ValueError("Sampled logprobs must align with top-p tokens")
    if (len(offsets) != len(tokens) + 1 or offsets[0] != 0 or offsets[-1] != len(ids)
            or (offsets[1:] <= offsets[:-1]).any()):
        raise ValueError("Invalid top-p offsets or empty support")
    if (ids < 0).any() or (vocab_size is not None and (ids >= vocab_size).any()):
        raise ValueError("Top-p token ID outside the vocabulary")
    if probs is not None and (len(probs) != len(ids) or not np.isfinite(probs).all() or (probs > 0).any()):
        raise ValueError("Invalid top-p logprobs")
    # Bound scratch space even for very wide nuclei.
    first = 0
    while first < len(tokens):
        limit = np.searchsorted(offsets, int(offsets[first]) + 2**20, side="right") - 1
        stop = min(len(tokens), first + 4096, max(first + 1, limit))
        start, end = offsets[first], offsets[stop]
        widths = np.diff(offsets[first:stop + 1])
        rows = np.repeat(np.arange(stop - first, dtype=np.int64), widths)
        part = ids[start:end]
        keys = np.sort((rows << 32) + part)
        if (keys[1:] == keys[:-1]).any():
            raise ValueError("Duplicate token ID in top-p support")
        selected = part == np.asarray(tokens[first:stop])[rows]
        if not np.array_equal(rows[selected], np.arange(stop - first)):
            raise ValueError("Sampled token missing from top-p support")
        # A singleton has probability one even when the engine exports IDs only.
        singletons = widths == 1
        if singletons.any() and not np.allclose(np.asarray(sampled[first:stop])[singletons], 0.0, atol=1e-5):
            raise ValueError("A singleton top-p support requires a sampled logprob of zero")
        if probs is not None:
            values = probs[start:end]
            mass = np.add.reduceat(np.exp(values.astype(np.float64)), offsets[first:stop] - start)
            if not np.allclose(mass, 1.0, rtol=1e-4, atol=1e-5):
                raise ValueError("Top-p support logprobs are not normalized")
            if not np.allclose(values[selected], sampled[first:stop], rtol=1e-4, atol=1e-5):
                raise ValueError("Top-p support disagrees with sampled logprobs")
        first = stop
    return ids, offsets, probs


def _encode(values, dtype):
    return base64.b64encode(np.asarray(values, dtype=dtype)).decode("ascii")


def _vllm_support(choice, count, mode):
    rows = choice.get("sampling_mask")
    if not isinstance(rows, list) or len(rows) != count or not all(isinstance(row, list) for row in rows):
        raise ValueError("Missing or misaligned vLLM sampling_mask")
    offsets = np.cumsum([0, *(len(row) for row in rows)])
    if offsets[-1] > np.iinfo(np.int32).max:
        raise ValueError("Top-p support exceeds int32 offsets")
    ids = [v for row in rows for v in row]
    if any(type(v) is not int or not 0 <= v < 2**31 for v in ids):
        raise ValueError("Invalid vLLM sampling_mask ID")
    blob = {"ids": _encode(ids, "<i4"), "offsets": _encode(offsets, "<i4")}
    if mode == "logprobs":
        probs = choice.get("sampling_mask_logprobs")
        if not isinstance(probs, list) or len(probs) != count or any(
            not isinstance(p, list) or len(p) != len(row) for p, row in zip(probs, rows, strict=True)
        ):
            raise ValueError("Missing or misaligned vLLM sampling_mask_logprobs")
        values = [v for row in probs for v in row]
        if not all(finite(v) for v in values):
            raise ValueError("Invalid vLLM sampling_mask_logprobs")
        blob["logprobs"] = _encode(values, "<f4")
    return blob


def capture_support(data, tokens, sampled, mode, *, vllm=False):
    try:
        if vllm:
            blob = _vllm_support(data, len(tokens), mode)
        else:
            blob = {
                "ids": data.get("top_p_token_ids", data.get("top_p_kept_token_ids")),
                "offsets": data.get("top_p_token_offsets", data.get("top_p_kept_token_offsets")),
            }
            if mode == "logprobs":
                blob["logprobs"] = data.get("top_p_log_probs")
        decode_support(blob, tokens, sampled, mode)
        return blob
    except ValueError as exc:
        raise EngineError(f"Invalid top-p capture: {exc}") from exc
