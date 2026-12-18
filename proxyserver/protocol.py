"""Wire constants and sampling rules shared by the proxy and its HTTP clients."""

import math
import warnings
from typing import Any

PROXY_KEY_DELIMITER = "|"
PROXY_INSTANCE_HEADER = "x-rps-proxy-instance"
PROXY_RESTART_MESSAGE = "Proxy instance changed; recover with fresh sessions and synchronize again"

# Distribution overrides, in wire order. Token limits and stops belong to each request.
SAMPLING_PARAM_KEYS = (
    "temperature", "top_p", "top_k", "min_p",
    "repetition_penalty", "presence_penalty", "frequency_penalty",
)


#: Rollouts always sample: zero and smaller positive temperatures use this floor.
#: Align this with vLLM which raises positive temperatures below 0.01 to 0.01.
MIN_TEMPERATURE = 0.01


def normalize_temperature(temperature: float) -> float:
    """Floor a validated temperature, warning when its value changes."""
    if temperature < MIN_TEMPERATURE:
        warnings.warn(
            f"Temperature {temperature} is below {MIN_TEMPERATURE}; normalizing to {MIN_TEMPERATURE}.",
            UserWarning,
            stacklevel=2,
        )
        return MIN_TEMPERATURE
    return temperature


def apply_temperature_floor(params: dict[str, Any]) -> dict[str, Any]:
    """Copy validated sampling params, flooring temperature when present."""
    result = dict(params)
    temperature = result.get("temperature")
    if temperature is not None:
        result["temperature"] = normalize_temperature(temperature)
    return result


def validate_top_p_capture(mode: str | None, sampling: dict) -> None:
    # Require explicit neutral filters so a bundled model default cannot
    # silently intersect the requested nucleus.
    if mode is not None and (
        mode not in ("ids", "logprobs") or not 0 < sampling.get("top_p", 1) < 1
        or sampling.get("top_k") != -1 or sampling.get("min_p") != 0
    ):
        raise ValueError("Top-p capture requires ids or logprobs, 0 < top_p < 1, top_k=-1 and min_p=0")


def validate_instance_id(value: str) -> str:
    if (not isinstance(value, str) or len(value) != 32
            or any(char not in "0123456789abcdef" for char in value)):
        raise ValueError("Proxy instance ID must be a lowercase UUID hex string")
    return value


def finite(value: Any) -> bool:
    """Whether ``value`` is a finite int or float; bools and overflowing ints are not."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False
