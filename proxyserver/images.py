"""Qwen3.5 image observations. Wire validation has no training dependencies.

The original data URI lives in request_messages. The engine and trainer receive
the same EXIF-corrected, resized RGB pixels. Offsets count expanded token IDs.
"""
from __future__ import annotations
import base64
import hashlib
import io
from copy import deepcopy
from dataclasses import dataclass

START, END, VISION_PAD, PAD, VIDEO = 248053, 248054, 248055, 248056, 248057
PLACEHOLDER_IDS = frozenset((VISION_PAD, PAD, VIDEO))
VISION_IDS = PLACEHOLDER_IDS.union((START, END))
# Version the full transform, including the checkpoint's patch and merge sizes.
PROCESSOR = "qwen3.5-rgb-bicubic-16x2-65536-16777216-v1"
SIZE = {"shortest_edge": 65536, "longest_edge": 16777216}
_HEADERS = {
    "data:image/png;base64": b"\x89PNG\r\n\x1a\n",
    "data:image/jpeg;base64": b"\xff\xd8\xff",
    "data:image/webp;base64": b"RIFF",
}


_PREFIXES = tuple(header + "," + base64.b64encode(signature).decode()[:4]
                  for header, signature in _HEADERS.items())


def check_url(url):
    if isinstance(url, str) and url.startswith(_PREFIXES):
        return url
    raise ValueError("Expected an inline base64 PNG, JPEG or WebP image_url")


def image_bytes(url):
    header, payload = check_url(url).split(",", 1)
    try:
        raw = base64.b64decode(payload, validate=True)
    except ValueError as exc:
        raise ValueError("Invalid base64 image") from exc
    if not raw.startswith(_HEADERS[header]) or (header.endswith("webp;base64") and raw[8:12] != b"WEBP"):
        raise ValueError("Image does not match the claimed media type")
    return raw


def image_urls(messages):
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    source = part.get("image_url")
                    if message.get("role") not in ("user", "tool") or not isinstance(source, dict):
                        raise ValueError("image_url requires a user or tool message and a URL object")
                    if source.get("detail", "auto") != "auto":
                        raise ValueError("Only automatic image detail is supported")
                    yield check_url(source.get("url"))


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical_pixels(url):
    """Use the native Qwen resize policy once, before engine-specific encoding."""
    from PIL import Image, ImageOps
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import smart_resize

    raw = image_bytes(url)
    try:
        with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as image:
            if getattr(image, "is_animated", False):
                raise ValueError("Animated images are unsupported")
            rgb = ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("Invalid image data") from exc
    h, w = smart_resize(rgb.height, rgb.width, factor=32, min_pixels=SIZE["shortest_edge"], max_pixels=SIZE["longest_edge"])
    # Rounding the short edge down can push an accepted image past Qwen's
    # 200:1 limit. Keep the PNG valid when the engine and trainer read it again.
    h, w = min(h, 200 * w), min(w, 200 * h)
    if (w, h) != rgb.size:
        rgb = rgb.resize((w, h), Image.Resampling.BICUBIC)
    rgb.info.clear()
    return rgb, {
        "image_id": _digest(raw),
        "pixel_sha256": _digest(rgb.tobytes()),
        "processor": PROCESSOR,
        "grid_thw": [1, h // 16, w // 16],
        "length": h * w // 1024,
    }


@dataclass(frozen=True)
class PreparedImage:
    offset: int
    url: str
    metadata: dict

    def span(self):
        return {**deepcopy(self.metadata), "offset": self.offset}


def expand_images(ids, urls, prefix_length):
    """Expand only a freshly rendered delta. Literal visual markers are ambiguous."""
    output, images = [], []
    pending = iter(urls)
    i = 0
    while i < len(ids):
        if ids[i] not in VISION_IDS:
            output.append(ids[i])
            i += 1
            continue
        url = next(pending, None)
        if url is None or ids[i:i + 3] != [START, PAD, END]:
            raise ValueError("Unexpected visual special token in image prompt")
        rgb, metadata = canonical_pixels(url)
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        wire = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        output.append(START)
        images.append(PreparedImage(prefix_length + len(output), wire, metadata))
        output.extend([PAD] * metadata["length"])
        output.append(END)
        i += 3
    if next(pending, None) is not None:
        raise ValueError("Template omitted an image placeholder")
    return output, tuple(images)


def compact_ids(ids, images):
    result, cursor = [], 0
    for image in images:
        result.extend(ids[cursor:image.offset + 1])
        cursor = image.offset + image.metadata["length"]
    result.extend(ids[cursor:])
    return result


def verify_engine_prompt(response, ids, images, *, ranges):
    actual = response.get("prompt_token_ids")
    if actual != ids or any(type(t) is not int for t in actual):
        raise ValueError("Engine did not preserve the expanded image prompt IDs")
    if ranges:
        spans = response.get("mm_placeholders")
        items = spans.get("image") if isinstance(spans, dict) else None
        if not isinstance(items, list) or len(items) != len(images):
            raise ValueError("Missing or misaligned engine image ranges")
        for item, image in zip(items, images, strict=True):
            if (not isinstance(item, dict) or type(item.get("offset")) is not int
                    or type(item.get("length")) is not int or item["offset"] != image.offset
                    or item["length"] != image.metadata["length"]):
                raise ValueError("Engine image range differs from the recorded prompt")


def _legacy_image_run(tokens):
    """Unprofiled records need a complete expanded run to infer a Qwen image."""
    if PAD not in tokens:
        return False
    for i, token in enumerate(tokens):
        if token != START:
            continue
        end = i + 1
        while end < len(tokens) and tokens[end] == PAD:
            end += 1
        if end > i + 2 and end < len(tokens) and tokens[end] == END:
            return True
    return False


def validate_images(tokens, images, mask=None, *, tokenizer_profile=None):
    """Validate expanded, ordered spans including marker boundaries and identity."""
    if tokenizer_profile is not None and (not isinstance(tokenizer_profile, str) or not tokenizer_profile):
        raise ValueError("Invalid tokenizer profile")
    if not isinstance(images, list):
        raise ValueError("Image spans must be a list")
    if not images:
        if ((tokenizer_profile == "qwen3_5" and not PLACEHOLDER_IDS.isdisjoint(tokens))
                or (tokenizer_profile is None and _legacy_image_run(tokens))):
            raise ValueError("Image placeholders without recorded image spans")
        return
    if tokenizer_profile not in (None, "qwen3_5"):
        raise ValueError("Image spans require the Qwen3.5 tokenizer profile")
    cursor = 0
    for span in images:
        if not isinstance(span, dict) or span.get("processor") != PROCESSOR:
            raise ValueError("Unsupported image processor")
        offset, count, grid = span.get("offset"), span.get("length"), span.get("grid_thw")
        digest = span.get("pixel_sha256")
        if (type(offset) is not int or type(count) is not int or count <= 0 or offset <= cursor
                or offset + count >= len(tokens) or not isinstance(grid, list) or len(grid) != 3
                or any(type(d) is not int or d <= 0 for d in grid) or grid[0] != 1
                or grid[1] % 2 or grid[2] % 2 or grid[1] * grid[2] != count * 4
                or not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
                or span.get("image_id") != _digest(image_bytes(span.get("url")))):
            raise ValueError("Invalid image identity, grid or span")
        end = offset + count
        if (not VISION_IDS.isdisjoint(tokens[cursor:offset - 1])
                or tokens[offset - 1:end + 1] != [START] + [PAD] * count + [END]
                or (mask is not None and any(mask[offset - 1:end + 1]))):
            raise ValueError("Image spans must cover only genuine, masked image placeholders")
        cursor = end + 1
    if not VISION_IDS.isdisjoint(tokens[cursor:]):
        raise ValueError("Unbound visual token in image trajectory")


def turn_images(turn, base=0):
    """Join delta-relative metadata with original inline data and rebase once."""
    spans = turn.get("image_spans", [])
    messages = turn.get("request_messages", [])
    if not isinstance(messages, list):
        raise ValueError("Recorded request_messages must be a list")
    urls = list(image_urls(messages))
    if not isinstance(spans, list) or len(spans) != len(urls):
        raise ValueError("Recorded images and spans disagree")
    result = []
    for span, url in zip(spans, urls, strict=True):
        if not isinstance(span, dict) or type(span.get("offset")) is not int:
            raise ValueError("Invalid recorded image span")
        result.append({**deepcopy(span), "url": url, "offset": span["offset"] + base})
    return result
