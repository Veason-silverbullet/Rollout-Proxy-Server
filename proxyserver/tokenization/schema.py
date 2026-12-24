"""Local JSON Pointer lookup for function parameter schemas."""

import re
from urllib.parse import unquote


def reference_target(root: dict, ref: object) -> dict | None:
    """Follow a local JSON Pointer against the original parameter schema."""
    if not isinstance(ref, str) or not ref.startswith("#"):
        return None
    pointer = unquote(ref[1:])
    target = root
    if pointer:
        if not pointer.startswith("/"):
            return None
        for part in pointer[1:].split("/"):
            if re.search(r"~(?![01])", part):
                return None
            key = part.replace("~1", "/").replace("~0", "~")
            try:
                if isinstance(target, list) and re.fullmatch(r"0|[1-9][0-9]*", key):
                    target = target[int(key)]
                else:
                    target = target[key]
            except (LookupError, TypeError, ValueError):
                return None
    if not isinstance(target, dict):
        return None
    return target


def resolve_hint(root: dict, schema: dict) -> dict:
    """Follow a short local reference chain for type hints without expanding the schema."""
    if "$ref" not in schema:
        return schema
    current = schema
    chain = []
    while "$ref" in current:
        if len(chain) >= 32 or any(current is parent for parent in chain):
            return schema
        chain.append(current)
        current = reference_target(root, current["$ref"])
        if current is None:
            return schema
    # Direct hints at the use site take precedence. Keep other referenced fields.
    for parent in reversed(chain):
        if len(parent) == 1:
            continue
        merged = {**current, **parent}
        del merged["$ref"]
        if isinstance(current.get("properties"), dict) and isinstance(parent.get("properties"), dict):
            fields = current["properties"].copy()
            for name, local in parent["properties"].items():
                inherited = fields.get(name)
                if isinstance(inherited, dict) and isinstance(local, dict):
                    fields[name] = {**inherited, **local}
                else:
                    fields[name] = local
            merged["properties"] = fields
        current = merged
    return current
