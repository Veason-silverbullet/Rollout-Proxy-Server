"""Adapt function schemas for the Gemma 4 declaration template."""

import json
from copy import deepcopy
from ..token_stream import TokenStreamError
from .schema import reference_target

_PARAMETER_TYPES = ("string", "number", "integer", "boolean", "object", "array")
_ANNOTATIONS = {"title", "description", "default", "examples", "$comment", "deprecated", "readOnly", "writeOnly"}
_CONDITIONALS = {"if", "then", "else"}
_OBJECT_KEYS = ("properties", "required", "patternProperties", "additionalProperties")
_LITERAL_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean",
                  list: "array", dict: "object", type(None): "null"}
# Charge every use of a definition, including repeats across branches and tools.
_MAX_REFERENCE_BYTES = 1 << 20


def _json_key(value):
    """Compare JSON values recursively, keeping booleans distinct from numbers."""
    if isinstance(value, dict):
        return frozenset((name, _json_key(item)) for name, item in value.items())
    if isinstance(value, list):
        return tuple(_json_key(item) for item in value)
    return (bool, value) if isinstance(value, bool) else value


def _type_options(value):
    kinds = value if isinstance(value, list) else [value]
    if not all(kind in _PARAMETER_TYPES or kind == "null" for kind in kinds):
        raise TokenStreamError("Invalid Gemma $ref type")
    return set(kinds) | ({"integer"} if "number" in kinds else set())


def _set_types(schema, kinds):
    if not kinds:
        raise TokenStreamError("Conflicting Gemma $ref type constraints")
    if "number" in kinds:
        kinds.discard("integer")
    schema["type"] = next(iter(kinds)) if len(kinds) == 1 else sorted(kinds)


def _literal_type(value):
    if isinstance(value, float) and value.is_integer():
        return "integer"
    return _LITERAL_TYPES[type(value)]


def _restrict_literals(schema):
    values = schema.get("enum")
    if "enum" in schema and not isinstance(values, list):
        raise TokenStreamError("Gemma $ref enum must be an array")
    if "const" in schema:
        if values is not None:
            constant = _json_key(schema["const"])
            if not any(_json_key(item) == constant for item in values):
                raise TokenStreamError("Conflicting Gemma $ref const and enum constraints")
        values = [schema["const"]]
    if values is None:
        return
    if "type" in schema:
        kinds = _type_options(schema["type"])
        values = [item for item in values if _literal_type(item) in kinds]
        if not values:
            raise TokenStreamError("Conflicting Gemma $ref literal and type constraints")
        if isinstance(schema["type"], list):
            _set_types(schema, {_literal_type(item) for item in values})
    if "enum" in schema:
        schema["enum"] = values


def _nullable_branch(schema):
    branches = schema.get("anyOf")
    if not isinstance(branches, list) or len(branches) != 2:
        return
    for null, value in (branches, reversed(branches)):
        if not isinstance(null, dict) or null.get("type") != "null" or null.keys() - _ANNOTATIONS != {"type"}:
            continue
        if not isinstance(value, dict) or value.keys() & {"$ref", "anyOf", "oneOf", "allOf", "not"}:
            return
        if value.get("type") in _PARAMETER_TYPES:
            return value
        if "type" not in value and isinstance(value.get("enum"), list):
            kinds = {_literal_type(item) for item in value["enum"] if item is not None}
            if kinds:
                value = value.copy()
                _set_types(value, kinds)
                return value


def _charge_expansion(remaining, schema, copies=1):
    remaining -= copies * len(json.dumps(schema, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    if remaining < 0:
        raise TokenStreamError(f"Gemma tool $ref expansion exceeds {_MAX_REFERENCE_BYTES} bytes")
    return remaining


def _preserve_scopes(schema, target):
    scopes = []
    # additionalProperties only exempts fields and patterns in its own schema.
    for owner, other in ((schema, target), (target, schema)):
        if not owner.get("patternProperties"):
            continue
        if (other.get("patternProperties") or "additionalProperties" in other
                or ("additionalProperties" in owner and other.get("properties"))):
            scopes.extend({key: side.pop(key) for key in _OBJECT_KEYS if key in side} for side in (target, schema))
            break
    # Each union still constrains the value after intersecting the type hints.
    if "anyOf" in schema and "anyOf" in target:
        scopes.extend({"anyOf": side.pop("anyOf")} for side in (target, schema))
    if scopes:
        for side in (target, schema):
            existing = side.pop("allOf", [])
            if not isinstance(existing, list):
                raise TokenStreamError("Gemma $ref allOf must be an array")
            scopes.extend(existing)
        schema["allOf"] = scopes


def _restrict_properties(owner, other, remaining):
    # Fields introduced on the opposite side of $ref are additional to this schema.
    rule = owner.get("additionalProperties")
    if rule is not False and not (isinstance(rule, dict) and rule):
        return remaining
    declared = owner.get("properties", {})
    fields = other.get("properties", {})
    if not isinstance(declared, dict) or not isinstance(fields, dict):
        raise TokenStreamError("Gemma $ref properties must be objects")
    additional = fields.keys() - declared.keys()
    if rule is False:
        for name in additional:
            del fields[name]
        for side in (owner, other):
            required = side.get("required", [])
            if not isinstance(required, list) or not all(isinstance(name, str) for name in required):
                raise TokenStreamError("Gemma $ref required entries must be property names")
            if not owner.get("patternProperties") and set(required) - declared.keys():
                raise TokenStreamError("Gemma $ref requires a field forbidden by additionalProperties")
    elif additional:
        remaining = _charge_expansion(remaining, rule, len(additional))
        for name in additional:
            if fields[name] is True:
                fields[name] = {}
            if not isinstance(fields[name], dict):
                raise TokenStreamError(f"Cannot apply Gemma $ref additionalProperties to {name!r}")
            remaining = _merge_reference(fields[name], deepcopy(rule), remaining)
    extra = other.get("additionalProperties")
    if extra is True or extra == {}:
        del other["additionalProperties"]
    return remaining


def _merge_reference(schema, target, remaining):
    """Combine object constraints while keeping annotations from the use site."""
    # Keep null as a possible value until both sides' constraints have been applied.
    for side, other in ((schema, target), (target, schema)):
        branch = _nullable_branch(side)
        if branch is None or not other.keys() & {"type", "enum", "const", "anyOf"}:
            continue
        # A conditional inside the concrete branch must never run on the null alternative.
        if branch.keys() & _CONDITIONALS:
            continue
        union = side.pop("anyOf")
        # Only intersect types and literals. Keep bounds and other assertions
        # inside their original alternative, separate from any sibling bounds.
        literals = {"type", "enum", "const"}
        preserve = bool(branch.keys() - _ANNOTATIONS - literals)
        if preserve:
            branch = {key: value for key, value in branch.items() if key in literals}
        _restrict_literals(branch)
        _set_types(branch, _type_options(branch["type"]) | {"null"})
        if "const" in branch:
            branch["enum"] = [branch.pop("const")]
        if "enum" in branch:
            branch["enum"] = [*branch["enum"], None]
        remaining = _merge_reference(side, branch, remaining)
        if preserve:
            side["anyOf"] = union
    _preserve_scopes(schema, target)
    remaining = _restrict_properties(schema, target, remaining)
    remaining = _restrict_properties(target, schema, remaining)
    for key, value in target.items():
        if key not in schema:
            schema[key] = value
            continue
        local = schema[key]
        if key == "properties" and isinstance(local, dict) and isinstance(value, dict):
            for name, field in value.items():
                if name not in local:
                    local[name] = field
                elif isinstance(local[name], dict) and isinstance(field, dict):
                    remaining = _merge_reference(local[name], field, remaining)
                elif _json_key(local[name]) != _json_key(field):
                    raise TokenStreamError(f"Conflicting Gemma $ref property {name!r}")
        elif key == "additionalProperties" and (local is False or value is False):
            schema[key] = False
        elif key == "additionalProperties" and isinstance(local, dict) and isinstance(value, dict):
            remaining = _merge_reference(local, value, remaining)
        elif key == "type" and local != value:
            _set_types(schema, _type_options(local) & _type_options(value))
        elif key == "required" and isinstance(local, list) and isinstance(value, list):
            names = value + local
            if not all(isinstance(name, str) for name in names):
                raise TokenStreamError("Gemma $ref required entries must be property names")
            schema[key] = list(dict.fromkeys(names))
        elif key == "enum" and isinstance(local, list) and isinstance(value, list):
            allowed = {_json_key(item) for item in value}
            schema[key] = [item for item in local if _json_key(item) in allowed]
            if not schema[key]:
                raise TokenStreamError("Conflicting Gemma $ref enum constraints")
        elif key not in _ANNOTATIONS and _json_key(local) != _json_key(value):
            raise TokenStreamError(f"Conflicting Gemma $ref constraint {key!r}")
    _restrict_literals(schema)
    return remaining


def _inline_references(schema, root, remaining, active=()):
    """Expand schema references before normalization, leaving literal data such as defaults alone."""
    if not isinstance(schema, dict):
        return remaining
    for key in ("properties", "patternProperties", "dependentSchemas"):
        fields = schema.get(key)
        if isinstance(fields, dict):
            for child in fields.values():
                remaining = _inline_references(child, root, remaining, active)
    for key in ("items", "additionalProperties", "propertyNames", "contains", "not", "if", "then", "else"):
        if key in schema:
            remaining = _inline_references(schema[key], root, remaining, active)
    for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
        branches = schema.get(key)
        if isinstance(branches, list):
            for branch in branches:
                remaining = _inline_references(branch, root, remaining, active)
    if "$ref" in schema:
        ref = schema.pop("$ref")
        target = reference_target(root, ref)
        if target is None:
            raise TokenStreamError(f"Invalid or unresolved local Gemma tool schema $ref {ref!r}")
        if ref in active:
            raise TokenStreamError(f"Recursive Gemma tool schema $ref {ref!r}")
        remaining = _charge_expansion(remaining, target)
        # Only the referenced subtree is below this reference. Siblings can reuse it.
        inherited = deepcopy(target)
        remaining = _inline_references(inherited, root, remaining, (*active, ref))
        remaining = _merge_reference(schema, inherited, remaining)
    return remaining


def _scope_allows_null(clause):
    # Object keywords have no effect on null. A union needs its own null branch.
    if not isinstance(clause, dict):
        return False
    if clause.keys() == {"anyOf"}:
        return _nullable_branch(clause) is not None
    return all(key in _OBJECT_KEYS for key in clause)


def _normalize_nullable(schema, *, item):
    """Gemma represents a single concrete type plus null with a separate flag."""
    value = _nullable_branch(schema)
    if value is not None and value.keys() & _CONDITIONALS:
        if not item:
            raise TokenStreamError("Cannot render a conditional nullable Gemma parameter after $ref expansion")
        return
    if schema.keys() & {"$ref", "oneOf", "not", "const", "nullable"}:
        return
    if "allOf" in schema:
        clauses = schema["allOf"]
        if not isinstance(clauses, list) or not all(_scope_allows_null(clause) for clause in clauses):
            return
    if "enum" in schema and (not isinstance(schema["enum"], list) or None not in schema["enum"]):
        return
    types = schema.get("type")
    if (isinstance(types, list) and len(types) == 2 and "null" in types
            and ("anyOf" not in schema or value is not None)):
        kind = types[1] if types[0] == "null" else types[0]
        if kind in _PARAMETER_TYPES:
            schema.update(type=kind, nullable=True)
        return

    if "type" in schema or value is None:
        return
    # Sibling assertions apply together with the union. Keep them in one
    # schema instead of merging keywords across branches. Items render as-is.
    assertions = schema.keys() - _ANNOTATIONS - {"$defs", "definitions"}
    if assertions != {"anyOf"}:
        if not item and value["type"] in _PARAMETER_TYPES:
            constraints = {key: schema.pop(key) for key in assertions}
            schema.update(type=value["type"], nullable=True)
            _describe_schema(schema, constraints)
        return
    del schema["anyOf"]
    for key, field in value.items():
        schema.setdefault(key, field)
    schema["nullable"] = True


def _normalize_object(schema):
    # With no properties block Gemma treats the whole object as shorthand fields.
    if "properties" not in schema:
        schema["properties"] = {
            name: field for name, field in schema.items()
            if isinstance(field, dict) and name not in (
                "additionalProperties", "default", "$defs", "definitions", "patternProperties",
                "propertyNames", "dependencies", "dependentSchemas", "dependentRequired", "unevaluatedProperties",
                "if", "then", "else", "not",
            )
        }

    _describe_additional_keys(schema, schema)


def _describe_additional_keys(schema, destination):
    # Gemma renders the function description but skips the root parameters description.
    if schema.get("patternProperties"):
        # The additional-key rule only applies outside all declared patterns.
        return
    extra = schema.pop("additionalProperties", None)
    if extra is False:
        hint = "No additional keys are allowed."
    elif extra is True or extra == {}:
        hint = "Additional keys may have any value."
    elif isinstance(extra, dict):
        if extra.keys() == {"type"} and extra["type"] in _PARAMETER_TYPES:
            keys = "Additional keys" if schema.get("properties") else "Arbitrary string keys"
            hint = f"{keys} with {extra['type']} values."
        else:
            value_schema = json.dumps(extra, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            hint = f"Values for additional keys must match the JSON schema {value_schema}."
    else:
        return
    _append_hint(destination, hint)


def _append_hint(destination, hint):
    description = destination.get("description")
    destination["description"] = f"{description} {hint}" if description else hint


def _describe_schema(destination, constraints, *, nullable=False):
    encoded = json.dumps(constraints, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    subject = "Non-null values must" if nullable else "Must"
    _append_hint(destination, f"{subject} match the JSON schema {encoded}.")


def _describe_constraints(schema, destination):
    # The template drops composition keywords and only renders string enums.
    hidden = {"anyOf", "oneOf", "allOf", "not", "if", "then", "else", "const",
              "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
              "minLength", "maxLength", "pattern", "minItems", "maxItems", "uniqueItems"}
    if schema.get("type") not in ("string", "STRING") or schema is not destination:
        hidden.add("enum")
    elif "const" in schema and schema.get("enum") == [schema["const"]]:
        hidden.remove("const")
    constraints = {key: schema[key] for key in hidden if key in schema}
    if schema.get("patternProperties"):
        constraints["patternProperties"] = schema["patternProperties"]
        if "additionalProperties" in schema:
            constraints["additionalProperties"] = schema["additionalProperties"]
            # Explicit fields are also exempt. Their types render natively.
            if schema.get("properties"):
                constraints["properties"] = {name: {} for name in schema["properties"]}
    if constraints:
        _describe_schema(destination, constraints, nullable=schema.get("nullable"))


def _normalize_parameter(schema, *, position="root"):
    if not isinstance(schema, dict):
        return
    item = position == "item"
    if isinstance(schema.get("type"), list):
        if "enum" in schema or "const" in schema:
            _restrict_literals(schema)
        elif not item:
            _set_types(schema, _type_options(schema["type"]))
    _normalize_nullable(schema, item=item)
    # Only array items have a native list-of-types representation in the template.
    if not item and isinstance(schema.get("type"), list):
        raise TokenStreamError("Cannot render multiple Gemma parameter types after $ref expansion")
    if position == "property" and schema.get("type") in ("object", "OBJECT"):
        _normalize_object(schema)
    if position == "property":
        _describe_constraints(schema, schema)
    properties = schema.get("properties")
    if isinstance(properties, dict):
        for child in properties.values():
            _normalize_parameter(child, position="property")
    # The template serializes an item's nested items as generic JSON.
    if not item and "items" in schema:
        _normalize_parameter(schema["items"], position="item")


def template_tools(tools):
    """Adapt only the render copy so continuations still compare the original tools."""
    if not tools:
        return tools
    rendered = deepcopy(tools)
    remaining = _MAX_REFERENCE_BYTES
    for source, tool in zip(tools, rendered):
        function = tool["function"]
        params = function.get("parameters")
        if params:
            remaining = _inline_references(params, source["function"]["parameters"], remaining)
            params.setdefault("type", "object")
            _normalize_parameter(params)
            _describe_additional_keys(params, function)
            _describe_constraints(params, function)
    return rendered
