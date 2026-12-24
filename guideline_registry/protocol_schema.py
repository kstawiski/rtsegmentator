"""Read the subset of JSON Schema used by planner inputs and plans."""
from datetime import date
from functools import lru_cache
import json
from pathlib import Path
import re
import sys


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{path}: duplicate key {key}")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


@lru_cache(maxsize=5)
def _schema(name):
    return read_json(Path(__file__).resolve().parents[1] / "schemas" / f"{name}-1.0.schema.json")


STRUCTURE_NAME_LIMIT = _schema("guideline-protocol")["$defs"]["structure_name"]["maxLength"]


def check_currency(records):
    definitions = _schema("target-plan")["$defs"]
    if not isinstance(records, list):
        raise ValueError("expected a list of currency records")
    for state in records:
        _check(state, definitions["topic_state"], definitions, "currency")
        if (state["last_checked"] is None) != (state["age_days"] is None):
            raise ValueError("currency: age_days must correspond to last_checked")


# Fields that hold verbatim guideline text (quotations.py, target_planning.public).
WITHHELD = ("quote", "clauses", "border_clause", "side_clause")


def check_schema(value, name):
    schema = _schema(name)
    try:
        _check(value, schema, schema["$defs"], "$")
        # The top-level anyOf in these two schemas permits organ-only plans.
        if name in ("guideline-protocol", "target-plan") and not (value["volumes"] or value["organs_at_risk"]):
            raise ValueError("expected at least one volume or organ")
    except RecursionError as exc:
        raise ValueError("excessive JSON nesting") from exc


def _check(value, rule, definitions, path):
    if "$ref" in rule:
        rule = definitions[rule["$ref"].split("/")[-1]]
    kind = rule.get("type")
    if kind:
        types = {"object": (dict,), "array": (list,), "boolean": (bool,),
                 "string": (str,), "number": (int, float), "integer": (int, float), "null": (type(None),)}
        if type(value) not in types[kind] or (kind == "integer" and isinstance(value, float) and not value.is_integer()):
            raise ValueError(f"{path}: expected {kind}")
    if "oneOf" in rule:
        errors = []
        for variant in rule["oneOf"]:
            try:
                _check(value, variant, definitions, path)
            except ValueError as exc:
                errors.append(str(exc))
        if len(errors) != len(rule["oneOf"]) - 1:
            # Prefer the error in the closest branch of a tagged object union.
            if len(errors) == len(rule["oneOf"]) and isinstance(value, dict):
                def score(branch):
                    props = branch.get("properties", {})
                    tags = sum("const" in v and v["const"] == value.get(k) for k, v in props.items())
                    return tags, len(value.keys() & props.keys()), -len(set(branch.get("required", [])) - value.keys())
                best = max(range(len(errors)), key=lambda i: score(rule["oneOf"][i]))
                raise ValueError(errors[best])
            raise ValueError(f"{path}: expected exactly one allowed variant")
    if "const" in rule and value != rule["const"]:
        raise ValueError(f"{path}: expected {rule['const']}")
    if "enum" in rule and value not in rule["enum"]:
        raise ValueError(f"{path}: expected one of {rule['enum']}")
    for key in rule.get("required", []):
        if key not in value:
            raise ValueError(f"{path}.{key}: required")
    if kind == "object":
        for key, item in value.items():
            if "propertyNames" in rule:
                _check(key, rule["propertyNames"], definitions, path)
            child = rule.get("properties", {}).get(key, rule["additionalProperties"])
            if child is False:
                raise ValueError(f"{path}.{key}: unknown field")
            _check(item, child, definitions, f"{path}.{key}")
    elif kind == "array":
        if not rule.get("minItems", 0) <= len(value) <= rule.get("maxItems", sys.maxsize):
            raise ValueError(f"{path}: invalid array length")
        for i, item in enumerate(value):
            _check(item, rule["items"], definitions, f"{path}[{i}]")
        if rule.get("uniqueItems") and len(set(value)) != len(value):
            raise ValueError(f"{path}: duplicate value")
    elif kind == "string":
        if len(value) > rule.get("maxLength", sys.maxsize) or not re.search(rule.get("pattern", ""), value):
            raise ValueError(f"{path}: invalid string")
        if rule.get("format") == "date":
            date.fromisoformat(value)
    elif kind in ("number", "integer"):
        if "exclusiveMinimum" in rule and value <= rule["exclusiveMinimum"]:
            raise ValueError(f"{path}: use zero form for zero")
        if not rule.get("minimum", -sys.float_info.max) <= value <= sys.float_info.max:
            raise ValueError(f"{path}: invalid number")
