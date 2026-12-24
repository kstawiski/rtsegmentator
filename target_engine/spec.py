"""Validate the closed v1 grammar and order cross-structure dependencies."""
from graphlib import CycleError, TopologicalSorter
import hashlib
import json
import math
import sys
from pathlib import Path
import re

_SCHEMA = json.loads((Path(__file__).resolve().parents[1] /
                      "schemas/target-spec-1.0.schema.json").read_text())


# TotalSegmentator's newer whole-body CT model draws vertebrae_L6 in place of vertebrae_S1.
# These names therefore may not stand for the same region in both models.
SPINE_DIFFERS = {"sacrum", "vertebrae_S1", "vertebrae_L6"}


class SpecError(ValueError):
    pass


def model_for(source, tasks):
    """The model that supplies a structure when these models have results. total_v3 stands in for total."""
    if source["task"] == "total" and source["roi"] not in SPINE_DIFFERS and "total_v3" in tasks:
        return "total_v3"
    return source["task"]


def spec_hash(spec):
    canonical = json.dumps(spec, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                           allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _variant(value, variants, path):
    key = "op" if "op" in variants[0]["properties"] else "kind"
    options = [v for v in variants if v["properties"][key]["const"] == value.get(key)]
    if not options:
        raise SpecError(f"{path}.{key}: missing or unknown {key}")
    # Scalar and six-direction margins have disjoint parameter sets.
    return max(options, key=lambda v: len(v["properties"].keys() & value.keys()))


def _check(value, rule, path):
    """Read only the grammar constructs used in target-spec 1.0."""
    if "$ref" in rule:
        rule = _SCHEMA["$defs"][rule["$ref"].split("/")[-1]]
    if "oneOf" in rule and "type" in rule["oneOf"][0] and "properties" not in rule["oneOf"][0]:
        for branch in rule["oneOf"]:
            try:
                return _check(value, branch, path)
            except SpecError:
                continue
        raise SpecError(f"{path}: invalid value")
    if "oneOf" in rule:
        if not isinstance(value, dict):
            raise SpecError(f"{path}: expected object")
        rule = _variant(value, rule["oneOf"], path)
    if "const" in rule:
        if value != rule["const"]:
            raise SpecError(f"{path}: expected {rule['const']}")
        return
    if "enum" in rule:
        if value not in rule["enum"]:
            raise SpecError(f"{path}: expected one of {rule['enum']}")
        return
    kind = rule["type"]
    types = {"object": (dict,), "array": (list,), "number": (int, float),
             "string": (str,), "boolean": (bool,)}
    if type(value) not in types[kind]:
        raise SpecError(f"{path}: expected {kind}")
    if kind == "object":
        if "propertyNames" in rule:
            if len(value) < rule["minProperties"]:
                raise SpecError(f"{path}: expected named inputs")
            for key, item in value.items():
                _check(key, rule["propertyNames"], f"{path}.{key}")
                _check(item, rule["additionalProperties"], f"{path}.{key}")
            return
        for key in value:
            if key not in rule["properties"]:
                raise SpecError(f"{path}.{key}: unknown parameter")
        for key in rule.get("required", []):
            if key not in value:
                raise SpecError(f"{path}.{key}: required")
        for key, item in value.items():
            _check(item, rule["properties"][key], f"{path}.{key}")
    elif kind == "array":
        if not rule.get("minItems", 0) <= len(value) <= rule.get("maxItems", math.inf):
            raise SpecError(f"{path}: invalid number of items")
        for i, item in enumerate(value):
            _check(item, rule["items"], f"{path}[{i}]")
    elif kind == "string":
        if len(value) > rule.get("maxLength", math.inf) or not re.search(rule["pattern"], value):
            raise SpecError(f"{path}: invalid string")
    elif kind == "number":
        if not rule.get("minimum", -sys.float_info.max) <= value <= sys.float_info.max:
            raise SpecError(f"{path}: invalid distance")


def validate_spec(spec):
    """Return structure names in execution order. Step ids are local to a structure."""
    _check(spec, _SCHEMA, "$")
    names = set(spec["inputs"])
    if spec.get("declarations", {}).keys() - names:
        raise SpecError("declaration for unknown input")
    for i, structure in enumerate(spec["structures"]):
        name = structure["name"]
        if name in names:
            raise SpecError(f"$.structures[{i}].name: duplicate name {name}")
        names.add(name)

    graph = TopologicalSorter()
    edges = {}
    for i, structure in enumerate(spec["structures"]):
        name = structure["name"]
        graph.add(name)
        local = set()
        for j, step in enumerate(structure["steps"]):
            path = f"$.structures[{i}].steps[{j}]"
            if step["id"] in names or step["id"] in local:
                raise SpecError(f"{path}.id: duplicate or shadowed name")
            if step["op"] == "preserve" and j != len(structure["steps"]) - 1:
                raise SpecError(f"{path}.op: preserve must be final")
            if step["op"] == "limit_extent" and step["landmark"] != "centroid":
                if not any({step["direction"], step["landmark"]} <= pair for pair in
                           ({"left", "right"}, {"anterior", "posterior"}, {"superior", "inferior"})):
                    raise SpecError(f"{path}.landmark: expected an extreme on the clipping axis")
            for k, ref in enumerate(step["inputs"]):
                where = f"{path}.inputs[{k}]"
                if ref in local or ref in spec["inputs"]:
                    continue
                if ref not in names:
                    raise SpecError(f"{where}: unknown or forward step reference {ref}")
                graph.add(name, ref)
                edges[ref, name] = where
            local.add(step["id"])
        consumed = {ref for step in structure["steps"] for ref in step["inputs"]}
        for j, step in enumerate(structure["steps"][:-1]):
            if step["id"] not in consumed:
                raise SpecError(f"$.structures[{i}].steps[{j}].id: unused step output {step['id']}")
    try:
        return list(graph.static_order())
    except CycleError as exc:
        cycle = exc.args[1]
        raise SpecError(f"{edges[cycle[-2], cycle[-1]]}: cycle {' -> '.join(cycle)}") from exc
