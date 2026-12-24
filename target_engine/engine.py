"""Evaluate a validated graph and record its results in specification order."""
import numpy as np

from rtstruct_geometry import mask_bounds
from . import __version__
from .empty import EMPTY_INPUTS
from .geometry import UnsupportedGrid
from .inputs import resolve_inputs
from .operations import apply
from .spec import spec_hash, validate_spec


def _trace(step):
    keys = ("id", "op", "inputs", "dropped_operands")
    return {**{key: step[key] for key in keys if key in step},
            "parameters": {k: v for k, v in step.items() if k not in keys},
            "voxel_count": None, "omitted_inputs": []}


def _apply_available(step, operands, grid):
    """None denotes an omitted branch. A computed empty mask remains an operand."""
    op = step["op"]
    if op == "preserve" and operands[0] is None:
        return None
    if op in ("union", "slicewise_hull", "preserve"):
        operands = [mask for mask in operands if mask is not None]
        if not operands:
            return None
    elif operands[0] is None:
        return None
    elif op == "subtract" and step["omitted_inputs"]:
        operands = [mask for mask in operands if mask is not None]
        if len(operands) == 1:
            return operands[0]
    return apply(op, operands, grid, step["parameters"])


def _construct(structure, spec, grid, masks, inputs, completed):
    steps = [_trace(step) for step in structure["steps"]]
    omissions, missing, truncated = {}, set(), set()
    reason = None
    for step in steps:
        for index, ref in enumerate(step["inputs"]):
            if ref in inputs and inputs[ref]["status"] == "truncated_at_field_edge":
                truncated.add(ref)
            if ref in inputs and ref not in masks:
                if spec["inputs"][ref]["required"]:
                    missing.add(ref)
                else:
                    omissions[ref] = inputs[ref]["status"]
            elif ref in completed:
                dependency = completed[ref]
                omissions.update(dependency["omissions"])
                truncated.update(dependency["truncated_inputs"])
                if dependency["outcome"] == "not_constructed":
                    omissions[ref] = ("empty_result" if dependency["reason"] == "empty_result"
                                      else "not_constructed")
                    if (dependency["reason"] != "empty_result" and
                            EMPTY_INPUTS[step["op"]][int(index > 0)] != "drop"):
                        missing.update(dependency["missing_required"])
                        reason = reason or dependency["reason"]
    result = {**structure, "steps": steps, "omissions": omissions,
              "truncated_inputs": sorted(truncated),
              "missing_required": sorted(missing), "outcome": "not_constructed",
              "reason": "missing_required_input" if missing else reason,
              "voxel_count": 0, "volume_cm3": 0., "bounds_lps_mm": None, "mask": None}
    if result["reason"]:
        return result

    # Drop intermediate arrays as soon as their last consumer finishes.
    local = {}
    empty = {name for name, dep in completed.items() if dep["reason"] == "empty_result"}
    last_use = {ref: i for i, step in enumerate(steps) for ref in step["inputs"]}
    for i, step in enumerate(steps):
        operands = [local.get(ref, masks.get(ref)) for ref in step["inputs"]]
        for j, ref in enumerate(step["inputs"]):
            if ref in empty and operands[j] is None:
                operands[j] = np.zeros(grid.shape, dtype=bool)
        step["omitted_inputs"] = [ref for ref, mask in zip(step["inputs"], operands)
                                  if mask is None or (ref in completed and ref in empty)]
        if ((step["op"] == "intersection" and any(x is None for x in operands)) or
                (step["op"] in ("limit_extent", "split_side", "keep_components_touching")
                 and operands[1] is None)):
            result["reason"] = "missing_reference_input"
            return result
        try:
            for j, ref in enumerate(step["inputs"]):
                if ref not in empty:
                    continue
                action = EMPTY_INPUTS[step["op"]][int(j > 0)]
                if action == "empty":
                    output = operands[j]
                    break
                if action == "block":
                    result["reason"] = "reference_excluded"
                    return result
            else:
                output = _apply_available(step, operands, grid)
        except UnsupportedGrid:
            result["reason"] = "unsupported_grid"
            return result
        except (ValueError, ArithmeticError):
            result["reason"] = "invalid_step"
            return result
        if output is not None:
            step["voxel_count"] = int(np.count_nonzero(output))
            if not step["voxel_count"]:
                empty.add(step["id"])
        if step["id"] in last_use:
            local[step["id"]] = output
        for ref in step["inputs"]:
            if last_use[ref] == i:
                local.pop(ref, None)
    if output is None or not step["voxel_count"]:
        result["reason"] = "empty_result"
        return result
    masks[structure["name"]] = output
    result.update(outcome="constructed_with_omissions" if omissions else "constructed",
                  voxel_count=step["voxel_count"], volume_cm3=grid.volume_cm3(output),
                  bounds_lps_mm=[point.tolist() for point in mask_bounds(output, grid.slices)])
    return result


def build(spec, grid, load, declarations=None):
    """Return (JSON-compatible record, named final masks). load(source) -> bool mask or None."""
    order = validate_spec(spec)
    embedded = spec.get("declarations", {})
    if declarations is None:
        declarations = {}
    if not isinstance(declarations, dict):
        raise ValueError("declarations must map input names to statuses")
    for key in embedded.keys() & declarations.keys():
        if embedded[key] != declarations[key]:
            raise ValueError(f"conflicting declarations for {key}")
    masks, inputs = resolve_inputs(spec["inputs"], load, {**embedded, **declarations})
    for name, mask in masks.items():
        if mask.shape != grid.shape or mask.dtype != bool:
            raise ValueError(f"expected Boolean source-grid mask for {name}")
    structures = {item["name"]: item for item in spec["structures"]}
    completed = {}
    for name in order:
        completed[name] = _construct(structures[name], spec, grid, masks, inputs, completed)
    # A planned companion may have failed during construction.
    for result in completed.values():
        annotations = result.get("annotations", {})
        group = annotations.get("part_of_target")
        if group and any(name not in masks for peer in group["companions"] for name in peer["outputs"]):
            group = dict(group, warnings=["target_part_missing"])
            result["annotations"] = dict(annotations, part_of_target=group)
    # A companion failure can be discovered after its consumer ran.
    for name in order:
        item = completed[name]
        annotations = item.get("annotations", {})
        targets = set(annotations.get("incomplete_targets", []))
        group = annotations.get("part_of_target")
        if group and group["warnings"]:
            targets.add(group["name"])
        partial = bool(item["omissions"] or item["truncated_inputs"])
        for step in item["steps"]:
            for ref in step["inputs"]:
                if ref in completed:
                    parent = completed[ref].get("annotations", {})
                    targets.update(parent.get("incomplete_targets", []))
                    partial |= parent.get("constructibility") == "partial"
        if partial or targets:
            item["annotations"] = dict(annotations, constructibility="partial")
            if targets:
                item["annotations"]["incomplete_targets"] = sorted(targets)
    source = grid.slices[0]
    record = {"schema": "rtsegmentator.target-result", "schema_version": "1.0",
              "engine_version": __version__, "spec_sha256": spec_hash(spec),
              "series_instance_uid": str(source.SeriesInstanceUID),
              "frame_of_reference_uid": str(source.FrameOfReferenceUID),
              "inputs": inputs, "structures": [completed[name] for name in structures]}
    if "evidence_verification" in spec:
        record["evidence_verification"] = spec["evidence_verification"]
    return record, {name: masks[name] for name in structures if name in masks}
