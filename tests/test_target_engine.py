"""Synthetic target graphs, failure isolation and patient-coordinate phantoms."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import jsonschema
import numpy as np
import pytest

from target_engine.engine import build as engine_build
from target_engine.geometry import Grid
from target_engine.inputs import DECLARATIONS, mask_status
from target_engine.spec import SpecError, spec_hash, validate_spec


def synthetic_schema(kind, document):
    path = Path(__file__).parents[1] / "schemas" / f"target-{kind}-1.0.schema.json"
    schema = json.loads(path.read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.Draft202012Validator(schema).validate(document)


def build(spec, *args, **kwargs):
    result = engine_build(spec, *args, **kwargs)
    synthetic_schema("spec", spec)
    return result


def synthetic_input(name, required=True):
    return {"source": {"kind": "model", "task": "synthetic_task", "roi": name}, "required": required}


def synthetic_structure(name, *steps, kind="CTV"):
    return dict(name=name, steps=list(steps), role="synthetic_role", dicom_type=kind,
                rule_refs=[dict(source_id="synthetic_source", locator="synthetic_locator")])


def synthetic_step(key, op, *inputs, **params):
    return dict(id=key, op=op, inputs=list(inputs), **params)


def synthetic_spec(*structures):
    return dict(schema="rtsegmentator.target-spec", schema_version="1.0",
                inputs={"synthetic_seed": synthetic_input("synthetic_seed")}, structures=list(structures))


def synthetic_phantom(signs=(1, 1, 1), gaps=None):
    x, y, z = signs
    slices = [SimpleNamespace(Columns=11, Rows=13, ImageOrientationPatient=[x, 0, 0, 0, y, 0],
                              ImagePositionPatient=[-5*x, -6*y, z*k], PixelSpacing=[1, 1],
                              SeriesInstanceUID="2.25.10", FrameOfReferenceUID="2.25.20")
              for k in (gaps if gaps is not None else range(-8, 9, 2))]
    grid = Grid(slices)
    seed = np.zeros(grid.shape, bool)
    seed[5+x, 6-y, 4+z] = True
    return grid, seed


def test_synthetic_patient_positions():
    spec = synthetic_spec(synthetic_structure("synthetic_target",
        synthetic_step("grow", "expand", "synthetic_seed", left_mm=3, right_mm=2, anterior_mm=2,
                       posterior_mm=4, superior_mm=5, inferior_mm=3),
        synthetic_step("cut", "limit_extent", "grow", "synthetic_seed",
                       direction="anterior", landmark="posterior", offset_mm=-1)))
    synthetic_schema("spec", spec)
    sets = []
    for signs in ((1, 1, 1), (-1, 1, -1), (-1, -1, 1), (1, 1, -1)):
        grid, seed = synthetic_phantom(signs)
        record, outputs = build(spec, grid, lambda source: seed)
        points = np.argwhere(outputs["synthetic_target"])
        sets.append(set(map(tuple, (points - [5, 6, 4]) * signs * [1, 1, 2])))
        assert record["structures"][0]["bounds_lps_mm"] == [[-1., -3., 0.], [4., 0., 6.]]
    assert sets[0] == sets[1] == sets[2] == sets[3]


def test_synthetic_preserve_and_dependencies():
    grid, seed = synthetic_phantom()
    barrier = np.ones_like(seed)
    spec = synthetic_spec(
        synthetic_structure("synthetic_child", synthetic_step("copy", "union", "synthetic_target")),
        synthetic_structure("synthetic_target",
            synthetic_step("edit", "subtract", "synthetic_seed", "synthetic_barrier"),
            synthetic_step("restore", "preserve", "edit", "synthetic_seed")))
    spec["inputs"]["synthetic_barrier"] = synthetic_input("synthetic_barrier")
    record, masks = build(spec, grid, lambda s: seed if s["roi"] == "synthetic_seed" else barrier)
    synthetic_schema("result", record)
    assert all(s["truncated_inputs"] == ["synthetic_barrier"] for s in record["structures"])
    assert record["inputs"]["synthetic_barrier"]["status"] == "truncated_at_field_edge"
    assert [s["voxel_count"] for s in record["structures"][1]["steps"]] == [0, 0]
    assert not masks and all(item["reason"] == "empty_result" for item in record["structures"])


@pytest.mark.parametrize("declaration", [None, *DECLARATIONS])
def test_synthetic_omissions(declaration):
    grid, seed = synthetic_phantom()
    spec = synthetic_spec(
        synthetic_structure("synthetic_missing", synthetic_step("join", "union", "synthetic_required")),
        synthetic_structure("synthetic_partial",
            synthetic_step("grow", "expand", "synthetic_optional", margin_mm=3),
            synthetic_step("clip", "subtract", "synthetic_seed", "grow")),
        synthetic_structure("synthetic_derived", synthetic_step("copy", "union", "synthetic_partial")),
        synthetic_structure("synthetic_empty", synthetic_step("clear", "subtract", "synthetic_seed", "synthetic_seed")))
    spec["inputs"].update(synthetic_required=synthetic_input("synthetic_required"),
                          synthetic_optional=synthetic_input("synthetic_optional", False))
    spec["inputs"]["synthetic_seed"]["alternatives"] = [synthetic_input("synthetic_alt")["source"]]
    declarations = {"synthetic_optional": declaration} if declaration else {}
    record, masks = build(spec, grid, lambda s: seed if s["roi"] == "synthetic_alt" else np.zeros_like(seed),
                          declarations)
    synthetic_schema("result", record)
    assert record["inputs"]["synthetic_seed"]["source"]["roi"] == "synthetic_alt"
    assert record["inputs"]["synthetic_required"]["status"] == "not_found"
    missing, partial, child, empty = record["structures"]
    assert missing["outcome"] == "not_constructed" and missing["reason"] == "missing_required_input"
    assert missing["missing_required"] == ["synthetic_required"]
    for item in (partial, child):
        assert item["outcome"] == "constructed_with_omissions"
        assert item["omissions"] == {"synthetic_optional": declaration or "not_found"}
        np.testing.assert_array_equal(masks[item["name"]], seed)
    assert empty["reason"] == "empty_result"


def test_synthetic_status_edges():
    for axis in range(3):
        for end in (0, -1):
            mask = np.zeros((3, 3, 3), bool)
            assert mask_status(mask) == "not_found"
            mask[1, 1, 1] = True
            assert mask_status(mask) == "segmented"
            np.moveaxis(mask, axis, 0)[end] = True
            assert mask_status(mask) == "truncated_at_field_edge"


def test_synthetic_isolated_grid_and_step_failures():
    grid, seed = synthetic_phantom(gaps=[-8, -6, -4, -2, 0, 2, 4, 6, 10])
    spec = synthetic_spec(
        synthetic_structure("synthetic_grow", synthetic_step("grow", "expand", "synthetic_seed", margin_mm=2)),
        synthetic_structure("synthetic_bad",
            synthetic_step("none", "subtract", "synthetic_seed", "synthetic_seed"),
            synthetic_step("cut", "split_side", "synthetic_seed", "none", side="left")),
        synthetic_structure("synthetic_ok", synthetic_step("copy", "union", "synthetic_seed")))
    record, masks = build(spec, grid, lambda s: seed)
    assert [s["reason"] for s in record["structures"]] == ["unsupported_grid", "reference_excluded", None]
    assert set(masks) == {"synthetic_ok"}


@pytest.mark.parametrize("change,path", [
    ({"op": "eval"}, ".op"), ({"margin": 1}, ".margin"), ({"margin_mm": -1}, ".margin_mm"),
    ({"margin_mm": True}, ".margin_mm"), ({"arbitrary": 0}, ".arbitrary"),
    ({"inputs": ["dangling"]}, ".inputs[0]"), ({"inputs": ["synthetic_b"]}, ".inputs[0]"),
    ({"inputs": ["synthetic_a"]}, ".inputs[0]")])
def test_synthetic_invalid_graph(change, path):
    spec = synthetic_spec(
        synthetic_structure("synthetic_a", synthetic_step("grow", "expand", "synthetic_seed", margin_mm=1)),
        synthetic_structure("synthetic_b", synthetic_step("copy", "union", "synthetic_a")))
    validate_spec(spec)
    synthetic_schema("spec", spec)
    step = spec["structures"][0]["steps"][0]
    if "margin" in change:
        del step["margin_mm"]
    step.update(change)
    with pytest.raises(SpecError) as error:
        validate_spec(spec)
    assert ".steps[0]" + path in str(error.value)
    if "inputs" not in change:
        with pytest.raises(jsonschema.ValidationError):
            synthetic_schema("spec", spec)


def test_synthetic_preserve_must_be_final():
    spec = synthetic_spec(synthetic_structure("synthetic_target",
        synthetic_step("add", "preserve", "synthetic_seed", "synthetic_seed"),
        synthetic_step("copy", "union", "add")))
    with pytest.raises(SpecError, match="preserve must be final"):
        validate_spec(spec)
    reordered = dict(reversed(list(deepcopy(spec).items())))
    assert spec_hash(spec) == spec_hash(reordered)


def test_synthetic_preserve_missing_subject():
    grid, seed = synthetic_phantom()
    spec = synthetic_spec(synthetic_structure("synthetic_target",
        synthetic_step("restore", "preserve", "synthetic_absent", "synthetic_seed")))
    spec["inputs"]["synthetic_absent"] = synthetic_input("synthetic_absent", False)
    record, masks = build(spec, grid, lambda s: seed if s["roi"] == "synthetic_seed" else None)
    assert record["structures"][0]["reason"] == "empty_result"
    assert not masks


def test_synthetic_tie_respects_patient_coordinates():
    spec = synthetic_spec(synthetic_structure("synthetic_target",
        synthetic_step("filter", "keep_largest_component", "synthetic_seed")))
    for signs in ((1, 1, 1), (-1, 1, -1), (-1, -1, 1), (1, 1, -1)):
        grid, seed = synthetic_phantom(signs)
        seed |= seed[::-1, :, :]
        record, _ = build(spec, grid, lambda s: seed)
        assert record["structures"][0]["bounds_lps_mm"] == [[-1., -1., 2.]] * 2


def test_synthetic_documentation_example():
    import re
    page = Path(__file__).parents[1] / "docs" / "target-construction.md"
    _, declarations, spec = [json.loads(block) for block in re.findall(r"```json\n(.*?)\n```",
                                                                       page.read_text(), re.S)]
    grid, seed = synthetic_phantom()
    synthetic_schema("spec", spec)
    record, masks = build(spec, grid, lambda s: seed, declarations)
    synthetic_schema("result", record)
    assert record["structures"][0]["outcome"] == "constructed_with_omissions"
    x, y, z = np.indices(seed.shape)
    expected = (x-6)**2 + (y-5)**2 + (2*(z-5))**2 <= 9
    np.testing.assert_array_equal(masks["synthetic_target"], expected)
    assert record["structures"][0]["omissions"] == declarations


@pytest.mark.parametrize("op,params", [
    ("limit_extent", dict(direction="superior", landmark="centroid")),
    ("split_side", dict(side="right")), ("keep_components_touching", {}),
    ("intersection", {}), ("subtract", {}), ("union", {}), ("preserve", {}), ("slicewise_hull", {})])
def test_synthetic_missing_reference(op, params):
    grid, seed = synthetic_phantom()
    spec = synthetic_spec(
        synthetic_structure("synthetic_parent",
            synthetic_step("synthetic_action", op, "synthetic_seed", "synthetic_optional", **params)),
        synthetic_structure("synthetic_child",
            synthetic_step("synthetic_copy", "union", "synthetic_parent", "synthetic_seed")))
    spec["inputs"]["synthetic_optional"] = synthetic_input("synthetic_optional", False)
    record, masks = build(spec, grid, lambda s: seed if s["roi"] == "synthetic_seed" else None)
    synthetic_schema("result", record)
    parent, child = record["structures"]
    assert parent["steps"][0]["omitted_inputs"] == ["synthetic_optional"]
    skipped = parent["outcome"] == "not_constructed"
    assert child["steps"][0]["omitted_inputs"] == (["synthetic_parent"] if skipped else [])
    if skipped:
        assert child["omissions"]["synthetic_parent"] == "not_constructed"
    for item in (parent, child):
        if item is child or op in ("subtract", "union", "preserve", "slicewise_hull"):
            assert item["outcome"] == "constructed_with_omissions"
            np.testing.assert_array_equal(masks[item["name"]], seed)
        else:
            assert item["outcome"] == "not_constructed"
            assert item["reason"] == "missing_reference_input"
            assert item["steps"][0]["voxel_count"] is None
            assert item["name"] not in masks


def test_synthetic_missing_intersection_branch():
    grid, seed = synthetic_phantom()
    spec = synthetic_spec(synthetic_structure("synthetic_target",
        synthetic_step("synthetic_branch", "union", "synthetic_optional"),
        synthetic_step("synthetic_join", "intersection", "synthetic_branch", "synthetic_seed")))
    spec["inputs"]["synthetic_optional"] = synthetic_input("synthetic_optional", False)
    record, masks = build(spec, grid, lambda s: seed if s["roi"] == "synthetic_seed" else None)
    item = record["structures"][0]
    assert not masks and item["reason"] == "missing_reference_input"
    assert [step["omitted_inputs"] for step in item["steps"]] == [["synthetic_optional"], ["synthetic_branch"]]


@pytest.mark.parametrize("field", ["input", "structure"])
def test_synthetic_invalid_names(field):
    spec = synthetic_spec(synthetic_structure("synthetic_target",
        synthetic_step("synthetic_copy", "union", "synthetic_seed")))
    for char in [*map(chr, range(128, 160)), "α", "\n", "\x7f"]:
        name = "synthetic_" + char + "_name"
        if field == "input":
            spec["inputs"][name] = synthetic_input("synthetic_unused")
        else:
            spec["structures"][0]["name"] = name
        with pytest.raises(SpecError):
            validate_spec(spec)
        with pytest.raises(jsonschema.ValidationError):
            synthetic_schema("spec", spec)
        spec["inputs"].pop(name, None)


def test_synthetic_unused_step():
    spec = synthetic_spec(synthetic_structure("synthetic_target",
        synthetic_step("synthetic_dead", "union", "synthetic_seed"),
        synthetic_step("synthetic_final", "union", "synthetic_seed")))
    with pytest.raises(SpecError, match=r"steps\[0\].id: unused step output"):
        validate_spec(spec)


def test_synthetic_axis_schema_agreement():
    pairs = [("left", "right"), ("anterior", "posterior"), ("superior", "inferior")]
    for axis in pairs:
        for direction in axis:
            for landmark in ["centroid", *sum(pairs, ())]:
                spec = synthetic_spec(synthetic_structure("synthetic_é",
                    synthetic_step("synthetic_cut", "limit_extent", "synthetic_seed", "synthetic_seed",
                                   direction=direction, landmark=landmark)))
                spec["inputs"]["synthetic_unused"] = synthetic_input("synthetic_unused")
                if landmark == "centroid" or landmark in axis:
                    validate_spec(spec)
                    synthetic_schema("spec", spec)
                else:
                    with pytest.raises(SpecError, match="landmark"):
                        validate_spec(spec)
                    with pytest.raises(jsonschema.ValidationError):
                        synthetic_schema("spec", spec)


def test_synthetic_tilt_reason():
    grid, seed = synthetic_phantom()
    grid.origins[-1, 0] += .0101
    spec = synthetic_spec(synthetic_structure("synthetic_target",
        synthetic_step("synthetic_grow", "expand", "synthetic_seed", margin_mm=3)))
    record, outputs = build(spec, grid, lambda source: seed)
    assert not outputs and record["structures"][0]["reason"] == "unsupported_grid"


def test_embedded_declarations():
    grid, seed = synthetic_phantom()
    spec = synthetic_spec(synthetic_structure("Target", synthetic_step("copy", "union", "synthetic_seed")))
    spec["declarations"] = {"synthetic_seed": "anatomically_absent"}
    for external in [None, spec["declarations"]]:
        record, masks = build(spec, grid, lambda _: seed, external)
        assert not masks and record["inputs"]["synthetic_seed"]["status"] == "anatomically_absent"
    with pytest.raises(ValueError, match="conflicting"):
        build(spec, grid, lambda _: seed, {"synthetic_seed": "failed"})
    for bad in ({"missing": "failed"}, {"synthetic_seed": "segmented"}):
        with pytest.raises(SpecError):
            validate_spec(dict(spec, declarations=bad))


def test_annotation_fields():
    grid, seed = synthetic_phantom()
    item = synthetic_structure("Target", synthetic_step("copy", "union", "synthetic_seed"))
    item["rule_refs"][0].update(quote="Extend the ‘café’ shape.", rule_id="test")
    item["annotations"] = dict(variant="on", parameters={"width": 1}, alternative_of="Base",
                               constructibility="partial", protocol_id="test",
                               rules_not_executed=[dict(reason="edit", rule_refs=item["rule_refs"])])
    spec = synthetic_spec(item)
    record, _ = build(spec, grid, lambda _: seed)
    synthetic_schema("result", record)
    assert record["structures"][0]["annotations"] == item["annotations"]
    assert record["structures"][0]["rule_refs"] == item["rule_refs"]
    for bad in (dict(extra=True), dict(constructibility="none"), dict(parameters={"w": "x"})):
        item["annotations"] = bad
        with pytest.raises(SpecError):
            validate_spec(spec)


@pytest.mark.parametrize("wrap", [True, False])
@pytest.mark.parametrize("op,inputs,reason", [
    ("preserve", ["gone", "synthetic_seed"], "empty_result"),
    ("subtract", ["synthetic_seed", "gone"], None),
    ("intersection", ["gone", "synthetic_seed"], "empty_result"),
    ("union", ["synthetic_seed", "gone"], None),
    ("limit_extent", ["synthetic_seed", "gone"], "reference_excluded"),
    ("limit_extent", ["gone", "synthetic_seed"], "empty_result"),
])
def test_computed_empty_operands(wrap, op, inputs, reason):
    grid, seed = synthetic_phantom()
    extra = dict(direction="inferior", landmark="centroid") if op == "limit_extent" else {}
    empty = synthetic_step("gone" if wrap else "edit", "subtract", "synthetic_seed", "synthetic_seed")
    last = synthetic_step("final", op, *inputs, **extra)
    if wrap:
        spec = synthetic_spec(synthetic_structure("output", empty, last))
    else:
        spec = synthetic_spec(synthetic_structure("gone", empty), synthetic_structure("output", last))
    result, masks = build(spec, grid, lambda _: seed)
    assert result["structures"][-1]["reason"] == reason
    assert ("output" in masks) == (reason is None)
