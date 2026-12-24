"""Reproductions of the resolver and export cases using synthetic shapes."""
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pydicom
import pytest

from build_targets import export
from guideline_registry import resolve
from rtstruct_geometry import dicom_grid
from target_engine.engine import build
from target_engine.geometry import Grid
from target_engine.spec import spec_hash
from test_guideline_protocol import SOURCES, always, case, conflict_protocol, pattern, protocol, schema, states
from test_guideline_protocol_evidence import check
from test_protocol_review import clip_protocol, review_case
from test_target_engine import synthetic_phantom
from test_target_export import synthetic_mask


def run(p, f=None):
    spec, plan = resolve(p, f or case(), SOURCES, states())
    schema("target-plan", plan)
    if spec:
        schema("target-spec", spec)
    return spec, plan


def exported(spec, tmp_path, synthetic_ct, *, edge=False, declarations=None):
    path = synthetic_mask(tmp_path)
    image = nib.load(path)
    _, affine, slices = dicom_grid(synthetic_ct, image)
    seed = np.asarray(image.dataobj, dtype=bool)
    second = np.zeros_like(seed)
    second[10:18, 8:13, 0 if edge else 4:8] = True
    result, masks = build(spec, Grid(slices), lambda s: seed if s["roi"] == "liver" else second, declarations)
    assert result["spec_sha256"] == spec_hash(spec)
    export(SimpleNamespace(output_dir=tmp_path, dicom=synthetic_ct, model_input=path), result, masks, affine)
    schema("target-result", result)
    ds = pydicom.dcmread(tmp_path / "targets.rtstruct.dcm")
    labels = {r.ROIName: r.ROIDescription for r in ds.StructureSetROISequence}
    assert result["evidence_verification"] == spec["evidence_verification"] == "absent"
    assert all("Unverified (absent)" in label for label in labels.values())
    return {s["name"]: s for s in result["structures"]}, labels


def link(first, other):
    for member, peer in ((first, other), (other, first)):
        member["part_of_target"] = {"name": "Combined shape", "with": [peer["name"]]}


@pytest.mark.parametrize("enabled,status", [(True, "included"), (False, "excluded"), ("unknown", "unresolved")])
def test_companion_export(enabled, status, synthetic_ct, tmp_path):
    p = protocol()
    shape, _, dot = p["volumes"]
    shape["include_when"] = always(shape)
    link(shape, dot)
    spec, plan = run(p, case(facts=dict(enabled=enabled)))
    group = plan["volumes"][0]["part_of_target"]
    assert group["companions"] == [dict(name="Dot", status=status,
                                        constructibility="none" if enabled is True else "unknown",
                                        outputs=[])]
    # Dot is drawn manually when enabled. An open answer leaves it undecided, not missing.
    assert group["warnings"] == (["target_part_missing"] if enabled is True else [])
    notices = [w for w in plan["warnings"] if w["code"].startswith("target_")]
    assert [w["code"] for w in notices] == {True: ["target_part_missing"], False: [],
                                            "unknown": ["target_parts_undecided"]}[enabled]
    if enabled == "unknown":
        assert notices[0]["message"] == ("Combined shape waits for answers. Not decided yet: Dot. "
                                         "A build now would leave it incomplete.")
    items, labels = exported(spec, tmp_path, synthetic_ct)
    # The build itself keeps the warning while the part is absent for either reason.
    assert items["Shape"]["annotations"]["part_of_target"] == dict(
        group, warnings=[] if enabled is False else ["target_part_missing"])
    assert labels["Shape"] == ("Unverified (absent)" if enabled is False else
                               "Partial: manual editing required; Combined shape incomplete; Unverified (absent)")
    del dot["part_of_target"]
    with pytest.raises(ValueError, match="inconsistent part_of_target"):
        check(p)


def test_companion_fails_at_build(synthetic_ct, tmp_path):
    p = protocol()
    shape, trim, _ = p["volumes"]
    link(shape, trim)
    trim["steps"][0]["inputs"] = ["sample"]
    spec, plan = run(p)
    assert not plan["volumes"][0]["part_of_target"]["warnings"]
    items, labels = exported(spec, tmp_path, synthetic_ct, declarations={"sample": "failed"})
    assert items["Shape"]["annotations"]["part_of_target"]["warnings"] == ["target_part_missing"]
    assert "Combined shape incomplete" in labels["Shape"]


@pytest.mark.parametrize("cause", ["omissions", "organ", "truncation"])
def test_degraded_export(cause, synthetic_ct, tmp_path):
    p = review_case("W28")
    organ = p["organs_at_risk"]["sample"]
    organ["source"]["roi"] = "spleen"
    organ["required"] = False
    if cause != "organ":
        del organ["rules_not_executed"]
    spec, plan = run(p)
    items, labels = exported(spec, tmp_path, synthetic_ct, edge=cause == "truncation",
                             declarations={"sample": "failed"} if cause == "omissions" else {})
    assert labels["Shape"] == "Partial: manual editing required; Unverified (absent)"
    if cause == "omissions":
        assert items["Shape"]["omissions"] == {"sample": "failed"}
        assert items["Shape"]["outcome"] == "constructed_with_omissions"
        assert "Sample" not in labels
    elif cause == "truncation":
        assert labels["Sample"] == labels["Shape"]
        assert items["Sample"]["truncated_inputs"] == items["Shape"]["truncated_inputs"] == ["sample"]
    else:
        assert plan["volumes"][0]["effective_constructibility"] == "partial"
        assert items["Shape"]["annotations"]["rules_not_executed"][0]["organ"] == "sample"


def test_conflict_and_questions():
    p = conflict_protocol()
    fact = p["facts"]["colour"]
    fact["note"] = "Check both readings."
    _, plan = run(p, dict(pattern(), facts={}))
    assert plan["source_conflicts"]["colour"]["rule_refs"] == fact["rule_refs"]
    assert plan["source_conflicts"]["colour"]["note"] == fact["note"]
    assert plan["unknown_facts"]["colour"] == dict(question=fact["question"], note=fact["note"])
    assert plan["unknown_facts"]["shapes"] == dict(question=p["facts"]["shapes"]["question"])


def test_selected_references():
    p = protocol("variants")
    v = p["volumes"][0]
    v["rule_refs"][0]["rule_id"] = "all-branches"
    v["variants"][0]["when"]["rule_refs"][0]["rule_id"] = "chosen-condition"
    spec, plan = run(p, case(protocol_id=p["id"], parameter_selections={}))
    grid, seed = synthetic_phantom()
    result, _ = build(spec, grid, lambda _: seed)
    for item in (plan["volumes"][0], spec["structures"][0], result["structures"][0]):
        assert {r["rule_id"] for r in item["rule_refs"]} == {"base", "chosen-condition", "on", "dot"}


@pytest.mark.parametrize("enabled", [False, "unknown"])
def test_organ_export_independent_of_operand(enabled, synthetic_ct, tmp_path):
    p = review_case("W28")
    organ = p["organs_at_risk"]["sample"]
    organ["source"]["roi"] = "spleen"
    shape = p["volumes"][0]
    organ["include_when"] = shape["include_when"]
    shape["include_when"] = always(shape)
    spec, plan = run(p, case(facts=dict(enabled=enabled)))
    assert plan["organs_at_risk"]["sample"]["unknown_facts"] == (["enabled"] if enabled == "unknown" else [])
    assert spec["structures"][0]["steps"][-1]["inputs"] == ["grow", "sample"]
    items, labels = exported(spec, tmp_path, synthetic_ct)
    assert set(items) == set(labels) == {"Shape"}


@pytest.mark.parametrize("op,inputs,status,reason", [
    ("union", ["Shape", "seed"], "included", None),
    ("intersection", ["Shape", "seed"], "excluded", "empty_after_exclusions"),
    ("preserve", ["Shape", "seed"], "excluded", "empty_after_exclusions"),
    ("subtract", ["Shape", "seed"], "excluded", "empty_after_exclusions"),
    ("subtract", ["seed", "Shape"], "included", None),
    ("limit_extent", ["seed", "Shape"], "blocked", "reference_excluded"),
    ("limit_extent", ["Shape", "seed"], "excluded", "empty_after_exclusions"),
    ("union", ["Shape"], "excluded", "all_operands_excluded"),
])
@pytest.mark.parametrize("wrap", [False, True])
def test_direct_and_wrapped_exclusions(op, inputs, status, reason, wrap):
    p = protocol()
    shape, trim, _ = p["volumes"]
    refs = [dict(trim["rule_refs"][0], quote="Use the upper edge.")]
    trim["include_when"] = always(trim)
    trim["steps"] = []
    if wrap:
        trim["steps"].append(dict(id="wrap", op="union", inputs=["Shape"], rule_refs=shape["rule_refs"]))
        previous = "wrap"
        if op == "preserve":
            trim["steps"].append(dict(id="edit", op="subtract", inputs=["wrap", "sample"],
                                      rule_refs=shape["rule_refs"]))
            previous = "edit"
        inputs = [previous if k == "Shape" else k for k in inputs]
    extra = dict(border="superior", border_clause="upper edge", landmark="centroid") if op == "limit_extent" else {}
    trim["steps"].append(dict(id="output", op=op, inputs=inputs, rule_refs=refs, **extra))
    spec, plan = run(p, case(facts=dict(enabled=False)))
    decision = plan["volumes"][1]
    assert (decision["status"], decision.get("reason")) == (status, reason)
    assert shape["rule_refs"][0] not in decision["rule_refs"]
    if status == "included":
        assert spec["structures"][0]["rule_refs"] == decision["rule_refs"]
        assert spec["structures"][0]["steps"] == [dict(id="output", op="union", inputs=["seed"],
                                                     dropped_operands=["wrap" if wrap else "Shape"])]


def test_clip_report_and_direction():
    p = clip_protocol("inferior", "Starts", "border_orientation")
    spec, plan = run(p)
    clip, = plan["clip_borders"]
    assert clip == dict(volume="Trimmed", step="cut", border="inferior", landmark="superior",
                        offset=p["volumes"][1]["steps"][0]["offset"], evidence_mode="manual")
    assert plan["manual_evidence"][0]["reason_code"] == "border_orientation"
    assert any("10 mm toward superior of the landmark" in k
               for k in spec["structures"][1]["annotations"]["parameters"])


def test_conflict_blocks_organ_only():
    p = protocol()
    fact = conflict_protocol()["facts"]["colour"]
    p["additional_sources"] = ["synthetic-new"]
    p["facts"]["colour"] = fact
    organ = p["organs_at_risk"]["sample"]
    organ["include_when"] = dict(equals=dict(fact="colour", value="red"), rule_refs=fact["rule_refs"])
    p["volumes"][2]["include_when"] = dict(equals=dict(fact="colour", value="blue"), rule_refs=fact["rule_refs"])
    spec, plan = run(p)
    assert plan["source_conflicts"]["colour"]["value"] == "unknown"
    assert plan["organs_at_risk"]["sample"]["unknown_facts"] == ["colour"]
    assert "sample" not in spec["inputs"]
    assert {s["name"] for s in spec["structures"]} == {"Shape", "Trimmed"}


def test_unqualified_offset_direction():
    p = clip_protocol("inferior", "Starts", "border_orientation")
    step = p["volumes"][1]["steps"][0]
    step["rule_refs"][0]["quote"] = "Starts 1 cm above the upper border of the marker"
    step["offset"].pop("qualifier")
    step["offset"]["clauses"] = ["1 cm above"]
    spec, _ = run(p)
    assert any("10 mm toward superior of the landmark" in k
               for k in spec["structures"][1]["annotations"]["parameters"])


def test_unresolved_common_rules():
    p = protocol("variants")
    volume = p["volumes"][0]
    shared = dict(reason="Check the dot.", anatomy="dot", rule_refs=volume["rule_refs"])
    for branch in volume["variants"]:
        branch["constructibility"] = "partial"
        branch["rules_not_executed"] = [shared, dict(shared, reason=branch["id"])]
    spec, plan = run(p, case(protocol_id=p["id"], facts={}, basis={}, parameter_selections={}))
    decision = plan["volumes"][0]
    assert decision["status"] == "unresolved" and decision["unknown_facts"] == ["enabled"]
    assert decision["common_manual_rules"] == [shared]
    assert not decision["outputs"]
    assert not spec or all(s["name"] != volume["name"] for s in spec["structures"])


def test_selected_inputs_and_borders():  # M-01 M-02
    from copy import deepcopy
    p = protocol("variants")
    v = p["volumes"][0]
    p["anatomy"]["spare"] = deepcopy(p["anatomy"]["seed"])
    p["anatomy"]["spare"]["source"] = dict(kind="supplied_rtstruct", roi="Spare")
    for branch, key, direction in zip(v["variants"], ("seed", "spare"), ("superior", "inferior")):
        relation = "above" if direction == "superior" else "below"
        refs = [dict(branch["rule_refs"][0], quote=f"{direction} border: cut 1 cm {relation} the marker.")]
        branch["steps"] = [dict(id="cut", op="limit_extent", inputs=[key, key], border=direction,
                                border_clause=direction + " border", landmark=direction, rule_refs=refs,
                                offset=dict(toward=direction, unit="cm", value=1,
                                            clauses=["1 cm " + relation], rule_refs=refs),
                                evidence_check=dict(mode="manual", reason_code="border_orientation",
                                                    note="Check the border and the marker separately."))]
    extra = dict(deepcopy(v), name="Excluded", include_when=v["variants"][1]["when"])
    extra.pop("variants")
    extra.update(steps=v["variants"][1]["steps"], constructibility="full", rules_not_executed=[])
    p["volumes"].append(extra)
    spec, plan = run(p, case(protocol_id=p["id"], parameter_selections={}))
    assert "spare" not in spec["inputs"]
    assert [(r["volume"], r["variant"], r["border"]) for r in plan["clip_borders"]] == [
        ("Shape", "on", "superior")]
    grid, seed = synthetic_phantom()
    loaded = []
    result, _ = build(spec, grid, lambda s: loaded.append(s["roi"]) or seed)
    assert "Spare" not in loaded and "spare" not in result["inputs"]


def test_deciding_branch_and_exclusion():  # M-03a M-03b
    p = protocol("pattern")
    branches = p["volumes"][0]["include_when"]["any"]
    for key, branch in zip(("colour-rule", "circle-rule"), branches):
        branch["rule_refs"][0]["rule_id"] = key
    spec, _ = run(p, dict(pattern(), facts=dict(colour="red", shapes=[])))
    ids = {ref["rule_id"] for s in spec["structures"] for ref in s["rule_refs"]}
    assert "colour-rule" in ids and "circle-rule" not in ids
    p = protocol()
    trim = p["volumes"][1]
    trim["include_when"] = always(trim)
    trim["steps"] = [dict(id="remove", op="subtract", inputs=["seed", "Shape"], rule_refs=trim["rule_refs"])]
    spec, _ = run(p, case(facts=dict(enabled=False)))
    grid, seed = synthetic_phantom()
    result, masks = build(spec, grid, lambda s: seed)
    np.testing.assert_array_equal(masks["Trimmed"], seed)
    for doc in (spec, result):
        assert doc["structures"][0]["annotations"]["dropped_operands"] == ["Shape"]
        assert doc["structures"][0]["steps"][0]["op"] == "union"
        assert doc["structures"][0]["steps"][0]["dropped_operands"] == ["Shape"]


@pytest.mark.parametrize("partial", [False, True])
def test_derived_target_and_provenance(tmp_path, synthetic_ct, partial):  # M-04 M-05
    p = protocol()
    shape, trim, dot = p["volumes"]
    link(shape, dot)
    if partial:
        shape.update(constructibility="partial", rules_not_executed=[
            dict(dot["rules_not_executed"][0], anatomy="seed")])
    else:
        assert shape["constructibility"] == "full"
    trim.update(constructibility="full", rules_not_executed=[])
    spec, plan = run(p)
    items, labels = exported(spec, tmp_path, synthetic_ct)
    for entry in (spec["structures"][1], items["Trimmed"]):
        a = entry["annotations"]
        assert a["incomplete_targets"] == ["Combined shape"] and a["constructibility"] == "partial"
        if partial:
            rule, = a["rules_not_executed"]
            assert rule["volume"] == "Shape" and rule["anatomy"] == "seed"
    assert plan["volumes"][1]["effective_constructibility"] == "partial"
    assert labels["Trimmed"].startswith("Partial") and "Combined shape incomplete" in labels["Trimmed"]


@pytest.mark.parametrize("partial", [False, True])
def test_export_evidence(tmp_path, synthetic_ct, partial):  # M-06 V-06
    from test_guideline_protocol_evidence import literal, manual
    p = literal("Use at least 1 mm without dots.", "at least 1 mm", 1, qualifier="minimum",
                evidence_check=manual("negation_not_applicable"))
    if not partial:
        p["volumes"][1].update(constructibility="full", rules_not_executed=[])
    spec, _ = run(p)
    items, labels = exported(spec, tmp_path, synthetic_ct)
    label = labels["Trimmed"]
    assert label.startswith("Partial") == partial
    assert "minimum" in label and "manual evidence" in label
    assert len(label) <= 1024 and "Unverified (absent)" in label
    ann = items["Trimmed"]["annotations"]
    assert ann["manual_evidence"][0]["note"] == manual("negation_not_applicable")["note"]
    assert ann["qualified_distances"][0]["value_mm"] == 1


def test_spelled_option_export(tmp_path, synthetic_ct):  # M-06
    from test_guideline_protocol_evidence import manual, parameter
    p = parameter("Expand by one or two mm.", "one or two", options=[1, 2],
                  evidence_check=manual("spelled_number"))
    spec, plan = run(p)
    assert plan["manual_evidence"][0]["parameter"] == "size"
    items, labels = exported(spec, tmp_path, synthetic_ct)
    assert "manual evidence" in labels["Shape"] and "Partial" not in labels["Shape"]
    assert items["Shape"]["annotations"]["manual_evidence"][0]["reason_code"] == "spelled_number"
    p["parameters"]["size"]["options"] = [1, 3]
    with pytest.raises(ValueError, match="option numbers"):
        check(p)


def test_empty_structure_in_union(tmp_path, synthetic_ct):  # M-07
    p = protocol()
    shape, trim, _ = p["volumes"]
    shape["steps"].append(dict(id="clear", op="subtract", inputs=["grow", "grow"], rule_refs=shape["rule_refs"]))
    trim.update(constructibility="full", rules_not_executed=[],
                steps=[dict(id="join", op="union", inputs=["seed", "Shape"], rule_refs=trim["rule_refs"])])
    spec, _ = run(p)
    items, labels = exported(spec, tmp_path, synthetic_ct)
    assert items["Shape"]["reason"] == "empty_result"
    assert items["Trimmed"]["outcome"] == "constructed_with_omissions"
    assert items["Trimmed"]["omissions"] == {"Shape": "empty_result"}
    assert items["Trimmed"]["steps"][0]["omitted_inputs"] == ["Shape"]
    assert labels["Trimmed"].startswith("Partial")
