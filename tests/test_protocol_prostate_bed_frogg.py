"""FROGG 2025, Tables 6 and 7. Synthetic CT and contours only."""
import re
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
import pytest

from guideline_registry import currency_state, resolve, validate_protocol
from guideline_registry.protocol_schema import check_schema, read_json
from guideline_registry.quotations import read_protocol
from quotation_texts import needs_texts
from test_target_engine import synthetic_spec, synthetic_step, synthetic_structure
from test_target_export import synthetic_run
from target_engine.spec import spec_hash
from target_planning import public

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "guidelines"
ID = "prostate-bed-frogg-2025"
PROTOCOL = read_protocol(DATA / "protocols" / f"{ID}.json")
SOURCES = read_json(DATA / "sources.json")
VOCABULARY = read_json(DATA / "facts.json")
CURRENCY = currency_state("2026-12-16", data=DATA)
RULES = next((p / "guideline_rules" for p in (ROOT, *ROOT.parents)
              if (p / "guideline_rules/frogg25m.json").is_file()), None)
if "GUIDELINE_RULES_DIR" in os.environ:
    RULES = Path(os.environ["GUIDELINE_RULES_DIR"])


MARGINS = dict(lower_margin=5, upper_ap=7, upper_remaining=6, nodal_margin=5)


def plan_for(margins=None, **facts):
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                protocol_id=ID, facts=facts, parameter_selections=margins or {})
    spec, plan = resolve(PROTOCOL, case, SOURCES, CURRENCY, vocabulary=VOCABULARY)
    check_schema(plan, "target-plan")
    return spec, plan


@needs_texts
@pytest.mark.skipif(RULES is None, reason="Private quotation index absent")
def test_index():
    report = validate_protocol(PROTOCOL, rules_dir=RULES)
    assert report["zero_distances"] == report["qualified_distances"] == []
    assert report["notes"] == report["clip_borders"] == []
    assert len(report["review_sheet"]) == 8
    assert {entry["field"] for entry in report["manual_evidence"]} == {
        "left_mm", "right_mm", "superior_mm", "inferior_mm"}


# Each state string follows GTV, CTV_Bed, CTV_Nodes, PTV_Bed, PTV_Nodes.
STATES = {"M": "to be drawn manually", "E": "not indicated by the answers given",
          "I": "included", "U": "unresolved"}
GUIDANCE = ("daily_split", "daily_other", "other_guidance")
TABLE = [
    (False, False, False, "EMEIE", "EMEME", "EMEME"),
    (False, False, True,  "EMMII", "EMMMI", "EMMMI"),
    (False, True,  False, "EMMII", "EMMMI", "EMMMI"),
    (False, True,  True,  "EMMII", "EMMMI", "EMMMI"),
    (True,  False, False, "MMEIE", "MMEME", "MMEME"),
    (True,  False, True,  "MMMII", "MMMMI", "MMMMI"),
    (True,  True,  False, "MMMII", "MMMMI", "MMMMI"),
    (True,  True,  True,  "MMMII", "MMMMI", "MMMMI"),
]


def check_states(plan, expected):
    assert [v["name"] for v in plan["volumes"]] == [
        "GTV", "CTV_Bed", "CTV_Nodes", "PTV_Bed", "PTV_Nodes"]
    assert [v["state"] for v in plan["volumes"]] == [STATES[s] for s in expected]


@pytest.mark.parametrize("gross,positive,elective,split,daily,other", TABLE)
def test_every_assignment(gross, positive, elective, split, daily, other):
    for guidance, expected in zip(GUIDANCE, (split, daily, other), strict=True):
        _, plan = plan_for(MARGINS, macroscopic_disease=gross, salvage_positive=positive,
                           elective_field=elective, bed_guidance=guidance)
        assert not plan["unknown_facts"]
        check_states(plan, expected)


def reader_strings(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key not in {"quote", "locator"}:
                yield from reader_strings(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from reader_strings(value)
    elif isinstance(obj, str):
        yield obj


def test_questions_and_borders():
    spec, plan = plan_for()
    assert spec is None
    check_states(plan, "UMUUU")
    facts = PROTOCOL["facts"]
    assert set(plan["unknown_facts"]) == set(facts) == {
        "macroscopic_disease", "salvage_positive", "elective_field", "bed_guidance"}
    for key, fact in facts.items():
        assert plan["unknown_facts"][key]["question"] == fact["question"]
        if "values" in fact:
            assert set(fact["values"]) == set(fact["labels"]) == set(GUIDANCE)
            assert all(label.strip() for label in fact["labels"].values())
    for obj in (PROTOCOL, plan):
        assert not any(re.search(r"\bL\d+|frogg25\.txt|—", s) for s in reader_strings(obj))
    borders = plan["volumes"][1]["rules_not_executed"]
    assert len(borders) == 5
    assert {"frogg25-008", "frogg25-009", "frogg25-021"} <= {
        ref["rule_id"] for ref in borders[2]["rule_refs"]}
    _, plan = plan_for(salvage_positive=True, bed_guidance="daily_split")
    assert set(plan["unknown_facts"]) == {"macroscopic_disease"}
    assert set(plan["volumes"][3]["unresolved_parameters"]) == set(MARGINS) - {"nodal_margin"}


def test_checked_expansions(synthetic_ct, tmp_path):
    spec, plan = plan_for(MARGINS, macroscopic_disease=True, salvage_positive=True,
                          elective_field=False, bed_guidance="daily_split")
    seed = synthetic_spec(
        synthetic_structure("CTV_Nodes", synthetic_step("copy", "union", "synthetic_seed")),
        *(synthetic_structure("CTV_Bed_" + part, synthetic_step(
            "cut", "limit_extent", "synthetic_seed", "synthetic_seed",
            direction=direction, landmark="centroid"))
          for part, direction in (("Lower", "inferior"), ("Upper", "superior"))))
    output, _, _ = synthetic_run(synthetic_ct, tmp_path, seed)
    supplied = tmp_path / "supplied.dcm"
    (output / "targets.rtstruct.dcm").replace(supplied)
    # The export helper rejects "Patient" even within the quotation in statement 6.3.
    assert spec_hash(spec) == plan["spec_sha256"]
    spec = public(spec, False)
    output, raw, stdout = synthetic_run(synthetic_ct, tmp_path, spec, "--rtstruct", supplied)
    gate = json.loads(stdout.splitlines()[-1])
    assert gate["valid"] and gate["rois"] == 2
    assert all(v["roundtrip_dice"] == 1 for v in gate["physical_roundtrip"].values())
    result = json.loads(raw)
    assert result["spec_sha256"] == spec_hash(spec)
    assert result["evidence_verification"] == "verified"
    ds = pydicom.dcmread(output / "targets.rtstruct.dcm")
    assert {roi.ROIName for roi in ds.StructureSetROISequence} == {"PTV_Bed", "PTV_Nodes"}
    assert all(obs.RTROIInterpretedType == "PTV" for obs in ds.RTROIObservationsSequence)
    bed, nodes = result["structures"]
    assert bed["annotations"]["constructibility"] == "partial"
    assert nodes["annotations"]["constructibility"] == "full"
    # Voxel centres in mm. The supplied bed divides between slices 5 and 6.
    x, y, z = np.indices((32, 32, 12))
    dx = np.maximum(0, np.maximum(6 - x, x - 13))
    dy = np.maximum(0, np.maximum(8 - y, y - 12))
    lower = 2 * np.maximum(0, np.maximum(4 - z, z - 5))
    upper = 2 * np.maximum(0, np.maximum(6 - z, z - 7))
    whole = np.minimum(lower, upper)
    low = dx**2 + dy**2 + lower**2 <= 25
    high = (dx**2 + upper**2) * 49 + dy**2 * 36 <= 36 * 49
    for item, expected, bounds in [
        (bed, low | high, [[0, 1, 4], [19, 19, 20]]),
        (nodes, dx**2 + dy**2 + whole**2 <= 25, [[1, 3, 4], [18, 17, 18]]),
    ]:
        assert item["outcome"] == "constructed"
        assert item["bounds_lps_mm"] == bounds
        np.testing.assert_array_equal(nib.load(output / item["mask"]).dataobj, expected)


def test_guidance_and_ranges():
    assert {k: (v["unit"], v["range"]) for k, v in PROTOCOL["parameters"].items()} == {
        "lower_margin": ("mm", {"min": 5, "max": 7}),
        "upper_ap": ("mm", {"min": 5, "max": 10}),
        "upper_remaining": ("mm", {"min": 5, "max": 10}),
        "nodal_margin": ("mm", {"min": 5, "max": 7}),
    }
    for mode in GUIDANCE[1:]:
        spec, plan = plan_for(bed_guidance=mode, elective_field=True)
        assert spec is None
        assert not plan["volumes"][3]["unresolved_parameters"]
        assert plan["volumes"][4]["unresolved_parameters"] == ["nodal_margin"]
    # Equal upper margins still need review because the planner checks each range separately.
    _, plan = plan_for(dict(MARGINS, upper_ap=6), bed_guidance="daily_split")
    bed = plan["volumes"][3]
    assert bed["effective_constructibility"] == "partial"
    assert any("more generous" in r["reason"] for r in bed["rules_not_executed"])
