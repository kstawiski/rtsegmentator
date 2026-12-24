"""ESTRO rectal boost targets on a synthetic CT and supplied cuboid."""
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

import nibabel as nib
import numpy as np
import pydicom
import pytest

from guideline_registry import currency_state, resolve, validate_protocol
from guideline_registry.protocol_schema import check_schema, read_json
from guideline_registry.quotations import read_protocol
from quotation_texts import needs_texts
from test_target_export import synthetic_mask, synthetic_run

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "guidelines"
ID = "rectum-gtv-estro-2026"
PROTOCOL = read_protocol(DATA / "protocols" / f"{ID}.json")
SOURCES = read_json(DATA / "sources.json")
CURRENCY = currency_state("2026-12-16", data=DATA)
INDEXES = [Path(os.environ["GUIDELINE_RULES_DIR"])] if "GUIDELINE_RULES_DIR" in os.environ else [
    parent / "guideline_rules" for parent in (ROOT, *ROOT.parents)]
RULES = next((path for path in INDEXES if (path / "gtvm2.json").is_file()), None)
CLAUSE = "A 0.5 cm margin from GTVn to CTVn may be considered."


@needs_texts
@pytest.mark.skipif(RULES is None, reason="Private index with gtvm2.json absent. Set GUIDELINE_RULES_DIR.")
def test_quotation_index():
    report = validate_protocol(PROTOCOL, rules_dir=RULES)
    assert not report["manual_evidence"]
    distance, = report["qualified_distances"]
    assert distance["qualifier"] == "optional" and distance["value_mm"] == 5
    for key in ("zero_distances", "clip_borders", "notes"):
        assert report[key] == []
    entry, = report["review_sheet"]
    assert entry["mode"] == "automatic"
    assert entry["clause"] == entry["sentence"] == CLAUSE
    assert entry["encoded"] == {"value": 0.5, "unit": "cm", "qualifier": "optional"}


KEYS = ("nodal_or_deposit_disease", "nodal_boost_planned", "apply_nodal_margin")
I, E, U = "included", "excluded", "unresolved"
# GTVp, GTVn, CTVp, CTVn. L66 and L134–137 assign nodes and deposits to GTVn.
# L69 and L148 distinguish the boost decision. L74 and L129 make the margin optional.
# gtv_tables.txt L6 defines CTVn for either policy. L130 reports practice only.
EXPECTED = {
    (False, False, False): (I, E, I, E),
    (False, False, True): (I, E, I, E),
    (False, True, False): (I, E, I, E),
    (False, True, True): (I, E, I, E),
    (True, False, False): (I, I, I, E),
    (True, False, True): (I, I, I, E),
    (True, True, False): (I, I, I, I),
    (True, True, True): (I, I, I, I),
}


def plan_for(*answers):
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                protocol_id=ID, facts=dict(zip(KEYS, answers)))
    spec, plan = resolve(PROTOCOL, case, SOURCES, CURRENCY, vocabulary=read_json(DATA / "facts.json"))
    check_schema(plan, "target-plan")
    return spec, plan


def test_all_assignments():
    assert set(KEYS) == set(PROTOCOL["facts"])
    assert PROTOCOL["facts"][KEYS[-1]]["kind"] == "policy"
    assert set(EXPECTED) == set(product([False, True], repeat=3))
    assert PROTOCOL["parameters"] == PROTOCOL["organs_at_risk"] == {}
    for row, expected in EXPECTED.items():
        spec, plan = plan_for(*row)
        assert not plan["unknown_facts"]
        volumes = plan["volumes"]
        assert [v["name"] for v in volumes] == ["GTVp", "GTVn", "CTVp", "CTVn"]
        assert tuple(v["status"] for v in volumes) == expected
        for v in volumes[:3]:
            if v["status"] == I:
                assert v["effective_constructibility"] == "none"
                assert v["rules_not_executed"]
        if expected[-1] == E:
            assert spec is None
        elif not row[-1]:
            assert spec is None
            assert volumes[-1]["effective_constructibility"] == "none"
        else:
            assert volumes[-1]["variant"] == "expand_supplied"
            assert volumes[-1]["effective_constructibility"] == "full"
            structure, = spec["structures"]
            assert structure["name"] == "CTVn"
            step, = structure["steps"]
            assert step["op"] == "expand" and step["margin_mm"] == 5
            source, = spec["inputs"].values()
            assert source["required"]
            assert source["source"] == {"kind": "supplied_rtstruct", "roi": "GTVn"}


def test_declined_margin_keeps_manual_ctvn():
    spec, plan = plan_for(True, True, False)
    node = plan["volumes"][-1]
    assert node["status"] == I and node["variant"] == "manual"
    assert node["constructibility"] == node["effective_constructibility"] == "none"
    assert spec is None and not node["outputs"] and not node["inputs_used"]
    instruction, = node["rules_not_executed"]
    assert "Draw CTVn manually" in instruction["reason"]
    definition, practice, consensus = node["advice"]
    assert "No consensus was achieved regarding GTVn" in consensus["text"]
    assert "the volume in which significant subclinical disease may be present at the microscopic level" in definition["text"]
    assert [(r["rule_id"], r["locator"]) for r in definition["rule_refs"]] == [
        ("gtvm-034", "gtv_tables.txt, text L6")]
    assert "Reported GTVn-to-CTVn expansions range from 0 cm to 0.5 cm" in practice["text"]
    assert "Only the 0.5 cm option appears in statement 17" in PROTOCOL["facts"]["apply_nodal_margin"]["note"]
    assert ("gtv-009", "gtv.txt, text L130") in {
        (r["rule_id"], r["locator"]) for r in practice["rule_refs"]}


def test_optional_margin_advice():
    _, pending = plan_for(True, True, "unknown")
    _, built = plan_for(True, True, True)
    node = built["volumes"][-1]
    definition, practice, consensus, option = node["advice"]
    assert pending["volumes"][-1]["advice"] == [definition, practice, consensus]
    assert "may be considered (statement 17)" in option["text"]
    assert "No consensus was achieved regarding GTVn" in consensus["text"]
    assert ("gtvm-015", "gtv.txt, text L129") in {
        (r["rule_id"], r["locator"]) for r in option["rule_refs"]}
    assert "No consensus was achieved regarding GTVn," in consensus["text"]
    assert consensus["rule_refs"][0]["locator"] == "gtv.txt, text L148"
    assert node["qualified_distances"][0]["qualifier"] == "optional"


def test_pending_margin_shows_both_choices():
    spec, plan = plan_for(True, True, "unknown")
    node = plan["volumes"][-1]
    assert node["evaluation"] == "true" and node["status"] == U
    assert node["unknown_facts"] == ["apply_nodal_margin"]
    assert spec is None and not node["outputs"] and node["constructibility"] is None
    assert not node["common_manual_rules"]
    policy = plan["unknown_facts"]["apply_nodal_margin"]
    assert "significant subclinical disease" in policy["note"]
    assert "0 cm to 0.5 cm" in policy["note"]
    assert "gtvm-034" in {r["rule_id"] for r in node["rule_refs"]}
    assert "supplied GTVn as drawn" in plan["encoder_notes"]
    assert "declines it, draw CTVn manually" in plan["encoder_notes"]


@pytest.mark.parametrize("answers", [(), ("unknown",) * 3, (True, True), (True, "unknown", True),
                                     ("unknown", True, True)])
def test_unresolved(answers):
    spec, plan = plan_for(*answers)
    assert spec is None
    unknown = {k for k in KEYS if dict(zip(KEYS, answers)).get(k, "unknown") == "unknown"}
    assert {k: v["question"] for k, v in plan["unknown_facts"].items()} == {
        k: PROTOCOL["facts"][k]["question"] for k in unknown}
    assert [v["status"] for v in plan["volumes"]] == [I, U if KEYS[0] in unknown else I, I, U]


def test_checked_nodal_expansion(synthetic_ct, tmp_path):
    spec, plan = plan_for(True, True, True)
    model = synthetic_mask(tmp_path)
    mapping = tmp_path / "supplied.json"
    mapping.write_text(json.dumps({"GTVn": str(model)}))
    supplied = tmp_path / "supplied.dcm"
    subprocess.run([sys.executable, ROOT / "convert_masks_validate_rtstruct.py", "--dicom", synthetic_ct,
                    "--model-input", model, "--masks-json", mapping, "--output", supplied], check=True)
    output, raw, stdout = synthetic_run(synthetic_ct, tmp_path, spec, "--rtstruct", supplied)
    gate = json.loads(stdout.splitlines()[-1])
    assert gate["valid"] and gate["rois"] == 1
    assert gate["physical_roundtrip"]["CTVn"]["roundtrip_dice"] == 1
    result = json.loads(raw)
    assert result["spec_sha256"] == plan["spec_sha256"]
    item, = result["structures"]
    assert item["outcome"] == "constructed"
    # Source LPS bounds [6,8,8] to [13,12,14]. Slice centres are 2 mm apart.
    assert item["bounds_lps_mm"] == [[1, 3, 4], [18, 17, 18]]
    x, y, z = np.indices(nib.load(model).shape)
    dx = np.maximum(0, np.maximum(6 - x, x - 13))
    dy = np.maximum(0, np.maximum(8 - y, y - 12))
    dz = 2 * np.maximum(0, np.maximum(4 - z, z - 7))
    np.testing.assert_array_equal(nib.load(output / item["mask"]).dataobj, dx**2 + dy**2 + dz**2 <= 25)
    ds = pydicom.dcmread(output / "targets.rtstruct.dcm")
    roi, = ds.StructureSetROISequence
    assert roi.ROIName == "CTVn"
    assert ds.RTROIObservationsSequence[0].RTROIInterpretedType == "CTV"
    assert roi.ROIDescription == "optional distance"
    assert item["rule_refs"] == spec["structures"][0]["rule_refs"]


@needs_texts
def test_nodal_expansion_quotation():
    spec, _ = plan_for(True, True, True)
    assert any(r["quote"] == CLAUSE for r in spec["structures"][0]["rule_refs"])


def test_missing_contour(synthetic_ct, tmp_path):
    spec, _ = plan_for(True, True, True)
    output, raw, _ = synthetic_run(synthetic_ct, tmp_path, spec)
    item, = json.loads(raw)["structures"]
    assert item["reason"] == "missing_required_input"
    assert not (output / "targets.rtstruct.dcm").exists()


def test_deposit_and_nodal_boost():
    assert "positive nodes or tumoral deposits" in PROTOCOL["facts"]["nodal_boost_planned"]["question"]
    for boost in (True, False, "unknown"):
        _, plan = plan_for(True, boost, False)
        node = plan["volumes"][1]
        assert node["status"] == I
        rules = node["rules_not_executed"]
        assert "all identified" not in rules[0]["reason"]
        assert "tumoral deposits" in rules[0]["reason"]
        assert "If a boost to positive nodes is planned" in rules[1]["reason"]
        assert "If a nodal boost is planned" in rules[3]["reason"]


def test_gtv_evaluation_and_nodal_imaging():
    _, plan = plan_for(True, False, False)
    primary, nodes = plan["volumes"][:2]
    for volume in (primary, nodes):
        reasons = " ".join(r["reason"] for r in volume["rules_not_executed"])
        assert "planning MRI" in reasons and "reproducibility" in reasons
        assert "statement 18, 90.9%" in reasons
        assert "statement 19, 81.8%" in reasons and "10th treatment fraction" in reasons
        assert "statement 20, 81.8%" in reasons and "BED α/β=5 = 25 Gy" in reasons
        for phrase in ("equivocal nodes", "detect involved lymph nodes", "including lateral nodes"):
            assert (phrase in reasons) == (volume is nodes)
