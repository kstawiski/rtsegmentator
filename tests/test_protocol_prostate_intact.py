"""ESTRO ACROP 2018, intact.txt line numbers. Synthetic CT and masks only."""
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
from guideline_registry.quotations import read_protocol, without_fingerprints
from quotation_texts import needs_texts
from test_target_export import synthetic_mask

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "guidelines"
ID = "prostate-intact-estro-acrop-2018"
PROTOCOL = read_protocol(DATA / "protocols" / f"{ID}.json")
SOURCES = read_json(DATA / "sources.json")
CURRENCY = currency_state("2026-12-16", data=DATA)
RULES = next((parent / "guideline_rules" for parent in (ROOT, *ROOT.parents)
              if (parent / "guideline_rules/intactm2.json").is_file()), None)
if "GUIDELINE_RULES_DIR" in os.environ:
    RULES = Path(os.environ["GUIDELINE_RULES_DIR"])


def plan_for(**facts):
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                protocol_id=ID, facts=facts)
    return resolve(PROTOCOL, case, SOURCES, CURRENCY, vocabulary=read_json(DATA / "facts.json"))


EXPANSION_FIELDS = {"inferior_mm", "anterior_mm", "posterior_mm", "left_mm", "right_mm"}


@needs_texts
@pytest.mark.skipif(RULES is None, reason="Private guideline_rules index absent")
def test_index():
    report = validate_protocol(PROTOCOL, rules_dir=RULES)
    assert report["notes"] == report["qualified_distances"] == []
    entries = report["manual_evidence"]
    assert len(entries) == 6 * len(EXPANSION_FIELDS)
    for item in entries:
        assert item["step"] == "expand_gland"
        assert item["reason_code"] == (["other_quantity", "direction_implied", "threshold"] if item["variant"].startswith("mr")
                                       else "negation_not_applicable")


ECE = ("suspected", "absent")
READINGS = ("table_1", "text")


def test_all_fact_assignments():
    from guideline_registry.resolver import _decision
    domains = {k: v.get("values", [False, True]) for k, v in PROTOCOL["facts"].items()}
    for count, values in enumerate(product(*domains.values()), 1):
        f = dict(zip(domains, values))
        gland, sv = [_decision(v, f, True) for v in PROTOCOL["volumes"]]
        mr = f["imaging_basis"] == "ct_mri"
        low = f["acrop_2018_risk"] == "low"
        grow = not low and (not mr or f["mri_expansion"] == "text")
        assert gland[1]["status"] == "included"
        contact = mr and low and f["mri_ece"] == "contact"
        if contact:
            assert gland[0]["id"] == "mr_low_contact" and gland[0]["steps"] == []
            assert "Decide the margin manually" in gland[0]["rules_not_executed"][0]["reason"]
        else:
            assert (gland[0]["steps"][0]["op"] == "expand") == grow
            assert (len(gland[0]["steps"]) == 2) == (grow and not f["dre_rectal_spread"])
        if low and not contact:
            assert all("margin" not in r["reason"] for r in gland[0]["rules_not_executed"])
        invasion = mr and f["mri_sv_invasion"]
        included = invasion or not low or f["low_risk_sv_policy"] != "omit_whole_course"
        assert sv[1]["status"] == ("included" if included else "excluded")
        if included:
            msg = " ".join(r["reason"] for r in sv[1]["rules_not_executed"])
            assert ("Judge the minimum extent on MRI" in msg) == invasion
            if not low:
                assert ("1.4 cm" if f["acrop_2018_risk"] == "intermediate" else "2.2 cm") in msg
            elif not invasion:
                assert "50 Gy" in msg
    assert count == 864


def test_unknown_and_irrelevant_facts():
    for values in ({}, dict.fromkeys(PROTOCOL["facts"], "unknown")):
        spec, plan = plan_for(**values)
        check_schema(plan, "target-plan")
        for key, fact in PROTOCOL["facts"].items():
            assert plan["unknown_facts"][key]["question"] == fact["question"]
        assert {v["status"] for v in plan["volumes"]} == {"unresolved"}
        entries = plan["volumes"] + list(plan["organs_at_risk"].values())
        assert {k for v in entries for k in v["unknown_facts"]} == set(PROTOCOL["facts"])
        assert [v["name"] for v in spec["structures"]] == ["Rectum"]
    _, plan = plan_for(imaging_basis="ct", acrop_2018_risk="high")
    gland, sv = plan["volumes"]
    assert gland["unknown_facts"] == ["dre_rectal_spread"]
    assert sv["status"] == "included"
    _, plan = plan_for(imaging_basis="ct_mri", mri_sv_invasion=True)
    assert plan["volumes"][1]["unknown_facts"] == ["acrop_2018_risk"]
    _, plan = plan_for(imaging_basis="ct", acrop_2018_risk="low")
    assert plan["volumes"][1]["unknown_facts"] == ["low_risk_sv_policy"]
    _, plan = plan_for(imaging_basis="ct_mri", acrop_2018_risk="low", mri_sv_invasion=False)
    assert plan["volumes"][0]["unknown_facts"] == ["mri_ece"]
    assert plan["volumes"][1]["unknown_facts"] == ["low_risk_sv_policy"]


def test_scope_and_citations():
    shared = {"imaging_basis", "dre_rectal_spread", "mri_sv_invasion"}
    assert read_json(DATA / "facts.json").keys() == shared
    facts = PROTOCOL["facts"]
    assert {k for k, f in facts.items() if f.get("scope") != "protocol"} == shared
    for key in ("low_risk_sv_policy", "anal_canal_requested"):
        assert facts[key]["kind"] == "policy"
    for key, number in [("mri_ece", "006"), ("imaging_basis", "023")]:
        assert "intactm-" + number in {r["rule_id"] for r in facts[key]["rule_refs"]}
    conflict = facts["mri_expansion"]
    assert conflict["kind"] == "source_conflict"
    assert {k: {r["rule_id"] for r in v["rule_refs"]} for k, v in conflict["readings"].items()} == {
        "table_1": {"intact-030"}, "text": {"intact-049"}}


def test_manual_checklist_and_sv():
    _, plan = plan_for(imaging_basis="ct", acrop_2018_risk="low", anal_canal_requested=True)
    organs = plan["organs_at_risk"]
    assert organs["anal_canal"]["action"] == "to be drawn manually"
    rectum = organs["rectum"]
    assert rectum["definition_match"] == "approximation"
    assert {r["rule_id"] for o in rectum["rules_not_executed"] for r in o["rule_refs"]} == {
        "intact-001", "intact-002", "intact-003", "intact-004", "intact-005"}
    for variant in PROTOCOL["volumes"][1]["variants"]:
        assert variant["constructibility"] == "none" and variant["steps"] == []
        instructions = " ".join(r["reason"] for r in variant["rules_not_executed"])
        assert "deferent duct" in instructions
        if variant["id"].startswith("ct_"):  # L49 and L82
            assert "most caudal transverse plane" in instructions
            assert "axial plane" in instructions
            assert ("2.2 cm" if variant["id"] == "ct_high" else "1.4 cm") in instructions
        elif variant["id"].startswith("mr_invasion"):  # L49 MRI column and L84
            assert "part at risk" in instructions


def test_reading_required_only_for_disagreement():
    for risk, ece in product(["low", "intermediate", "high"], ECE):
        facts = dict(imaging_basis="ct_mri", acrop_2018_risk=risk, mri_ece=ece)
        _, result = plan_for(**facts)
        assert ("mri_expansion" in result["unknown_facts"]) == (risk != "low")
    facts = dict(imaging_basis="ct_mri", acrop_2018_risk="high", mri_expansion="text")
    _, result = plan_for(**facts)
    assert result["volumes"][0]["unknown_facts"] == ["dre_rectal_spread"]
    assert "mri_ece" in result["unanswered_not_needed"]


@pytest.mark.parametrize("imaging,risk,ece,dre,variant,grow,clip", [
    ("ct", "low", None, None, "ct_low", False, False),
    ("ct", "intermediate", None, False, "ct_intermediate_dre_negative", True, True),
    ("ct", "high", None, True, "ct_high_dre_positive", True, False),
    ("ct_mri", "low", ECE[1], None, "mr_low_absent", False, False),
    ("ct_mri", "intermediate", ECE[1], None, "mr_higher_absent_table_1", False, False),
    ("ct_mri", "high", ECE[0], None, "mr_higher_suspected_table_1", False, False),
    ("ct_mri", "low", ECE[0], None, "mr_low_suspected", False, False),
    ("ct_mri", "high", ECE[1], None, "mr_higher_absent_table_1", False, False),
    ("ct_mri", "intermediate", ECE[1], False, "mr_higher_dre_negative_text", True, True),
    ("ct_mri", "high", ECE[1], True, "mr_higher_dre_positive_text", True, False),
    ("ct_mri", "intermediate", ECE[0], False, "mr_higher_dre_negative_text", True, True),
    ("ct_mri", "high", ECE[0], True, "mr_higher_dre_positive_text", True, False),
])
def test_checked_export(synthetic_ct, tmp_path, imaging, risk, ece, dre, variant, grow, clip):
    reading = next((r for r in READINGS if variant.endswith(r)), "unknown")
    spec, plan = plan_for(mri_expansion=reading, imaging_basis=imaging, acrop_2018_risk=risk,
                          mri_ece=ece or "unknown", dre_rectal_spread="unknown" if dre is None else dre,
                          low_risk_sv_policy="include", mri_sv_invasion=True, anal_canal_requested=True)
    check_schema(plan, "target-plan")
    gland, sv = plan["volumes"]
    assert bool(plan["source_conflicts"]) == (risk != "low" and imaging == "ct_mri")
    assert plan["organs_at_risk"]["anal_canal"]["status"] == "included"
    assert [v["name"] for v in spec["structures"]] == ["CTV_Prostate", "Rectum"]
    assert gland["effective_constructibility"] == "partial"
    assert not sv["outputs"] and sv["constructibility"] == "none"
    assert "anal_canal" not in spec["inputs"]
    assert {e["field"] for e in plan["manual_evidence"]} == (EXPANSION_FIELDS if grow else set())
    assert all(e["variant"] == variant for e in plan["manual_evidence"])
    assert gland["variant"] == variant
    assert gland["rules_not_executed"]
    inherited = [r for r in gland["rules_not_executed"] if "organ" in r]
    assert inherited == ([dict(r, organ="rectum") for r in without_fingerprints(PROTOCOL["organs_at_risk"]["rectum"]["rules_not_executed"])]
                         if clip else [])
    omitted = set()
    for rule in gland["rules_not_executed"]:
        if "organ" not in rule:
            key = rule.get("anatomy")
            omitted.update(key if isinstance(key, list) else [key])
    assert {"urethra", "penile_bulb", "levator_ani", "prostate_apex"} <= omitted
    assert ("suspected_ece" in omitted) == (imaging == "ct_mri" and (grow or ece == "suspected"))
    assert ("fiducials" in omitted) == (imaging == "ct_mri")
    assert not {"anal_sphincter", "rectosigmoid_junction", "anal_canal"} & omitted
    if grow:
        zero, = gland["zero_distances"]
        assert zero["field"] == "superior_mm" and zero["zero"] == "stated"
        assert any(r["locator"].endswith("L87") for r in zero["rule_refs"])
        assert spec["structures"][0]["steps"][0]["superior_mm"] == 0
    else:
        assert gland["zero_distances"] == []
    model = synthetic_mask(tmp_path)
    image = nib.load(model)
    seed = np.asarray(image.dataobj, dtype=bool)
    rectum = np.zeros_like(seed)
    rectum[4:17, 14:19, 2:10] = True
    nib.save(nib.Nifti1Image(rectum.astype("uint8"), image.affine), tmp_path / "rectum.nii.gz")
    masks = tmp_path / "masks.json"
    masks.write_text(json.dumps({"cads_open_556_rt_oars": {
        "prostate": model.name, "rectum": "rectum.nii.gz"}}))
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    run = subprocess.run([sys.executable, ROOT / "build_targets.py", "--spec", path,
                          "--dicom", synthetic_ct, "--model-input", model, "--masks-json", masks,
                          "--output-dir", tmp_path], capture_output=True, text=True, check=True)
    gate = json.loads(run.stdout.splitlines()[-1])
    assert gate["valid"] and gate["rois"] == 2
    assert all(v["roundtrip_dice"] == 1 for v in gate["physical_roundtrip"].values())
    result = read_json(tmp_path / "target_result.json")
    assert result["spec_sha256"] == plan["spec_sha256"]
    target, organ = result["structures"]
    assert target["outcome"] == organ["outcome"] == "constructed"
    assert target["annotations"]["constructibility"] == "partial"
    ds = pydicom.dcmread(tmp_path / "targets.rtstruct.dcm")
    labels = {roi.ROIName: roi.get("ROIDescription") for roi in ds.StructureSetROISequence}
    assert set(labels) == {"CTV_Prostate", "Rectum"}
    assert labels["Rectum"] == "Partial: manual editing required"
    assert labels["CTV_Prostate"] == ("Partial: manual editing required; Prostate CTV incomplete"
                                      + ("; manual evidence" if grow else ""))
    assert target["annotations"]["part_of_target"] == gland["part_of_target"]
    # Independent distance to the synthetic cuboid, 1 x 1 x 2 mm. No superior growth.
    expected = seed.copy()
    if grow:
        x, y, z = np.indices(seed.shape)
        dx = np.maximum(0, np.maximum(6 - x, x - 13))
        dy = np.maximum(0, np.maximum(8 - y, y - 12))
        dz = 2 * np.maximum(0, 4 - z)
        expected = (dx**2 + dy**2 + dz**2 <= 3**2) & (z <= 7)
        assert (expected & rectum).any()
        if clip:
            expected &= ~rectum
    for entry, mask in [(target, expected), (organ, rectum)]:
        np.testing.assert_array_equal(np.asarray(nib.load(tmp_path / entry["mask"]).dataobj), mask)


def test_one_check_for_the_five_directions():
    _, plan = plan_for(imaging_basis="ct", acrop_2018_risk="intermediate", dre_rectal_spread=False)
    assert len(plan["manual_evidence"]) == 5
    assert len({row["note"] for row in plan["manual_evidence"]}) == 1


def test_ct_low_selected_citations():
    spec, plan = plan_for(imaging_basis="ct", acrop_2018_risk="low",
                          low_risk_sv_policy="omit_whole_course", anal_canal_requested=False)
    refs = plan["volumes"][0]["rule_refs"]
    assert refs == spec["structures"][0]["rule_refs"]
    assert not {"intact-032", "intact-044", "intact-045"} & {r["rule_id"] for r in refs}
    assert [s["op"] for s in spec["structures"][0]["steps"]] == ["union"]
    assert plan["anatomy"]["prostate"]["rule_refs"] == without_fingerprints(PROTOCOL["anatomy"]["prostate"]["rule_refs"])


@needs_texts
def test_quotations():
    from guideline_registry.protocol_evidence import references

    for ref in references(PROTOCOL):
        assert "|" not in ref["quote"]
    assert "lowest 3 cm" in PROTOCOL["organs_at_risk"]["anal_canal"]["rule_refs"][0]["quote"]
    branches = {branch["id"]: branch["steps"] for branch in PROTOCOL["volumes"][0]["variants"]}
    assert any(r["quote"] == "No expansion" for r in branches["ct_low"][0]["rule_refs"])
    for steps in branches.values():
        if steps and steps[0]["op"] == "expand":
            assert steps[0]["superior_mm"]["clauses"] == ["In the superior direction expansion is omitted."]


def test_variant_evidence_and_manual_boundaries():
    from guideline_registry.protocol_evidence import references

    gland, sv = PROTOCOL["volumes"]
    for branch in gland["variants"]:
        ct = branch["id"].startswith("ct_")
        manual = branch["rules_not_executed"]
        ids = {r["rule_id"] for r in references(branch)}
        assert not ids.intersection({"intact-021", "intact-022", "intact-023"})
        assert ("intact-042" if ct else "intact-041") in ids
        assert ("intact-038" if ct else "intact-018") in ids
        if "suspected" in branch["id"]:
            assert {"intact-030", "intact-032"} <= ids
        for rule in manual:
            if rule.get("anatomy") == "levator_ani":
                assert "cT4" in rule["reason"]
                assert "intact-011" in {r["rule_id"] for r in rule["rule_refs"]}
        if branch["id"] == "mr_low_contact":
            assert "Decide the margin manually" in manual[0]["reason"]
        preparation = manual[branch["id"] == "mr_low_contact"]["reason"]
        assert all(n in preparation for n in ["500 ml", "30 minutes", "10 min", "2-mm", "5-mm", "10 cm"])
        if not ct:
            assert any("1–6 days" in r["reason"] for r in manual)
        if ct:
            text = " ".join(r["reason"] for r in manual)
            for offset in ("1.1 ± 0.5 cm", "3.1 ± 0.6 cm", "0.7 ± 0.5 cm"):
                assert offset in text
        if branch["steps"] and branch["steps"][0]["op"] == "expand":
            expected = {"intact-031", ("intact-044" if "intermediate" in branch["id"] else "intact-045")
                        if ct else "intact-049"}
            for step in branch["steps"]:
                assert {r["rule_id"] for r in references(step)} == expected
    for branch in sv["variants"]:
        if branch["id"].endswith(("intermediate", "high")):
            assert "most caudal transverse plane" in branch["rules_not_executed"][-1]["reason"]


@pytest.mark.parametrize("missing", [None, "unknown"])
@pytest.mark.parametrize("imaging", ["ct", "ct_mri"])
def test_pending_policy_and_split(imaging, missing):
    facts = dict(imaging_basis=imaging, acrop_2018_risk="low", mri_sv_invasion=False,
                 mri_ece="absent")
    if missing:
        facts.update(low_risk_sv_policy=missing, anal_canal_requested=missing)
    spec, plan = plan_for(**facts)
    gland, sv = plan["volumes"]
    assert sv["unknown_facts"] == ["low_risk_sv_policy"]
    # The plan waits for an answer. A build made now still marks the target as incomplete.
    assert gland["part_of_target"]["warnings"] == []
    notice, = [w for w in plan["warnings"] if w["code"].startswith("target_")]
    assert notice["code"] == "target_parts_undecided" and notice["detail"]["parts"] == ["CTV_SV"]
    built = next(s for s in spec["structures"] if s["name"] == "CTV_Prostate")["annotations"]
    assert built["part_of_target"]["warnings"] == ["target_part_missing"]
    assert built["incomplete_targets"] == ["Prostate CTV"]
    assert plan["organs_at_risk"]["anal_canal"]["unknown_facts"] == ["anal_canal_requested"]


@pytest.mark.parametrize("key", ['negative_mri_expansion'])
def test_removed_facts(key):
    from guideline_registry.protocol_validation import validate_facts
    assert key not in PROTOCOL["facts"]
    with pytest.raises(ValueError, match="unknown fact"):
        validate_facts(PROTOCOL, dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                                     protocol_id=ID, facts={key: "unknown"}))
