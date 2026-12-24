"""ESTRO ACROP 2023. Line references are to bed.txt. Synthetic CT and contours only."""
from itertools import product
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

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "guidelines"
ID = "prostate-bed-estro-acrop-2023"
PROTOCOL = read_protocol(DATA / "protocols" / f"{ID}.json")
SOURCES = read_json(DATA / "sources.json")
VOCABULARY = read_json(DATA / "facts.json")
CURRENCY = currency_state("2026-12-16", data=DATA)
RULES = next((p / "guideline_rules" for p in (ROOT, *ROOT.parents)
              if (p / "guideline_rules/bedm2.json").is_file()), None)
if "GUIDELINE_RULES_DIR" in os.environ:
    RULES = Path(os.environ["GUIDELINE_RULES_DIR"])


def plan_for(**facts):
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                protocol_id=ID, facts=facts)
    return resolve(PROTOCOL, case, SOURCES, CURRENCY, vocabulary=VOCABULARY)


@needs_texts
@pytest.mark.skipif(RULES is None, reason="Private quotation index with bedm2.json absent")
def test_index():
    report = validate_protocol(PROTOCOL, rules_dir=RULES)
    assert report["manual_evidence"] == report["zero_distances"] == []
    assert report["clip_borders"] == report["notes"] == []
    assert report["qualified_distances"] == [
        dict(volume="PTV_Bed", step="minimum_margin", field="margin_mm", qualifier="minimum",
             rule_id="bed-009", unit="mm", value=5, value_mm=5)]


B = (False, True)
DOMAINS = {k: v.get("values", B) for k, v in PROTOCOL["facts"].items()}


def test_every_assignment():
    from guideline_registry.resolver import _decision
    for values in product(*DOMAINS.values()):
        facts = dict(zip(DOMAINS, values))
        caudal, cranial, sv, ptv = [_decision(v, facts, True)[1] for v in PROTOCOL["volumes"]]
        assert ptv["status"] == ("included" if facts["bed_setting"] else "excluded")
        if not facts["bed_setting"]:
            assert all(a["status"] == "excluded" for a in (caudal, cranial, sv, ptv))
            continue
        assert caudal["variant"] == ("vua" if facts["vua_visible"] else "bulb") + (
            "_ct" if facts["imaging_basis"] == "ct" else "_mri")
        assert cranial["variant"] == ("optional" if facts["daily_reproducible_bladder"] else "coverage") + (
            "_fascia" if facts["fascia_visible"] else "_rectum")
        assert sv["variant"] == ("whole" if facts["sv_invasion"] else "base") + (
            "_guided" if facts["sv_imaging"] else "_unguided") + (
            "_clips" if facts["sv_invasion"] and facts["cranial_clips"] else "")
        assert "half to two thirds" in caudal["rules_not_executed"][1]["reason"]
        assert "1–2 cm" in cranial["rules_not_executed"][0]["reason"]
        if facts["sv_invasion"] and not facts["cranial_clips"]:
            assert not any("clip" in r["reason"] for r in sv["rules_not_executed"])


def test_questions():
    spec, result = plan_for()
    assert spec is None and set(result["unknown_facts"]) == DOMAINS.keys()
    assert result["volumes"][-1]["status"] == "unresolved"
    spec, _ = plan_for(bed_setting=True)
    assert set(spec["inputs"]) == {"supplied_bed"}
    _, result = plan_for(**{k: v[-1] for k, v in DOMAINS.items()})
    assert sum(w["code"] == "target_drawn_manually" for w in result["warnings"]) == 1
    # The supplied contour is used as drawn: the input says so, not a manual rule.
    assert "as drawn" in result["volumes"][-1]["inputs_used"]["supplied_bed"]["definition_note"]
    assert all("as drawn" not in r["reason"] for r in result["volumes"][-1]["rules_not_executed"])


def test_supplied_ctv_minimum_margin(synthetic_ct, tmp_path):
    facts = {k: v[-1] for k, v in DOMAINS.items()}
    spec, plan = plan_for(**facts)
    check_schema(plan, "target-plan")
    seed = synthetic_spec(synthetic_structure("CTV_Bed", synthetic_step("copy", "union", "synthetic_seed")))
    output, _, _ = synthetic_run(synthetic_ct, tmp_path, seed)
    supplied = tmp_path / "supplied.dcm"
    (output / "targets.rtstruct.dcm").replace(supplied)
    output, raw, stdout = synthetic_run(synthetic_ct, tmp_path, spec, "--rtstruct", supplied)
    gate = json.loads(stdout.splitlines()[-1])
    assert gate["valid"] and gate["rois"] == 1
    assert all(v["roundtrip_dice"] == 1 for v in gate["physical_roundtrip"].values())
    result = json.loads(raw)
    assert result["spec_sha256"] == plan["spec_sha256"]
    assert set(result["inputs"]) == set(spec["inputs"]) == {"supplied_bed"}
    assert result["evidence_verification"] == "verified"
    item, = result["structures"]
    assert item["outcome"] == "constructed"
    assert item["annotations"]["constructibility"] == "partial"
    ds = pydicom.dcmread(output / "targets.rtstruct.dcm")
    roi, = ds.StructureSetROISequence
    assert roi.ROIName == "PTV_Bed" and roi.ROIDescription == "Partial: manual editing required; minimum distance"
    assert ds.RTROIObservationsSequence[0].RTROIInterpretedType == "PTV"
    # L97. Independent distance from voxel centres to the supplied cuboid in mm.
    x, y, z = np.indices((32, 32, 12))
    dx = np.maximum(0, np.maximum(6 - x, x - 13))
    dy = np.maximum(0, np.maximum(8 - y, y - 12))
    dz = 2 * np.maximum(0, np.maximum(4 - z, z - 7))
    expected = dx**2 + dy**2 + dz**2 <= 5**2
    np.testing.assert_array_equal(nib.load(output / item["mask"]).dataobj, expected)


@pytest.mark.parametrize("key", ['treatment_field', 'symphysis_reading', 'bladder_reading', 'reproducible_rectum', 'margin'])
def test_removed_facts(key):
    from guideline_registry.protocol_validation import validate_facts
    assert key not in PROTOCOL["facts"]
    with pytest.raises(ValueError, match="unknown fact"):
        validate_facts(PROTOCOL, dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                                     protocol_id=ID, facts={key: "unknown"}))


def test_unneeded_questions():
    partial = dict(bed_setting=True, sv_invasion=False)
    _, result = plan_for(**partial)
    assert set(result["unanswered_not_needed"]) == {"cranial_clips"}
    needed = result["unknown_facts"]
    for values in product(*(DOMAINS[k] for k in needed)):
        _, completed = plan_for(**partial, **dict(zip(needed, values)))
        assert not completed["unknown_facts"]
        assert all(v["status"] != "unresolved" for v in completed["volumes"])
