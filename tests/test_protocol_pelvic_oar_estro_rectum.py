"""ESTRO rectal cancer organs at risk. Synthetic CT and contours only."""
import json
import os
import re
from pathlib import Path
import subprocess
import sys

import nibabel as nib
import numpy as np
import pydicom
import pytest

from guideline_registry import currency_state, resolve, validate_protocol
from guideline_registry.protocol_schema import read_json
from guideline_registry.quotations import read_protocol
from quotation_texts import needs_texts
from test_target_export import synthetic_mask

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "guidelines"
ID = "pelvic-oar-estro-rectum-2026"
PROTOCOL = read_protocol(DATA / "protocols" / f"{ID}.json")
SOURCES = read_json(DATA / "sources.json")
CURRENCY = currency_state("2026-12-16", data=DATA)
RULES = next((path for path in (
    *([Path(os.environ["GUIDELINE_RULES_DIR"])] if "GUIDELINE_RULES_DIR" in os.environ else []),
    *(parent / "guideline_rules" for parent in (ROOT, *ROOT.parents))
) if (path / "techm.json").is_file()), None)

FIXED = {"Bladder", "Femur_Head_R", "Femur_Head_L", "Spc_Bowel", "Genitals",
         "Bone_Sacrum", "Sphincter_Anal", "BoneMarrow", "Spc_Inguinal"}
F = {"Cervix", "Uterus", "Vagina", "Adnexa_R", "Adnexa_L"}
M = {"PenileBulb", "Prostate", "SeminalVesc"}
D = {"Diverticulum"}
B = {"Bag_Ostomy"}
P = {"SacralPlex"}
TABLE = {
    ("female", "absent", False): F,
    ("female", "absent", True): F | P,
    ("female", "far", False): F | D,
    ("female", "far", True): F | D | P,
    ("female", "near", False): F | D | B,
    ("female", "near", True): F | D | B | P,
    ("male", "absent", False): M,
    ("male", "absent", True): M | P,
    ("male", "far", False): M | D,
    ("male", "far", True): M | D | P,
    ("male", "near", False): M | D | B,
    ("male", "near", True): M | D | B | P,
}
MASKS = {
    "Bladder": ("total", "urinary_bladder"),
    "Prostate": ("cads_open_556_rt_oars", "prostate"),
    "SeminalVesc": ("cads_open_556_rt_oars", "seminal_vesicle"),
}
QUESTIONS = {
    "sex": "What is the patient's sex?",
    "stoma": "Is there a stoma, and if so, how close is it to the PTV in the cranio-caudal direction?",
    "nodal_boost": "Is a boost planned to lymph nodes?",
}


def resolve_case(*answers):
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                protocol_id=ID, facts=dict(zip(QUESTIONS, answers)))
    return resolve(PROTOCOL, case, SOURCES, CURRENCY, vocabulary=read_json(DATA / "facts.json"))


@needs_texts
@pytest.mark.skipif(RULES is None, reason="Private quotation index with techm.json absent")
def test_index():
    report = validate_protocol(PROTOCOL, rules_dir=RULES)
    for key in ("manual_evidence", "qualified_distances", "clip_borders", "zero_distances"):
        assert report[key] == []


@pytest.mark.parametrize("sex", ["female", "male", "unknown"])
@pytest.mark.parametrize("stoma", ["absent", "near", "far", "unknown"])
@pytest.mark.parametrize("boost", [False, True, "unknown"])
def test_checklist(sex, stoma, boost):
    answers = sex, stoma, boost
    spec, plan = resolve_case(*answers)
    choices = [FIXED | entries for case, entries in TABLE.items()
               if all(a == "unknown" or a == b for a, b in zip(answers, case))]
    assert plan["unknown_facts"] == {
        key: {"question": QUESTIONS[key]} for key, value in zip(QUESTIONS, answers)
        if value == "unknown"}
    assert plan["volumes"] == []
    entries = list(plan["organs_at_risk"].values())
    assert len(entries) == 20
    assert {e["name"] for e in entries} == FIXED | F | M | D | B | P
    assert {s["name"] for s in spec["structures"]} == set.intersection(*choices) & MASKS.keys()
    for entry in entries:
        name = entry["name"]
        if name not in set.union(*choices):
            assert entry["status"] == "excluded"
        elif name not in set.intersection(*choices):
            assert entry["status"] == "unresolved"
        else:
            assert entry["status"] == "included"
            if name in MASKS:
                assert entry["definition_match"] == "approximation"
            else:
                assert entry["state"] == "to be drawn manually"
                assert "source" not in entry


def test_instructions_and_labels():
    for fact in PROTOCOL["facts"].values():
        if fact["type"] == "enum":
            assert set(fact["labels"]) == set(fact["values"])
            assert all(label.strip() for label in fact["labels"].values())
    _, plan = resolve_case()
    assert set(plan["unknown_facts"]) == QUESTIONS.keys()
    organs = plan["organs_at_risk"]
    assert organs["bag_ostomy"]["include_when"]["restriction"]
    bowel = organs["spc_bowel"]["rules_not_executed"][0]["reason"]
    assert all(term in bowel for term in ("2 cm superior to the PTV", "CTV", "rectum",
                                           "muscles", "iliac vessels", "bladder", "uterus"))
    for entry in organs.values():
        name = entry["name"]
        if name in {"Bladder", "Spc_Bowel", "Femur_Head_L", "Femur_Head_R"}:
            category = "Mandatory"
        elif name in {"Genitals", "PenileBulb", "Vagina", "Sphincter_Anal", "Bone_Sacrum", "Bag_Ostomy"}:
            category = "Recommended"
        else:
            category = "Optional"
        if entry["status"] == "included":
            assert entry["rules_not_executed"][0]["reason"].startswith(category)
        else:
            # An organ whose inclusion is undecided carries no instructions yet.
            assert entry["status"] == "unresolved"
            assert entry["rules_not_executed"] == []
            assert entry["common_manual_rules"] == []
            assert entry["advice"] == []

    def check(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key not in {"quote", "locator"}:
                    check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        elif isinstance(value, str):
            assert not re.search(r"\bL\d{2,}|\bline\s+\d+|—", value, re.I)

    check(PROTOCOL)
    check(plan)


def test_checked_export(synthetic_ct, tmp_path):
    spec, plan = resolve_case("male", "near", True)
    model = synthetic_mask(tmp_path)
    image = nib.load(model)
    masks, expected = {}, {}
    for offset, (name, (task, roi)) in enumerate(MASKS.items()):
        data = np.roll(np.asarray(image.dataobj), offset * 3, axis=0)
        path = tmp_path / f"{name}.nii.gz"
        nib.save(nib.Nifti1Image(data, image.affine), path)
        masks.setdefault(task, {})[roi] = path.name
        expected[name] = data
    mapping, path = tmp_path / "masks.json", tmp_path / "spec.json"
    mapping.write_text(json.dumps(masks))
    path.write_text(json.dumps(spec))
    run = subprocess.run([sys.executable, ROOT / "build_targets.py", "--spec", path,
                          "--dicom", synthetic_ct, "--model-input", model, "--masks-json", mapping,
                          "--output-dir", tmp_path], capture_output=True, text=True, check=True)
    gate = json.loads(run.stdout.splitlines()[-1])
    assert gate["valid"] and gate["rois"] == len(expected)
    assert all(v["roundtrip_dice"] == 1 for v in gate["physical_roundtrip"].values())
    result = read_json(tmp_path / "target_result.json")
    assert result["spec_sha256"] == plan["spec_sha256"]
    assert {s["name"] for s in result["structures"]} == set(expected)
    for entry in result["structures"]:
        assert entry["outcome"] == "constructed"
        mask = nib.load(tmp_path / entry["mask"])
        np.testing.assert_allclose(mask.affine, image.affine)
        np.testing.assert_array_equal(np.asarray(mask.dataobj), expected[entry["name"]])
    ds = pydicom.dcmread(tmp_path / "targets.rtstruct.dcm")
    types = {v.ReferencedROINumber: v.RTROIInterpretedType for v in ds.RTROIObservationsSequence}
    assert {r.ROIName: types[r.ROINumber] for r in ds.StructureSetROISequence} == dict.fromkeys(expected, "ORGAN")
    assert all(r.ROIDescription == "Partial: manual editing required" for r in ds.StructureSetROISequence)
    names = {r.ROINumber: r.ROIName for r in ds.StructureSetROISequence}
    assert len(ds.ROIContourSequence) == len(expected)
    for roi in ds.ROIContourSequence:
        name = names[roi.ReferencedROINumber]
        points = np.concatenate([np.array(c.ContourData, float).reshape(-1, 3)
                                 for c in roi.ContourSequence])
        x = 6 + 3 * list(MASKS).index(name)
        # DICOM patient coordinates in mm at the outer voxel centres.
        np.testing.assert_allclose(points.min(axis=0), [x, 8, 8])
        np.testing.assert_allclose(points.max(axis=0), [x + 7, 12, 14])
