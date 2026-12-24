"""RTOG pelvic atlas. All builds use synthetic masks and CT."""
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
from guideline_registry.protocol_schema import read_json
from guideline_registry.quotations import read_protocol
from quotation_texts import needs_texts
from test_target_export import synthetic_mask

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "guidelines"
ID = "pelvic-oar-rtog-2012"
PROTOCOL = read_protocol(DATA / "protocols" / f"{ID}.json")
SOURCES = read_json(DATA / "sources.json")
CURRENCY = currency_state("2026-12-16", data=DATA)
RULES = next((path for path in (
    *([Path(os.environ["GUIDELINE_RULES_DIR"])] if "GUIDELINE_RULES_DIR" in os.environ else []),
    *(parent / "guideline_rules" for parent in (ROOT, *ROOT.parents))
) if (path / "oarm2.json").is_file()), None)

# oar.txt L75–81, L85–96. L82–84 describe targets. L77 and L112 gate Sigmoid.
TABLE = {
    "GU": {"Rectum", "BowelBag", "Bladder", "Prostate", "SeminalVesc",
           "PenileBulb", "Femur_R", "Femur_L"},
    "GYN": {"AnoRectum", "Sigmoid", "BowelBag", "Bladder", "UteroCervix",
            "Adnexa_R", "Adnexa_L", "Femur_R", "Femur_L"},
    "GI": {"SmallBowel", "Colon", "Bladder", "Femur_R", "Femur_L"},
}
MANUAL = {"AnoRectum", "Adnexa_R", "Adnexa_L", "PenileBulb"}
CADS = "cads_open_556_rt_oars"
UTERUS_FALLBACK = "multitalent_v1_unet_ct"
MASKS = {
    "UteroCervix": ("multitalent_v1_resenc_ct", "Pelvis_Uterus"),
    "Rectum": (CADS, "rectum"), "Sigmoid": (CADS, "sigmoid"),
    "BowelBag": (CADS, "bowel_bag"), "Prostate": (CADS, "prostate"),
    "SeminalVesc": (CADS, "seminal_vesicle"), "SmallBowel": ("total", "small_bowel"),
    "Colon": ("total", "colon"), "Bladder": ("total", "urinary_bladder"),
    "Femur_R": ("total", "femur_right"), "Femur_L": ("total", "femur_left"),
}


MALE = {"Prostate", "SeminalVesc", "PenileBulb"}
FEMALE = {"UteroCervix", "Adnexa_R", "Adnexa_L"}


def indicated(category, sex, applicator):
    organs = TABLE[category].copy()
    if category == "GI":
        organs.update(MALE if sex == "male" else FEMALE)
    if sex == "female":
        organs -= MALE
    if not applicator:
        organs.discard("Sigmoid")
    return organs


def resolve_case(category, applicator, sex="unknown"):
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0", protocol_id=ID,
                facts=dict(tumor_category=category, uterine_applicator=applicator, sex=sex))
    return resolve(PROTOCOL, case, SOURCES, CURRENCY, vocabulary=read_json(DATA / "facts.json"))


@needs_texts
@pytest.mark.skipif(RULES is None, reason="Private quotation index with oarm2.json absent")
def test_index():
    report = validate_protocol(PROTOCOL, rules_dir=RULES)
    for key in ("notes", "manual_evidence", "qualified_distances", "clip_borders", "zero_distances"):
        assert report[key] == []


@pytest.mark.parametrize("category", [*TABLE, "unknown"])
@pytest.mark.parametrize("applicator", [True, False, "unknown"])
@pytest.mark.parametrize("sex", ["male", "female", "unknown"])
def test_checklist(category, applicator, sex):
    spec, plan = resolve_case(category, applicator, sex)
    possibilities = [indicated(c, s, a)
                     for c in (TABLE if category == "unknown" else [category])
                     for s in (["male", "female"] if sex == "unknown" else [sex])
                     for a in ([True, False] if applicator == "unknown" else [applicator])]
    if sex == "unknown":
        assert ("sex" in plan["unanswered_not_needed"]) == (category == "GYN")
    check_corrections(plan)
    check_corrections(spec)
    assert plan["volumes"] == []
    entries = list(plan["organs_at_risk"].values())
    assert len(entries) == 15
    assert {v["name"] for v in entries} == set.union(*TABLE.values())
    build = set()
    for entry in entries:
        name = entry["name"]
        possible = {name in organs for organs in possibilities}
        if len(possible) > 1:
            status = "unresolved"
        elif True not in possible:
            status = "excluded"
        else:
            status = "included"
            if name not in MANUAL:
                build.add(name)
            elif name == "AnoRectum":
                assert entry["definition_match"] == "unavailable" and "source" not in entry
                assert entry["state"] == "to be drawn manually"
                assert len(entry["rules_not_executed"]) == 4
            else:
                assert entry["action"] == "to be drawn manually"
        assert entry["status"] == status, name
    assert ({v["name"] for v in spec["structures"]} if spec else set()) == build


def test_uterocervix_review():
    spec, plan = resolve_case("GYN", "unknown")
    organ = plan["organs_at_risk"]["uterocervix"]
    assert organ["definition_match"] == "approximation"
    assert organ["source"]["task"] == MASKS["UteroCervix"][0]
    assert organ["alternatives"] == [
        {"kind": "model", "task": UTERUS_FALLBACK, "roi": "Pelvis_Uterus"}
    ]
    assert "entire cervix" in organ["definition_note"]
    assert "add any missing portion" in organ["definition_note"]
    output, = [s for s in spec["structures"] if s["name"] == "UteroCervix"]
    assert output["annotations"]["constructibility"] == "partial"
    rule, categories = output["annotations"]["rules_not_executed"]
    assert "entire cervix" in rule["reason"] and "add any missing portion" in rule["reason"]
    assert "female atlas" in categories["reason"]
    assert {ref["rule_id"] for ref in rule["rule_refs"]} == {"oar-010", "oar-022"}


def check_corrections(value):
    if isinstance(value, list):
        if any(isinstance(r, dict) and "ascending colon" in r.get("quote", "").lower() for r in value):
            assert any(r.get("rule_id") == "erro-001" for r in value)
        for item in value:
            check_corrections(item)
    elif isinstance(value, dict):
        for item in value.values():
            check_corrections(item)


def test_roles_and_bowel_limits():
    organs = PROTOCOL["organs_at_risk"]
    for key in ("prostate", "seminalvesc"):
        assert organs[key]["required"] is False
        assert "uninvolved with cancer" in organs[key]["rules_not_executed"][0]["reason"]
    for key in ("colon", "smallbowel", "bowelbag"):
        reason = organs[key]["rules_not_executed"][-1]["reason"]
        assert "stop these PTVs" in reason and "where the bowel contours stop" in reason
    colon = organs["colon"]
    assert "Remove rectum and anus if present" in colon["definition_note"]
    reason = colon["rules_not_executed"][1]["reason"]
    assert all(k in reason for k in ("rectosigmoid flexure", "mesorectal fascia", "underdosing",
                                     "AnoRectumSig and Mesorectum", "draws neither target"))


@needs_texts
def test_erratum_accompanies_the_corrected_passage():
    check_corrections(PROTOCOL)


def test_erratum():
    entries = [*PROTOCOL["organs_at_risk"].values(), *PROTOCOL["volumes"]]
    for entry in entries:
        for rule in entry["rules_not_executed"]:
            assert "ascending colon" not in rule["reason"].lower()
    rules = PROTOCOL["organs_at_risk"]["sigmoid"]["rules_not_executed"]
    correction, = [r for r in rules if "descending colon" in r["reason"]]
    assert {"erro-001", "oar-003"} <= {r["rule_id"] for r in correction["rule_refs"]}


@pytest.mark.parametrize("category,applicator", [
    ("GU", True), ("GI", True), ("GYN", True), ("GYN", False), ("GYN", "unknown"),
])
def test_checked_export(category, applicator, synthetic_ct, tmp_path):
    sex = "male" if category == "GU" else "female"
    spec, plan = resolve_case(category, applicator, sex)
    copied = indicated(category, sex, applicator is True) - MANUAL
    if applicator is not True:
        copied.discard("Sigmoid")
    model = synthetic_mask(tmp_path)
    image = nib.load(model)
    np.testing.assert_allclose(image.header.get_zooms(), [1, 1, 2])
    masks, expected = {}, {}
    for offset, (name, (task, roi)) in enumerate(MASKS.items()):
        data = np.roll(np.asarray(image.dataobj), offset, axis=0)
        path = tmp_path / f"{name}.nii.gz"
        nib.save(nib.Nifti1Image(data, image.affine), path)
        if name == "UteroCervix" and applicator is False:
            task = UTERUS_FALLBACK
        masks.setdefault(task, {})[roi] = path.name
        if name in copied:
            expected[name] = data
    assert set(expected) == copied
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
