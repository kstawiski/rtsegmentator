"""SFRO pelvic organs at risk. Synthetic CT and contours only."""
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
ID = "pelvic-oar-sfro-2025"
PROTOCOL = read_protocol(DATA / "protocols" / f"{ID}.json")
ORGANS = {o["name"]: o for o in PROTOCOL["organs_at_risk"].values()}
SOURCES = read_json(DATA / "sources.json")
CURRENCY = currency_state("2026-12-24", data=DATA)
RULES = next((path for path in (
    *([Path(os.environ["GUIDELINE_RULES_DIR"])] if "GUIDELINE_RULES_DIR" in os.environ else []),
    *(parent / "guideline_rules" for parent in (ROOT, *ROOT.parents))
) if (path / "p41205455m.json").is_file()), None)

MANUAL = "to be drawn manually"
OFF = "not indicated by the answers given"
OPEN = "unresolved"
# The state of each organ for a man, a woman and an unanswered question.
STATES = {
    "ExtGenitalOrgans": (MANUAL, MANUAL, MANUAL),
    "Uterus": (OFF, "included", OPEN),
    "Ovaries_Adnexa": (OFF, MANUAL, OPEN),
    "Prostate": ("included", OFF, OPEN),
    "SeminalVesicles": ("included", OFF, OPEN),
    "PenileBulb": (MANUAL, OFF, OPEN),
    "Testes": (MANUAL, OFF, OPEN),
    "Bladder": ("included", "included", "included"),
    "LumbosacralPlex": (MANUAL, MANUAL, MANUAL),
    "CaudaEquina": (MANUAL, MANUAL, MANUAL),
    "PelvicBones": (MANUAL, MANUAL, MANUAL),
    "Rectum": ("included", "included", "included"),
    "Anorectum": (MANUAL, MANUAL, MANUAL),
    "Sigmoid": ("included", "included", "included"),
    "BowelBag": ("included", "included", "included"),
    "Colon": ("included", "included", "included"),
    "Uterocervix": (OFF, MANUAL, OPEN),
    "Adnexa_R": (OFF, MANUAL, OPEN),
    "Adnexa_L": (OFF, MANUAL, OPEN),
    "Femur_R": ("included", "included", "included"),
    "Femur_L": ("included", "included", "included"),
    "BM_OsCoxae": (MANUAL, MANUAL, MANUAL),
    "BM_LumbosacSpine": (MANUAL, MANUAL, MANUAL),
    "BM_FemoralHeads": (MANUAL, MANUAL, MANUAL),
}
MASKS = {
    "Bladder": ("total", "urinary_bladder"),
    "Rectum": ("cads_open_556_rt_oars", "rectum"),
    "Sigmoid": ("cads_open_556_rt_oars", "sigmoid"),
    "BowelBag": ("cads_open_556_rt_oars", "bowel_bag"),
    "Colon": ("total", "colon"),
    "Femur_R": ("total", "femur_right"),
    "Femur_L": ("total", "femur_left"),
    "Prostate": ("cads_open_556_rt_oars", "prostate"),
    "SeminalVesicles": ("cads_open_556_rt_oars", "seminal_vesicle"),
    "Uterus": ("multitalent_v1_resenc_ct", "Pelvis_Uterus"),
}
# Limits printed in Table 5. A direction that is not listed has a dash in the table.
LIMITS = {
    "ExtGenitalOrgans": dict(cranial="pubic symphysis", caudal="perineum", anterior="pubic bone",
                             posterior="perineal body", lateral="ischial tuberosities", medial="midline"),
    "Uterus": dict(cranial="uterine fundus", caudal="cervix", anterior="bladder", posterior="rectum",
                   lateral="broad ligament", medial="uterine cavity"),
    "Ovaries_Adnexa": dict(cranial="iliac crest", caudal="pelvic floor", anterior="broad ligament",
                           posterior="ureter", lateral="pelvic sidewall", medial="uterus"),
    "PenileBulb": dict(cranial="proximal edge of the corpus spongiosum",
                       caudal="inferior border of the ischial tuberosities", anterior="corpus spongiosum",
                       posterior="levator ani muscles", lateral="paired crura", medial="urethra"),
    "Testes": dict(cranial="head of the epididymis", caudal="base of the testis", anterior="scrotal skin",
                   posterior="epididymis", lateral="spermatic cord"),
    "LumbosacralPlex": dict(cranial="level of the L4 vertebral body",
                            caudal="superior portion of the femoral neck", anterior="iliac vessels",
                            posterior="sacral ala", lateral="iliacus muscle",
                            medial="medial portion of the neural foramina"),
    "CaudaEquina": dict(cranial="conus medullaris", caudal="coccyx", anterior="vertebral bodies",
                        posterior="dura mater", lateral="neural foramen", medial="spinal canal"),
    "PelvicBones": dict(cranial="iliac crest", caudal="ischial tuberosity", anterior="pubic symphysis",
                        posterior="sacrum", lateral="acetabulum"),
    "Rectum": dict(cranial="rectosigmoid junction", caudal="ischial tuberosities",
                   posterior="presacral space", medial="rectal lumen"),
    "Anorectum": dict(cranial="rectosigmoid junction", caudal="anal verge", medial="rectal lumen"),
    "Sigmoid": dict(cranial="descending colon", caudal="rectosigmoid junction"),
    "BowelBag": dict(cranial="most superior bowel loop", caudal="most inferior bowel loop"),
    "Colon": dict(cranial="hepatic flexure", caudal="sigmoid colon"),
    "Uterocervix": dict(cranial="uterine fundus", caudal="cervical os", anterior="bladder", posterior="rectum"),
    "Adnexa_R": dict(cranial="superior iliac crest", caudal="pelvic floor", lateral="right pelvic wall"),
    "Adnexa_L": dict(cranial="superior iliac crest", caudal="pelvic floor", lateral="left pelvic wall"),
    "Femur_R": dict(cranial="femoral head", caudal="lesser trochanter"),
    "Femur_L": dict(cranial="femoral head", caudal="lesser trochanter"),
}
# Table 9 as printed. The headings do not fit the landmarks.
MARROW = {
    "BM_OsCoxae": dict(cranial="anterior iliac crest", caudal="posterior iliac spine", anterior="iliac crest",
                       posterior="ischial tuberosity", lateral="sacrum", medial="lateral edge of the iliac wing"),
    "BM_LumbosacSpine": dict(cranial="anterior surface of the vertebral bodies", caudal="spinous processes",
                             anterior="first lumbar vertebra", posterior="first sacral vertebra",
                             lateral="vertebral canal", medial="transverse processes"),
    "BM_FemoralHeads": dict(cranial="anterior aspect of the femoral neck",
                            caudal="posterior aspect of the femoral neck", anterior="femoral head",
                            posterior="lesser trochanter", lateral="medial femoral neck",
                            medial="lateral femoral neck"),
}
DIRECTIONS = ("cranial", "caudal", "anterior", "posterior", "lateral", "medial")


def resolve_case(sex="unknown"):
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0", protocol_id=ID, facts=dict(sex=sex))
    return resolve(PROTOCOL, case, SOURCES, CURRENCY, vocabulary=read_json(DATA / "facts.json"))


def text(organ):
    return " ".join(rule["reason"] for rule in organ["rules_not_executed"])


@needs_texts
@pytest.mark.skipif(RULES is None, reason="Private quotation index with p41205455m.json absent")
def test_index():
    report = validate_protocol(PROTOCOL, rules_dir=RULES)
    for key in ("manual_evidence", "qualified_distances", "clip_borders", "zero_distances"):
        assert report[key] == []


@pytest.mark.parametrize("column,sex", list(enumerate(["male", "female", "unknown"])))
def test_checklist(column, sex):
    spec, plan = resolve_case(sex)
    expected = {name: row[column] for name, row in STATES.items()}
    assert {e["name"]: e["state"] for e in plan["organs_at_risk"].values()} == expected
    assert plan["volumes"] == []
    assert plan["unknown_facts"] == (
        {"sex": {"question": "What is the patient's sex?"}} if sex == "unknown" else {})
    built = {name for name, state in expected.items() if state == "included"}
    assert {s["name"] for s in spec["structures"]} == built
    assert built <= MASKS.keys()


def test_masks_and_labels():
    fact, = PROTOCOL["facts"].values()
    assert fact["labels"] == dict(male="Male", female="Female")
    assert {n: (o["source"]["task"], o["source"]["roi"]) for n, o in ORGANS.items() if "source" in o} == MASKS
    for name in MASKS:
        match = "equivalent" if name == "Bladder" else "approximation"
        assert ORGANS[name]["definition_match"] == match
    # These organs can be absent after surgery. A missing contour does not stop the plan.
    assert {n for n in MASKS if not ORGANS[n]["required"]} == {"Prostate", "SeminalVesicles", "Uterus"}


@pytest.mark.parametrize("name", LIMITS)
def test_limits_of_table_5(name):
    said = text(ORGANS[name])
    found = {d.lower(): limit for d, limit in re.findall(r"(\w+) limit: ([^.]+)\.", said)}
    assert found == LIMITS[name]
    missing = [d for d in DIRECTIONS if d not in LIMITS[name]]
    silent = re.findall(r"Table 5 gives no ([\w, ]+?) limits?\b", said)
    if not missing:
        assert silent == []
    elif silent == ["other"]:
        assert len(missing) == 4
    else:
        assert re.findall(r"\w+", silent[0].replace(" or ", " ")) == missing


def test_copied_bladder_shows_its_limits():
    # The copied contour matches its row, so the limits are a check and not unfinished work.
    assert "rules_not_executed" not in ORGANS["Bladder"]
    limits, silent = [a["text"] for a in ORGANS["Bladder"]["advice"]][:2]
    assert re.findall(r"(\w[\w ]*) \((\w+)\)", limits.replace(") and ", "), ")) == [
        ("bladder dome", "cranial"), ("bladder neck", "caudal"), ("pubic symphysis", "anterior"),
        ("rectum", "posterior"), ("obturator muscles", "lateral")]
    assert silent == "Table 5 gives no medial limit."


def test_rows_printed_twice():
    prostate, vesicles = text(ORGANS["Prostate"]), text(ORGANS["SeminalVesicles"])
    assert "One row gives the bladder neck as cranial limit and the urogenital diaphragm as caudal limit." in prostate
    assert "The other row gives the bladder base and the prostatic apex." in prostate
    assert ("Anterior limit: pubic symphysis. Posterior limit: rectum. Lateral limit: levator ani. "
            "Medial limit: prostatic urethra.") in prostate
    assert "One row gives the bladder as cranial limit. The other row gives the bladder base." in vesicles
    assert "Both rows give the prostate as caudal limit and the rectum as posterior limit." in vesicles
    assert "One row adds the bladder as anterior limit and the prostate gland as lateral limit." in vesicles
    assert "The other row gives neither. No row gives a medial limit." in vesicles


@pytest.mark.parametrize("name", MARROW)
def test_marrow_limits_as_printed(name):
    _, limits, remark = [r["reason"] for r in ORGANS[name]["rules_not_executed"]][:3]
    assert limits.startswith("Limits as printed in Table 9.")
    assert {d.lower(): v for d, v in re.findall(r"(\w+): ([^.]+)\.", limits)} == MARROW[name]
    assert "do not fit these landmarks" in remark
    assert "Check the direction of each limit before drawing." in remark
    assert any("studies recommend" in a["text"] for a in ORGANS[name]["advice"])


def test_open_questions_of_the_text():
    for name, words in {
        "Uterus": "uterine cavity", "Prostate": "prostatic urethra", "Rectum": "rectal lumen",
        "Anorectum": "rectal lumen", "PelvicBones": "sacrum", "Femur_R": "lesser trochanter",
        "Femur_L": "lesser trochanter",
    }.items():
        assert f"Table 5 does not say whether the contour includes the {words}." in text(ORGANS[name])
    assert "It does not say whether the colon contour includes the sigmoid" in text(ORGANS["Colon"])
    assert "both as parts of the structure and as its limits" in text(ORGANS["PenileBulb"])


def test_reader_sentences():
    def check(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key not in {"quote", "locator"}:
                    check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        elif isinstance(value, str):
            assert not re.search(r"\bL\d{2,}|\bline\s+\d+|—|p41205455\.txt", value, re.I)

    check(PROTOCOL)
    for sex in ("male", "female", "unknown"):
        check(resolve_case(sex)[1])


@pytest.mark.parametrize("sex", ["male", "female"])
def test_checked_export(sex, synthetic_ct, tmp_path):
    spec, plan = resolve_case(sex)
    model = synthetic_mask(tmp_path)
    affine = nib.load(model).affine
    copied = [name for name, row in STATES.items() if row[sex == "female"] == "included"]
    masks, expected, corners = {}, {}, {}
    for i, name in enumerate(copied):
        # One block per organ. The image axes run to the left, the back and the head in DICOM coordinates.
        low = np.array([3 * i + 1, 2 * i + 2, 1 + i % 3])
        high = low + [4, 6 + i % 2, 5]
        data = np.zeros((32, 32, 12), np.uint8)
        data[tuple(slice(a, b) for a, b in zip(low, high))] = 1
        path = tmp_path / f"{name}.nii.gz"
        nib.save(nib.Nifti1Image(data, affine), path)
        task, roi = MASKS[name]
        masks.setdefault(task, {})[roi] = path.name
        expected[name] = data
        corners[name] = low * [1, 1, 2], (high - 1) * [1, 1, 2]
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
        np.testing.assert_allclose(mask.affine, affine)
        np.testing.assert_array_equal(np.asarray(mask.dataobj), expected[entry["name"]])
    ds = pydicom.dcmread(tmp_path / "targets.rtstruct.dcm")
    types = {v.ReferencedROINumber: v.RTROIInterpretedType for v in ds.RTROIObservationsSequence}
    assert {r.ROIName: types[r.ROINumber] for r in ds.StructureSetROISequence} == dict.fromkeys(expected, "ORGAN")
    for roi in ds.StructureSetROISequence:
        partial = "Partial: manual editing required" in roi.get("ROIDescription", "")
        assert partial == (roi.ROIName != "Bladder")
    names = {r.ROINumber: r.ROIName for r in ds.StructureSetROISequence}
    assert len(ds.ROIContourSequence) == len(expected)
    for roi in ds.ROIContourSequence:
        points = np.concatenate([np.array(c.ContourData, float).reshape(-1, 3) for c in roi.ContourSequence])
        low, high = corners[names[roi.ReferencedROINumber]]
        np.testing.assert_allclose(points.min(axis=0), low)
        np.testing.assert_allclose(points.max(axis=0), high)
