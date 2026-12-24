"""GFRU 2024 pelvic nodal consensus. All images and masks are synthetic."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import nibabel as nib
import numpy as np
import pydicom
import pytest

from clinical_llm import explain
from guideline_registry import currency_state, resolve, validate_protocol
from guideline_registry.protocol_schema import check_schema, read_json
from guideline_registry.quotations import read_protocol
from quotation_texts import needs_texts
from test_target_export import synthetic_mask

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "guidelines"
ID = "prostate-nodes-gfru-2024"
PROTOCOL = read_protocol(DATA / "protocols" / f"{ID}.json")
SOURCES = read_json(DATA / "sources.json")
VOCABULARY = read_json(DATA / "facts.json")
CURRENCY = currency_state("2026-12-24", data=DATA)
INDEXES = [Path(os.environ["GUIDELINE_RULES_DIR"])] if "GUIDELINE_RULES_DIR" in os.environ else [
    parent / "guideline_rules" for parent in (ROOT, *ROOT.parents)]
RULES = next((path for path in INDEXES if (path / "gfrunm.json").is_file()), None)
NAMES = ["CTV_Iliac", "CTV_Obturator", "CTV_Presacral"]
VOLUMES = {v["name"]: v for v in PROTOCOL["volumes"]}


def plan_for(**facts):
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0", protocol_id=ID, facts=facts)
    spec, plan = resolve(PROTOCOL, case, SOURCES, CURRENCY, vocabulary=VOCABULARY)
    check_schema(plan, "target-plan")
    return spec, plan


@needs_texts
@pytest.mark.skipif(RULES is None, reason="Private quotation index with gfrunm.json absent. Set GUIDELINE_RULES_DIR.")
def test_index():
    report = validate_protocol(PROTOCOL, rules_dir=RULES)
    sides = [(variant, side) for variant in ("extend", "planning_volume", "stop")
             for side in ("anterior_mm", "left_mm", "posterior_mm", "right_mm")]
    assert sorted((e["variant"], e["field"]) for e in report["manual_evidence"]) == sides
    assert {e["reason_code"] if isinstance(e["reason_code"], str) else tuple(e["reason_code"])
            for e in report["manual_evidence"]} <= {"table_header", ("table_header",)}
    assert len(report["zero_distances"]) == 6
    assert report["qualified_distances"] == report["clip_borders"] == report["notes"] == []


# Each state string follows CTV_Iliac, CTV_Obturator, CTV_Presacral.
STATES = {"I": "included", "M": "to be drawn manually", "E": "not indicated by the answers given",
          "U": "unresolved"}
TABLE = [
    (True, "stop", "IMM"),
    (True, "extend", "IMM"),
    (True, "planning_volume", "IMM"),
    (False, "stop", "EEE"),
    (False, "extend", "EEE"),
    (False, "planning_volume", "EEE"),
]


def check_states(plan, expected):
    assert [v["name"] for v in plan["volumes"]] == NAMES
    assert [v["state"] for v in plan["volumes"]] == [STATES[s] for s in expected]


@pytest.mark.parametrize("treat,bowel,expected", TABLE)
def test_every_assignment(treat, bowel, expected):
    spec, plan = plan_for(treat_pelvic_nodes=treat, bowel_margin=bowel)
    assert not plan["unknown_facts"]
    check_states(plan, expected)
    assert bool(spec) == treat
    if not treat:
        return
    built, = spec["structures"]
    assert built["name"] == "CTV_Iliac"
    assert plan["volumes"][0]["effective_constructibility"] == "partial"
    assert ("bowel_bag" in spec["inputs"]) == (bowel == "stop")
    bowel_rules = [r["reason"] for r in plan["volumes"][0]["rules_not_executed"] if r["reason"].startswith("Bowel.")]
    assert len(bowel_rules) == 1
    assert {"stop": "stops the margin at the bowel bag", "extend": "how far the margin extends",
            "planning_volume": "planning organ at risk volume"}[bowel] in bowel_rules[0]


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


def test_questions_and_labels():
    facts = PROTOCOL["facts"]
    spec, plan = plan_for()
    assert spec is None
    check_states(plan, "UUU")
    assert set(plan["unknown_facts"]) == set(facts) == {"treat_pelvic_nodes", "bowel_margin"}
    for key, fact in facts.items():
        assert plan["unknown_facts"][key]["question"] == fact["question"]
        assert fact["question"].endswith("?")
        if "values" in fact:
            assert set(fact["values"]) == set(fact["labels"])
            assert all(label.strip() for label in fact["labels"].values())
    # Only the bowel question stays open once treatment is chosen. Nothing stays open without treatment.
    spec, plan = plan_for(treat_pelvic_nodes=True)
    check_states(plan, "UMM")
    assert spec is None and set(plan["unknown_facts"]) == {"bowel_margin"}
    _, plan = plan_for(treat_pelvic_nodes=False)
    check_states(plan, "EEE")
    # Saved lines cited by the protocol have two or three digits, vertebral levels have one.
    for obj in (PROTOCOL, plan, plan_for(treat_pelvic_nodes=True, bowel_margin="stop")[1]):
        assert not [s for s in reader_strings(obj) if re.search(r"\bL\d{2}|gfrun\.txt|—", s)]


BORDERS = [
    ("CTV_Iliac", "Vessels.", ["artery and the vein", "common, external and internal"]),
    ("CTV_Iliac", "Margin.", ["7 mm in the axial plane", "nothing above or below", "around the vessels", "mandatory"]),
    ("CTV_Iliac", "Crop.", ["Muscle and bone are always excluded", "pelvic organs", "by hand"]),
    ("CTV_Iliac", "Common iliac area, cranial", ["aortic bifurcation", "approximately the L4-L5", "para-aortic"]),
    ("CTV_Iliac", "Common iliac area, posterior", ["iliopsoas", "anterior edge of the lumbar and sacral vertebrae",
                                                   "Do not enter the sacral foramen", "should be widened posteriorly "
                                                   "and laterally", "Cuneo and Marcille"]),
    ("CTV_Iliac", "Common iliac area, medial", ["lateral edge of the lumbar", "presacral area"]),
    ("CTV_Iliac", "Common iliac area, anterior", ["7 mm around", "except at the lumbosacral fossa", "iliopsoas"]),
    ("CTV_Iliac", "Common iliac area, caudal", ["internal and external iliac areas begin"]),
    ("CTV_Iliac", "External iliac area, caudal", ["horizontal path above the upper edge of the iliopubic ramus",
                                                  "coronal plane", "inguinal"]),
    ("CTV_Iliac", "External iliac area, lateral", ["sartorius", "rectus femoris", "iliac bone", "obturator internus"]),
    ("CTV_Iliac", "External iliac area, other", ["Posteriorly, it meets the obturator area", "pelvic organs"]),
    ("CTV_Iliac", "Internal iliac area, caudal", ["middle rectal", "internal pudendal", "inferior gluteal"]),
    ("CTV_Iliac", "Internal iliac area, posterior", ["piriformis", "medial edge of the iliac bone"]),
    ("CTV_Iliac", "Internal iliac area, medial", ["presacral area", "7 mm margin adjusted for pelvic organs"]),
    ("CTV_Iliac", "Internal iliac area, cranial", ["common iliac area", "Anteriorly, it meets the obturator area"]),
    ("CTV_Obturator", "Strip.", ["18 to 22 mm wide", "medial to the inner edge of the obturator internus",
                                 "iliopubic ramus", "iliopsoas", "minimum of 18 mm", "either 18 or 22 mm"]),
    ("CTV_Obturator", "Cranial border.", ["internal and external iliac veins converge"]),
    ("CTV_Obturator", "Caudal border.", ["horizontal plane that touches the upper edge of the pubic symphysis"]),
    ("CTV_Obturator", "Anterior border.", ["Caudally, use the coronal plane tangent to the anterior edges of the iliac "
                                           "bones", "inguinal", "Cranially, join the external iliac area"]),
    ("CTV_Obturator", "Posterior border.", ["Caudally, use the coronal plane tangent to the posterior edges of the iliac "
                                            "bones", "mesorectal fascia", "piriformis", "internal iliac area"]),
    ("CTV_Obturator", "Organs.", ["prostate", "seminal vesicles", "mesorectum"]),
    ("CTV_Presacral", "Strip.", ["12 mm deep in front of the sacrum", "bowel and the peritoneal bag"]),
    ("CTV_Presacral", "Cranial border.", ["sacral promontory", "common iliac veins", "proximal common iliac",
                                           "Table 2 gives S" + "1-S3"]),
    ("CTV_Presacral", "Caudal border.", ["lower edge of S3", "S3-S4"]),
    ("CTV_Presacral", "Posterior border.", ["anterior edge of the sacrum", "sacral foramina"]),
    ("CTV_Presacral", "Lateral border.", ["piriformis", "internal and common iliac areas"]),
]


@pytest.mark.parametrize("name,start,words", BORDERS)
def test_manual_borders(name, start, words):
    _, plan = plan_for(treat_pelvic_nodes=True, bowel_margin="extend")
    volume = next(v for v in plan["volumes"] if v["name"] == name)
    reason, = [r["reason"] for r in volume["rules_not_executed"] if r["reason"].startswith(start)]
    assert [w for w in words if w not in reason] == []


def test_border_table_is_complete():
    held = [(v["name"], r["reason"]) for v in PROTOCOL["volumes"] for r in v["rules_not_executed"]]
    assert len(held) == len(BORDERS)
    assert all(any(n == name and reason.startswith(start) for n, start, _ in BORDERS) for name, reason in held)


def test_target_and_figures():
    for name in NAMES:
        target = VOLUMES[name]["part_of_target"]
        assert target["name"] == "Pelvic nodal CTV"
        assert set(target["with"]) == set(NAMES) - {name}
    _, plan = plan_for(treat_pelvic_nodes=True, bowel_margin="stop")
    figures = {k for k, v in PROTOCOL["anatomy"].items() if v["definition_match"] == "unavailable"}
    assert len(figures) == 10
    assert set(plan["visual_references"]) == figures
    assert PROTOCOL["organs_at_risk"] == PROTOCOL["parameters"] == {}


def test_summary_states_the_missing_distances():
    _, plan = plan_for(treat_pelvic_nodes=True, bowel_margin="stop")
    part = explain(plan).split("## CTV_Iliac (")[1].split("\n## ")[0]
    for side in ("Superior", "Inferior"):
        assert f"{side} 0 mm. The cited passage gives no distance." in part
    executed = part.split("Executed:")[1].split("Guideline distances:")[0].splitlines()
    assert [line for line in executed if "Table 2" in line] == [line for line in executed if " mm" in line] != []


@pytest.mark.parametrize("bowel", ["stop", "extend", "planning_volume"])
def test_checked_export(synthetic_ct, tmp_path, bowel):
    spec, plan = plan_for(treat_pelvic_nodes=True, bowel_margin=bowel)
    model = synthetic_mask(tmp_path)
    image = nib.load(model)
    # Voxels are 1 x 1 x 2 mm. x runs to the patient's left, y to posterior, z to superior.
    x, y, z = np.indices(image.shape)
    masks = {}

    def add(task, roi, mask):
        path = tmp_path / f"{roi}.nii.gz"
        nib.save(nib.Nifti1Image(mask.astype("uint8"), image.affine), path)
        masks.setdefault(task, {})[roi] = path.name

    def box(x0, x1, y0, y1, z0=0, z1=11):
        return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1) & (z >= z0) & (z <= z1)

    vessels = np.zeros(image.shape, dtype=bool)
    margin = np.zeros(image.shape, dtype=bool)
    for roi, x0, y0 in [("iliac_artery_right", 9, 12), ("iliac_vena_right", 9, 17),
                        ("iliac_artery_left", 20, 12), ("iliac_vena_left", 20, 17)]:
        vessel = box(x0, x0 + 1, y0, y0 + 1, 4, 7)
        add("total", roi, vessel)
        vessels |= vessel
        dx = np.maximum(0, np.maximum(x0 - x, x - x0 - 1))
        dy = np.maximum(0, np.maximum(y0 - y, y - y0 - 1))
        margin |= (dx ** 2 + dy ** 2 <= 49) & (z >= 4) & (z <= 7)
    # Each crop mask cuts the margin. Bone and bowel also touch a vessel, which must stay.
    crops = {("cads_open_559_body_regions", "bones"): box(22, 25, 21, 23) | box(21, 21, 18, 23),
             ("cads_open_559_body_regions", "muscle"): box(5, 7, 20, 22),
             ("total", "urinary_bladder"): box(14, 16, 8, 12)}
    bag = box(18, 22, 7, 12, 6, 9)
    assert (bag & vessels).any() and (crops["cads_open_559_body_regions", "bones"] & vessels).any()
    add("cads_open_556_rt_oars", "bowel_bag", bag)
    expected = margin.copy()
    for (task, roi), mask in crops.items():
        assert (mask & expected & ~vessels).any()
        add(task, roi, mask)
        expected &= ~mask
    if bowel == "stop":
        assert (bag & expected & ~vessels).any()
        expected &= ~bag
    expected |= vessels

    (tmp_path / "spec.json").write_text(json.dumps(spec))
    (tmp_path / "masks.json").write_text(json.dumps(masks))
    output = subprocess.run(
        [sys.executable, ROOT / "build_targets.py", "--dicom", synthetic_ct, "--model-input", model,
         "--spec", tmp_path / "spec.json", "--masks-json", tmp_path / "masks.json", "--output-dir", tmp_path],
        capture_output=True, text=True)
    assert output.returncode == 0, output.stderr
    gate = json.loads(output.stdout.splitlines()[-1])
    assert gate["valid"] and gate["rois"] == 1
    assert all(v["roundtrip_dice"] == 1 for v in gate["physical_roundtrip"].values())
    result = read_json(tmp_path / "target_result.json")
    assert result["spec_sha256"] == plan["spec_sha256"]
    item, = result["structures"]
    assert (item["name"], item["outcome"]) == ("CTV_Iliac", "constructed")
    # The vessels span 9 to 21, 12 to 18 and 8 to 14 mm. The margin adds 7 mm in plane and nothing above or below.
    assert item["bounds_lps_mm"] == [[9 - 7, 12 - 7, 8], [21 + 7, 18 + 7, 14]]
    np.testing.assert_array_equal(nib.load(tmp_path / item["mask"]).dataobj, expected)
    ds = pydicom.dcmread(tmp_path / "targets.rtstruct.dcm")
    roi, = ds.StructureSetROISequence
    assert roi.ROIName == "CTV_Iliac"
    assert roi.ROIDescription.startswith("Partial: manual editing required")
    assert ds.RTROIObservationsSequence[0].RTROIInterpretedType == "CTV"
