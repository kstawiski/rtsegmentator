"""NRG pelvic nodal atlas. All images and supplied contours are synthetic."""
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
from test_target_export import synthetic_mask

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "guidelines"
ID = "prostate-nodes-nrg-2021"
PROTOCOL = read_protocol(DATA / "protocols" / f"{ID}.json")
SOURCES = read_json(DATA / "sources.json")
CURRENCY = currency_state("2026-12-16", data=DATA)
INDEXES = [Path(os.environ["GUIDELINE_RULES_DIR"])] if "GUIDELINE_RULES_DIR" in os.environ else [
    parent / "guideline_rules" for parent in (ROOT, *ROOT.parents)]
RULES = next((path for path in INDEXES if (path / "nrgm2.json").is_file()), None)


def plan_for(facts, **parameters):
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                protocol_id=ID, facts=facts, parameter_selections=parameters)
    spec, plan = resolve(PROTOCOL, case, SOURCES, CURRENCY, vocabulary=read_json(DATA / "facts.json"))
    check_schema(plan, "target-plan")
    return spec, plan


@needs_texts
@pytest.mark.skipif(RULES is None, reason="Private quotation index with nrgm2.json absent. Set GUIDELINE_RULES_DIR.")
def test_index():
    report = validate_protocol(PROTOCOL, rules_dir=RULES)
    manual, = report["manual_evidence"]
    assert manual["reason_code"] == ["other_quantity", "option_context"]
    for field in ("zero_distances", "clip_borders", "notes"):
        assert report[field] == []
    entries = report["qualified_distances"]
    assert len(entries) == 2
    assert all(e["qualifier"] == "approximate" and e["value_mm"] == [5, 7] for e in entries)
    assert {(e["parameter"], e.get("variant"), e["rule_id"]) for e in entries} == {
        ("vessel_margin", None, "nrg-002"),
        ("node_margin", None, "nrg-013")}


@pytest.mark.parametrize("treat,nodes", list(product([True, False], ["negative", "positive"])))
def test_decisions(treat, nodes):
    facts = dict(treat_pelvic_nodes=treat, clinical_pelvic_nodes=nodes)
    spec, result = plan_for(facts, vessel_margin=5, node_margin=7)
    positive = treat and nodes == "positive"
    assert [v["status"] == "included" for v in result["volumes"]] == [treat, positive, positive]
    assert not result["unknown_facts"]
    assert (result["organs_at_risk"]["bowel_loops"]["status"] == "included") == treat
    assert bool(spec) == treat
    if spec:
        base, extension, boost = result["volumes"]
        assert base["effective_constructibility"] == "partial"
        assert base["part_of_target"]["companions"][0]["status"] == extension["status"]
        rules = base["rules_not_executed"]
        text = " ".join(r["reason"] for r in rules)
        assert all(x in text for x in ["steps 1, 7 and 10", "5 to 7 mm", "1 cm", "For postoperative cases",
                                      "rectum is not subtracted", "above and below"])
        manual = set(result["visual_references"])
        assert {"bottom_s3", "piriformis", "iliac_interspace", "acetabulum", "inguinal_ligament",
                "bed_midportion", "surgical_clips", "prostate_sv_junction"} <= manual
        if positive:
            assert extension["effective_constructibility"] == "partial"
            assert boost["constructibility"] == "none" and not boost["outputs"]
        assert not any("psoas" in k for k in spec["inputs"])
    if positive:
        for v in result["volumes"][1:]:
            assert any("Short axis > 8 mm" in r["reason"] for r in v["rules_not_executed"])
    _, pending = plan_for(facts)
    assert bool(pending["volumes"][0]["unresolved_parameters"]) == treat
    with pytest.raises(ValueError, match="outside documented"):
        plan_for(facts, vessel_margin=8)


@pytest.mark.parametrize("nodes,radius", list(product(("negative", "positive"), (5, 7))))
def test_checked_export(synthetic_ct, tmp_path, nodes, radius):
    facts = dict(treat_pelvic_nodes=True, clinical_pelvic_nodes=nodes)
    spec, plan = plan_for(facts, vessel_margin=radius, node_margin=12 - radius)
    model = synthetic_mask(tmp_path)
    image = nib.load(model)
    x, y, z = np.indices(image.shape)

    def run(script, *args):
        return subprocess.run([sys.executable, ROOT / script, "--dicom", synthetic_ct,
                               "--model-input", model, *args], capture_output=True, text=True, check=True)

    extra = []
    if nodes == "positive":
        mapping = tmp_path / "supplied.json"
        mapping.write_text(json.dumps({"SuspiciousNodes": str(model)}))
        supplied = tmp_path / "supplied.dcm"
        run("convert_masks_validate_rtstruct.py", "--masks-json", mapping, "--output", supplied)
        extra = ["--rtstruct", supplied]

    masks = {}

    def add(task, roi, mask):
        file = tmp_path / f"{roi}.nii.gz"
        nib.save(nib.Nifti1Image(mask.astype("uint8"), image.affine), file)
        masks.setdefault(task, {})[roi] = file.name

    # Independent squared distances to four synthetic vessels and a supplied cuboid.
    def squared(lo, hi, axis):
        return np.maximum(0, np.maximum(lo - axis, axis - hi)) ** 2

    dz = 4 * squared(4, 7, z)
    vessels = np.zeros_like(x, dtype=bool)
    for roi, i, j in [("iliac_artery_left", 9, 10), ("iliac_vena_left", 9, 17),
                      ("iliac_artery_right", 19, 10), ("iliac_vena_right", 19, 17)]:
        d = squared(i, i + 2, x) + squared(j, j + 2, y) + dz
        add("total", roi, d == 0)
        vessels |= d <= radius ** 2
    node = squared(6, 13, x) + squared(8, 12, y) + dz <= (12 - radius) ** 2
    excluded = np.zeros_like(vessels)
    for i, roi in enumerate(["bones", "muscle", "urinary_bladder", "small_bowel", "colon"]):
        mask = (x >= 5 + 2*i) & (x < 7 + 2*i) & (y >= 7) & (y <= 9) & (z >= 4) & (z <= 7)
        assert (mask & vessels & node).any()
        add("cads_open_559_body_regions" if i < 2 else "total", roi, mask)
        if roi in ("muscle", "small_bowel"):
            assert (mask & np.asarray(image.dataobj, dtype=bool)).any()
        excluded |= mask
        if roi == "small_bowel":
            loops = mask
    expected = {"CTV_Iliac": vessels & ~excluded, "SmallBowelLoops": loops}
    if nodes == "positive":
        expected["CTV_NodeMargin"] = (node & ~excluded) | np.asarray(image.dataobj, dtype=bool)
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    mapping = tmp_path / "masks.json"
    mapping.write_text(json.dumps(masks))
    output = run("build_targets.py", "--spec", path, "--masks-json", mapping, "--output-dir", tmp_path, *extra)
    gate = json.loads(output.stdout.splitlines()[-1])
    assert gate["valid"] and gate["rois"] == len(expected)
    assert all(v["roundtrip_dice"] == 1 for v in gate["physical_roundtrip"].values())
    result = read_json(tmp_path / "target_result.json")
    assert result["spec_sha256"] == plan["spec_sha256"]
    ds = pydicom.dcmread(tmp_path / "targets.rtstruct.dcm")
    assert {r.ROIName: r.ROIDescription for r in ds.StructureSetROISequence} == {
        name: "Partial: manual editing required" + ("; approximate distance" if name.startswith("CTV_") else "")
              + ("; manual evidence" if name == "CTV_NodeMargin" else "")
        for name in expected}
    for item in result["structures"]:
        assert item["outcome"] == "constructed"
        np.testing.assert_array_equal(nib.load(tmp_path / item["mask"]).dataobj, expected[item["name"]])

    if (nodes, radius) == ("positive", 5):
        missing = tmp_path / "missing"
        run("build_targets.py", "--spec", path, "--masks-json", mapping, "--output-dir", missing)
        entries = read_json(missing / "target_result.json")["structures"]
        assert next(v for v in entries if v["name"] == "CTV_NodeMargin")["reason"] == "missing_required_input"
        ds = pydicom.dcmread(missing / "targets.rtstruct.dcm")
        labels = {r.ROIName: r.ROIDescription for r in ds.StructureSetROISequence}
        assert "CTV_NodeMargin" not in labels
        assert labels["CTV_Iliac"] == "Partial: manual editing required; Pelvic nodal CTV incomplete; approximate distance"


@pytest.mark.parametrize("key", ['prostate_setting'])
def test_removed_facts(key):
    from guideline_registry.protocol_validation import validate_facts
    assert key not in PROTOCOL["facts"]
    with pytest.raises(ValueError, match="unknown fact"):
        validate_facts(PROTOCOL, dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                                     protocol_id=ID, facts={key: "unknown"}))
