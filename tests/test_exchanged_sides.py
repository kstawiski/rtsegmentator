"""moosez 3.2.2 exchanged left and right in the lungs, and every check passed because the contours lay on the masks."""
import copy
import json
import shutil
import subprocess
import sys
import zipfile

from fastapi.testclient import TestClient
import jsonschema
import numpy as np
import pydicom
import pytest

from rtstruct_geometry import contour_centre, exchanged_sides
from structure_labels import side_pairs
from test_result_manifest import SCHEMA
from test_rtstruct_geometry import ROOT, convert, inputs
from test_small_structures import poll
from test_viewer import make_job, make_series

POSITIONS = {"HFS": (1, 0, 0, 0, 1, 0), "HFP": (-1, 0, 0, 0, -1, 0), "FFS": (-1, 0, 0, 0, 1, 0), "FFP": (1, 0, 0, 0, -1, 0)}


@pytest.mark.parametrize("left,right", [
    ("lung_upper_lobe_left", "lung_upper_lobe_right"), ("Eye_L", "Eye_R"), ("ctx-lh-insula", "ctx-rh-insula"),
    ("Left-Hippocampus", "Right-Hippocampus"), ("LungLeft", "LungRight"), ("left lung", "Right lung"),
    ("L_Femur", "R_Femur"), ("Kidney (left)", "Kidney (right)"),
    ("upper_left_canine_fdi23", "upper_right_canine_fdi13"), ("OAR_Eye_AL", "OAR_Eye_AR"), ("OAR_Eye_PL", "OAR_Eye_PR"),
])
def test_names_that_differ_only_in_the_side_are_a_pair(left, right):
    assert side_pairs([right, "liver", left]) == [(left, right)]


def test_other_names_are_no_pair():
    assert side_pairs(["lung_middle_lobe_right", "lung_upper_lobe_left", "vertebrae_L1", "vertebrae_R1", "liver_r2",
                       "left_right_shunt", "bright_spot", "blight_spot", "level", "revel", "Eye_AL", "Eye_PR"]) == []


@pytest.mark.parametrize("left,exchanged", [
    ((60, 0, 0), False), ((-60, 0, 0), True),
    ((-4, 0, 0), False), ((-6, 0, 0), True),      # Two halves that touch the midline.
    ((-10, 40, 0), False), ((-10, 0, -40), False),  # One in front of the other, or one above the other.
    ((-30, 30, 0), True),
])
def test_only_a_clear_exchange_counts(left, exchanged):
    centres = {"Organ_L": np.array(left, float), "Organ_R": np.zeros(3), "Liver": np.ones(3)}
    assert exchanged_sides(centres) == ([("Organ_L", "Organ_R")] if exchanged else [], 1)
    del centres["Organ_R"]
    assert exchanged_sides(centres) == ([], 0)


def test_the_centre_follows_the_area():
    square = np.array([(0, 0), (10, 0), (10, 10), (0, 10)], float)
    pieces = [np.c_[square, np.zeros(4)], np.c_[square / 10 + 50, np.zeros(4)], np.array([[90., 90, 0]])]
    assert contour_centre(pieces) == pytest.approx([5.45, 5.45, 0], abs=.01)


@pytest.mark.parametrize("position", POSITIONS)
@pytest.mark.parametrize("independent", [False, True])
@pytest.mark.parametrize("exchanged", [False, True])
def test_an_exchange_is_named_everywhere(portal, synthetic_ct, tmp_path, position, independent, exchanged):
    source = tmp_path / "source"
    make_series(synthetic_ct, source, POSITIONS[position])
    paths = [pydicom.dcmread(path, stop_before_pixels=True) for path in source.iterdir()]
    assert {ds.ImageOrientationPatient[0] for ds in paths} == {POSITIONS[position][0]}
    masks = np.zeros((2, 48, 32, 6), np.uint8)
    masks[0, 4:12, 8:20, 1:4] = masks[1, 34:42, 8:20, 1:4] = 1  # Low columns are the patient's right in HFS and FFP.
    if POSITIONS[position][0] < 0: masks = masks[::-1]
    names = ["lung_left", "lung_right"] if exchanged else ["lung_right", "lung_left"]
    image, prediction, _ = inputs(source, tmp_path, masks[0] + 2 * masks[1])
    if independent:
        labels = {}
        for name, mask in zip(names, masks):
            (tmp_path / name).mkdir()
            labels[name] = str(inputs(source, tmp_path / name, mask)[1])
        (tmp_path / "masks.json").write_text(json.dumps(labels))
        output = tmp_path / "model_RTSTRUCT.dcm"
        result = subprocess.run([sys.executable, str(ROOT / "convert_masks_validate_rtstruct.py"), "--masks-json",
                                 str(tmp_path / "masks.json"), "--model-input", str(image), "--dicom", str(source),
                                 "--output", str(output)], capture_output=True, text=True)
    else:
        result, output = convert(source, tmp_path, image, prediction, labels=dict(zip("12", names)))
    assert result.returncode == 0, result.stdout + result.stderr

    ds = pydicom.dcmread(output)
    ds.StructureSetLabel, ds.StructureSetName, ds.SeriesDescription = "total", "RTSEG: total", "RTSEG: total"
    ds.save_as(output)
    audit = subprocess.run([sys.executable, str(ROOT / "audit_rtstruct_orientation.py"), "--task", "total", "--dicom",
                            str(source), "--rtstruct", str(output), "--output", str(tmp_path / "audit.json")],
                           capture_output=True, text=True)
    if exchanged:
        assert audit.returncode and "left and right are exchanged: lung_left and lung_right" in audit.stderr
        assert not (tmp_path / "audit.json").exists()
    else:
        assert audit.returncode == 0, audit.stderr
        assert json.loads((tmp_path / "audit.json").read_text())["side_pairs_checked"] == 1

    job = make_job(portal, source)
    shutil.copyfile(output, job / "output/total_RTSTRUCT.dcm")
    (job / "total.log").write_text(result.stderr.replace("model_RTSTRUCT.dcm", "total_RTSTRUCT.dcm"))
    portal.finalize_results(job)
    data = portal.metadata(job)
    line = ("Left and right look exchanged in total: lung_left lies further to the patient's right than its right "
            "counterpart. Do not use these structures. A rare exception is a patient with mirrored organs.")
    assert (line.rstrip(".") in data["detail"]) == exchanged
    with zipfile.ZipFile(job / "rtstruct-results.zip") as archive:
        manifest = json.loads(archive.read("rtsegmentator_manifest.json"))
        if exchanged: assert archive.read("CONVERSION_NOTES.txt").decode() == line + "\n"
    pairs = [{"left": "lung_left", "right": "lung_right"}]
    assert data["exchanged_sides"] == ({"total": pairs} if exchanged else {})
    assert manifest["models"][0].get("exchanged_sides") == (pairs if exchanged else None)
    assert manifest["notes"][:1] == ([line] if exchanged else [])
    published = copy.deepcopy(SCHEMA)  # A reader with the schema of an earlier version accepts the package.
    del published["properties"]["models"]["items"]["properties"]["exchanged_sides"]
    for schema in (SCHEMA, published): jsonschema.validate(manifest, schema)
    assert set(manifest["models"][0]["rtstruct"]["roi_names"]) == set(names)  # Nothing is deleted.
    rois = poll(TestClient(portal.app), f"/api/v1/jobs/{job.name}/viewer")["structure_sets"][0]["rois"]
    assert {roi["name"]: roi.get("exchanged") for roi in rois} == dict.fromkeys(names, True if exchanged else None)
    for _ in range(2):  # Measured, then read from the stored volumes.
        volumes = poll(TestClient(portal.app), f"/api/v1/jobs/{job.name}/volumes")["structures"]
        assert {s["name"]: s.get("exchanged") for s in volumes} == dict.fromkeys(names, True if exchanged else None)


def test_very_small_structures_say_nothing_about_the_sides(portal, synthetic_ct, tmp_path):
    source = tmp_path / "source"
    make_series(synthetic_ct, source)
    mask = np.zeros((48, 32, 6), np.uint8)
    mask[4:8, 8:14, 2], mask[34:38, 8:14, 2] = 1, 2  # 0.048 mL each
    image, prediction, _ = inputs(source, tmp_path, mask)
    result, output = convert(source, tmp_path, image, prediction, labels={"1": "lung_left", "2": "lung_right"})
    assert result.returncode == 0, result.stdout + result.stderr
    record = json.loads(next(line for line in result.stderr.splitlines()
                             if line.startswith("RTSTRUCT_DOUBTS ")).partition(" ")[2])
    assert len(record["small"]) == 2 and record["exchanged"] == []

    # The audit agrees, also when rounding moves the origin of some images sideways.
    for index, path in enumerate(sorted(source.iterdir())):
        ds = pydicom.dcmread(path)
        ds.ImagePositionPatient[0] += .02 * (index % 3)
        ds.save_as(path)
    ds = pydicom.dcmread(output)
    ds.StructureSetLabel, ds.StructureSetName, ds.SeriesDescription = "total", "RTSEG: total", "RTSEG: total"
    ds.save_as(output)
    audit = subprocess.run([sys.executable, str(ROOT / "audit_rtstruct_orientation.py"), "--task", "total", "--dicom",
                            str(source), "--rtstruct", str(output), "--output", str(tmp_path / "audit.json")],
                           capture_output=True, text=True)
    assert audit.returncode == 0, audit.stderr
    assert json.loads((tmp_path / "audit.json").read_text())["side_pairs_checked"] == 0


@pytest.mark.parametrize("spacing, width, hole, checked, shift", [
    ((1, 1), 5, 0, True, 0),       # 0.060 mL each, but 0.040 mL inside their contours
    ((1, 1), 5, 1, True, 0),       # 0.054 mL each
    ((1, 1), 5, 2, False, 0),      # 0.048 mL each
    ((.5, 1), 8, 0, False, 0),     # 0.048 mL each. Half of the larger spacing around the contour gave 0.055 mL.
    ((1, .5), 8, 0, False, 0),
    ((1.001, .5), 9, 0, True, 0),  # 0.054 mL each
    ((1, 1), 4, 0, True, .75)])    # 0.048 mL each between the planes, and 0.051 mL along the shifted origins
def test_the_audit_measures_small_structures_like_the_exporter(synthetic_ct, tmp_path, spacing, width, hole, checked, shift):
    source = tmp_path / "source"
    make_series(synthetic_ct, source, spacing=spacing)
    if shift:
        for path in source.iterdir():
            ds = pydicom.dcmread(path)
            ds.ImagePositionPatient[0] += shift * (int(ds.InstanceNumber) - 1)
            ds.save_as(path)
    mask = np.zeros((48, 32, 6), np.uint8)
    mask[4:4 + width, 8:14, 2], mask[34:34 + width, 8:14, 2] = 1, 2
    mask[5:8, 10:10 + hole, 2] = mask[35:38, 10:10 + hole, 2] = 0
    image, prediction, _ = inputs(source, tmp_path, mask)
    result, output = convert(source, tmp_path, image, prediction, labels={"1": "OAR_Eye_AL", "2": "OAR_Eye_AR"})
    assert ('"exchanged": [["OAR_Eye_AL", "OAR_Eye_AR"]]' in result.stderr) == checked, result.stderr
    ds = pydicom.dcmread(output)
    ds.StructureSetLabel, ds.StructureSetName, ds.SeriesDescription = "total", "RTSEG: total", "RTSEG: total"
    ds.save_as(output)
    audit = subprocess.run([sys.executable, str(ROOT / "audit_rtstruct_orientation.py"), "--task", "total", "--dicom",
                            str(source), "--rtstruct", str(output), "--output", str(tmp_path / "audit.json")],
                           capture_output=True, text=True)
    assert ("left and right are exchanged: OAR_Eye_AL and OAR_Eye_AR" in audit.stderr) == bool(audit.returncode) == checked, audit.stderr
