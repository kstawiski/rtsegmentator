"""A whole-body model drew 0.008 mL of two lung lobes on a pelvic CT, and nothing in the result said so."""
import copy
import json
import shutil
import time
import zipfile

from fastapi.testclient import TestClient
import jsonschema
import numpy as np
import pydicom
import pytest

from test_result_manifest import SCHEMA
from test_rtstruct_geometry import convert, inputs
from test_viewer import make_job, make_mask, make_series


def poll(http, url):
    deadline = time.monotonic() + 10
    while (reply := http.get(url)).status_code == 202 or reply.json().get("contours_ready") is False:
        assert time.monotonic() < deadline
        time.sleep(.02)
    return reply.json()


@pytest.mark.parametrize("independent,at_end", [(False, False), (True, False), (False, True), (True, True)])
def test_a_very_small_structure_stays_and_is_named_everywhere(portal, synthetic_ct, tmp_path, independent, at_end):
    source = tmp_path / "source"
    make_series(synthetic_ct, source)  # Voxels of 1 x 1 x 2 mm.
    mask = make_mask().transpose(1, 0, 2).astype(np.uint8)
    mask[2:5, 2, 5 if at_end else 2] = 2  # Three voxels, 0.006 mL.
    labels = {"1": "colon", "2": "pancreas"}
    image, prediction, _ = inputs(source, tmp_path, np.where(mask == 2, 1, 0) if independent else mask)
    if independent: labels = {"1": "pancreas"}
    result, output = convert(source, tmp_path, image, prediction, independent, labels)
    assert result.returncode == 0, result.stdout + result.stderr
    names = [roi.ROIName for roi in pydicom.dcmread(output).StructureSetROISequence]
    assert names == list(labels.values())

    job = make_job(portal, source)
    shutil.copyfile(output, job / "output/total_RTSTRUCT.dcm")
    (job / "total.log").write_text(result.stderr.replace("model_RTSTRUCT.dcm", "total_RTSTRUCT.dcm"))
    portal.finalize_results(job)
    data = portal.metadata(job)
    small = [{"name": "pancreas", "volume_ml": .006, "at_scan_end": at_end}]
    assert data["small_structures"] == {"total": small}
    assert "total drew 1 very small structure (under 0.05 mL), check on the images: pancreas" in data["detail"]
    line = ("total: very small structures (under 0.05 mL)" + (" on the first or last slice, which can be false or the cut end "
            "of a larger organ" if at_end else ", which can be false or real") + ". Check them on the images: pancreas (0.006 mL).")
    with zipfile.ZipFile(job / "rtstruct-results.zip") as archive:
        assert archive.read("CONVERSION_NOTES.txt").decode() == line + "\n"
        manifest = json.loads(archive.read("rtsegmentator_manifest.json"))
    assert line in manifest["notes"] and manifest["models"][0]["small_structures"] == small
    assert manifest["models"][0]["rtstruct"]["roi_names"] == names
    published = copy.deepcopy(SCHEMA)  # A reader with the schema of an earlier version accepts the package.
    del published["properties"]["models"]["items"]["properties"]["small_structures"]
    for schema in (SCHEMA, published): jsonschema.validate(manifest, schema)

    http = TestClient(portal.app)
    rois = poll(http, f"/api/v1/jobs/{job.name}/viewer")["structure_sets"][0]["rois"]
    assert {roi["name"]: roi.get("small") for roi in rois} == {
        **dict.fromkeys(names), "pancreas": {"volume_ml": .006, "at_scan_end": at_end}}
    volumes = poll(http, f"/api/v1/jobs/{job.name}/volumes")["structures"]
    assert {s["name"]: s.get("small") for s in volumes} == {**dict.fromkeys(names), "pancreas": True}


def test_many_small_structures_keep_the_status_line_short(portal, synthetic_ct):
    job = make_job(portal, synthetic_ct)
    (job / "output/total_RTSTRUCT.dcm").write_bytes(b"synthetic result")
    line = lambda names: "RTSTRUCT_SMALL_STRUCTURES " + json.dumps({"output": "total_RTSTRUCT.dcm", "structures": [
        {"name": name, "volume_ml": .0004, "at_scan_end": False} for name in names]}) + "\n"
    (job / "total.log").write_text(line(["spleen"]) + "Automatic stall retry 1 for total\n" + line([f"rib_{i}" for i in range(7)]))
    portal.finalize_results(job)
    data = portal.metadata(job)
    assert data["detail"].endswith("total drew 7 very small structures (under 0.05 mL), check on the images: "
                                   "rib_0, rib_1, rib_2, rib_3, rib_4 and 2 more")
    note = zipfile.ZipFile(job / "rtstruct-results.zip").read("CONVERSION_NOTES.txt").decode()
    assert "rib_6 (less than 0.001 mL)" in note and "spleen" not in note
    # The model ran again and found nothing: its earlier structures are gone.
    (job / "output/total_RTSTRUCT.dcm").unlink()
    portal.finalize_results(job, empty=["total"])
    assert portal.metadata(job)["small_structures"] == {}
