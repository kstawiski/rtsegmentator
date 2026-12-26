"""A scan with missing slices reached the model as if it were evenly spaced, and only the log said so."""
import json
import math
import time
import zipfile

from fastapi.testclient import TestClient
import pytest

from mri_inputs import spacing_warning
from test_core_review import upload


def stack(distances, tilt=0):
    """image_geometry of parallel images at these distances. With a tilted gantry the table still moves along z."""
    cos, sin = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    return [([0, 0, sum(distances[:i]) / cos], [1, 0, 0, 0, cos, sin], (32, 32), [1, 1], ("frame", "study"), 1)
            for i in range(len(distances) + 1)]


@pytest.mark.parametrize("distances,tilt", [
    ([3] * 20, 0), ([2.97, 3.03, 3.0, 2.96, 3.04] * 4, 0),
    ([1.2, 1.3, 1.2, 1.3] * 5, 0),  # 1.25 mm with positions rounded to 0.1 mm
    ([0.2, 0.25, 0.2, 0.2] * 5, 0), ([3], 0), ([], 0), ([3] * 20, 20)])
def test_even_slices_give_no_warning(distances, tilt):
    assert spacing_warning(stack(distances, tilt)) == ""


@pytest.mark.parametrize("tilt", [0, 20])
def test_one_gap_names_the_images_beside_it(tilt):
    assert spacing_warning(stack([3] * 10 + [6] + [3] * 9, tilt)[::-1]) == (
        "Slices are missing, between images 11 and 12 (6 mm apart, usually 3 mm). The model sees the scan as if all slices "
        "were evenly spaced, so structures near a gap can be wrong. Export the complete series if you can.")


def test_many_gaps_are_counted_and_the_first_are_named():
    distances = [1.2] * 6 + [2.4] * 3 + [1.2] * 9 + [3.6] + [1.2] * 9  # As in a public prostate series with 24 lost images.
    assert spacing_warning(stack(distances)).startswith(
        "Slices are missing in 4 places, between images 7 and 8, 8 and 9, 9 and 10, and 1 more (up to 3.6 mm apart, usually 1.2 mm).")


@pytest.mark.parametrize("distances,said", [
    ([3] * 40 + [5] * 20, "images 41 to 61 are 5 mm apart, usually 3 mm."),
    ([6] * 10 + [3] * 40, "images 1 to 11 are 6 mm apart, usually 3 mm."),
    ([5] * 30 + [2.5] * 20, "images 31 to 51 are 2.5 mm apart, usually 5 mm."),
    ([3] * 10 + [4.5] + [3] * 9, "images 11 and 12 are 4.5 mm apart, usually 3 mm.")])
def test_two_distances_get_their_own_text(distances, said):
    warning = spacing_warning(stack(distances))
    assert warning.startswith("The distance between slices changes: " + said)
    assert "size and shape" in warning and "missing" not in warning


@pytest.mark.parametrize("route", ["batch", "session", "direct"])
def test_the_warning_reaches_the_page_the_job_and_the_result(portal, synthetic_ct, monkeypatch, route):
    monkeypatch.setattr(portal, "enqueue_jobs", lambda *a, **k: None)
    files = {path.name: path.read_bytes() for path in sorted(synthetic_ct.iterdir())}
    del files[sorted(files)[4]]
    client = TestClient(portal.app)
    state = upload(client, files)
    series, = state["result"]["series"]
    warning = series["spacing_warning"]
    assert warning.startswith("Slices are missing, between images 4 and 5 (")
    if route == "batch":
        reply = client.post(f"/api/v1/uploads/{state['result']['upload_id']}/jobs",
                            data={"series_keys": series["key"], "models": "total"})
        jid, = reply.json()["ids"]
    elif route == "session":
        sid = client.post("/api/v1/upload-sessions").json()["session_id"]
        for index, (name, data) in enumerate(files.items()):
            client.put(f"/api/v1/upload-sessions/{sid}/files/{index}", params={"name": name, "offset": 0, "size": len(data)}, content=data)
        jid = client.post(f"/api/v1/upload-sessions/{sid}/jobs", data={"models": "total"}).json()["id"]
        deadline = time.monotonic() + 20
        while portal.metadata(portal.BASE / jid)["status"] != "queued":
            assert time.monotonic() < deadline
            time.sleep(.02)
    else:
        reply = client.post("/api/v1/jobs", data={"models": "total"}, files=[("files", item) for item in files.items()])
        jid = reply.json()["id"]
    job = portal.BASE / jid
    assert portal.metadata(job)["input_notes"] == [warning]

    (job / "output").mkdir(exist_ok=True); (job / "output/total_RTSTRUCT.dcm").write_bytes(b"synthetic result")
    portal.finalize_results(job)
    assert warning.rstrip(".") in portal.metadata(job)["detail"]
    with zipfile.ZipFile(job / "rtstruct-results.zip") as archive:
        assert archive.read("CONVERSION_NOTES.txt").decode() == warning + "\n"
        assert warning in json.loads(archive.read("rtsegmentator_manifest.json"))["notes"]


def test_the_notes_name_the_other_series_of_a_job(portal):
    ct, pet = {"spacing_warning": "Slices are missing."}, {}
    assert portal.input_notes(pet, [("Paired CT", ct), ("adc", {})]) == ["Paired CT: Slices are missing."]
