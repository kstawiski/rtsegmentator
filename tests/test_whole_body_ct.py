"""The newer whole-body CT model total_v3 does what total does, apart from the spine. Synthetic contours only."""
import json
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
import zipfile

from fastapi import HTTPException
import numpy as np
import pydicom
import pytest
from rt_utils import RTStructBuilder

import rtseg_client as cli
from target_engine.inputs import MaskLoader
from target_engine.models import SPINE_DIFFERS, model_for
from test_portal_targets import CASE, DATA, api, job, submit, wait  # noqa: F401 - pytest fixtures
from test_result_manifest import write_rtstruct
from test_target_export import synthetic_run, synthetic_targets

ROOT = Path(__file__).parents[1]
CATALOG = json.loads((ROOT / "catalog/structures.json").read_text())
SENTENCE = "total_v3 drew a sixth lumbar vertebra (L6)"


def protocol_sources():
    for path in sorted((ROOT / "guidelines/protocols").glob("*[0-9].json")):
        protocol = json.loads(path.read_text())
        for entry in (*protocol["anatomy"].values(), *protocol["organs_at_risk"].values()):
            for source in (entry.get("source", {}), *entry.get("alternatives", [])):
                if source.get("task") == "total":
                    yield path.stem, source


def test_the_names_that_differ_between_the_models_are_never_exchanged():
    earlier, newer = (set(CATALOG[task]["names"]) for task in ("total", "total_v3"))
    assert earlier ^ newer == {"vertebrae_S1", "vertebrae_L6"}
    assert SPINE_DIFFERS == (earlier ^ newer) | {"sacrum"}
    for roi in earlier | newer:
        expected = "total" if roi in SPINE_DIFFERS else "total_v3"
        assert model_for(dict(task="total", roi=roi), {"total", "total_v3"}) == expected, roi
        assert model_for(dict(task="total", roi=roi), {"total"}) == "total"
        assert model_for(dict(task="total_v3", roi=roi), {"total"}) == "total_v3"
    assert model_for(dict(task="total_mr", roi="liver"), {"total_v3"}) == "total_mr"


def test_every_indexed_protocol_works_with_the_newer_model():
    sources = list(protocol_sources())
    assert {source["roi"] for _, source in sources} == {
        "colon", "femur_left", "femur_right", "iliac_artery_left", "iliac_artery_right",
        "iliac_vena_left", "iliac_vena_right", "small_bowel", "urinary_bladder"}
    for protocol, source in sources:
        assert model_for(source, {"total_v3"}) == "total_v3", protocol
        assert source["roi"] in CATALOG["total_v3"]["names"], protocol


@pytest.fixture
def models(job):
    """Give the finished job a result of these whole-body models."""
    earlier = job / "output/total_RTSTRUCT.dcm"
    newer = job / "output/total_v3_RTSTRUCT.dcm"

    def choose(*names):
        if "total_v3" in names:
            write_rtstruct(job / "input", newer)
        if "total" not in names:
            earlier.unlink()
    return choose


def seed_task(client, base):
    item = next(p for p in client.get(base + "/protocols").json() if p["id"] == CASE["protocol_id"])
    source, = (s for s in item["model_sources"] if s["input"] == "seed")
    return source["task"], source["status"]


@pytest.mark.parametrize("present,used", [(["total"], "total"), (["total_v3"], "total_v3"),
                                          (["total", "total_v3"], "total_v3")])
def test_targets_name_the_model_they_use(api, job, models, tmp_path, present, used):
    client, base = api
    models(*present)
    assert seed_task(client, base) == (used, "available")
    preview = client.post(base + "/plan", json=CASE).json()
    assert preview["anatomy"]["seed"]["source"]["task"] == used
    path = submit(client, base, dict(CASE, expected_plan_sha256=preview["plan_sha256"]))
    record = wait(client, path)
    root = job / "targets" / record["id"]
    assert record["state"] == "complete", (root / "build.log").read_text()
    assert record["plan"] == preview
    assert json.loads((root / "target_spec.json").read_text())["inputs"]["seed"]["source"]["task"] == used
    assert {s["inputs"]["seed"]["source"]["task"] for s in record["structures"] if "seed" in s["inputs"]} == {used}
    package = tmp_path / "targets.zip"
    package.write_bytes(client.get(path + "/download").content)
    item, = cli.verify_target_zip(package)["model_rtstructs"]
    assert (item["task"], item["path"]) == (used, f"{used}_RTSTRUCT.dcm")
    rois = pydicom.dcmread(root / "targets.rtstruct.dcm").StructureSetROISequence
    assert not any("total" in str(roi.get("ROIDescription", "")) for roi in rois)


def test_a_newer_result_leaves_an_existing_build_and_refuses_the_old_preview(api, job, models):
    client, base = api
    preview = client.post(base + "/plan", json=CASE).json()
    path = submit(client, base)
    before = wait(client, path)
    models("total", "total_v3")
    assert client.get(path).json() == before
    assert before["structures"][0]["inputs"]["seed"]["source"]["task"] == "total"
    stale = client.post(base, json=dict(CASE, expected_plan_sha256=preview["plan_sha256"]))
    assert stale.status_code == 409 and "Preview it again" in stale.json()["detail"]


def test_a_spine_structure_still_needs_the_model_the_protocol_names(api, portal, job, models, tmp_path):
    client, base = api
    portal.targets.data = Path(shutil.copytree(DATA, tmp_path / "registry"))
    path = portal.targets.data / "protocols/synthetic-switch.json"
    protocol = json.loads(path.read_text())
    protocol["anatomy"]["seed"]["source"]["roi"] = "sacrum"
    path.write_text(json.dumps(protocol))
    models("total", "total_v3")
    for task in ("total", "total_v3"):
        write_rtstruct(job / "input", job / f"output/{task}_RTSTRUCT.dcm", names=("liver", "sacrum"))
    assert seed_task(client, base) == ("total", "available")
    assert client.post(base + "/plan", json=CASE).json()["anatomy"]["seed"]["source"]["task"] == "total"
    (job / "output/total_RTSTRUCT.dcm").unlink()
    assert seed_task(client, base) == ("total", "missing")
    assert client.post(base, json=CASE).json()["detail"] == dict(
        kind="model_rtstruct", task="total", reason="missing_file")


@pytest.mark.parametrize("tasks,roi,used", [
    (["total_v3"], "liver", "total_v3"), (["total", "total_v3"], "liver", "total_v3"),
    (["total"], "liver", "total"), (["total", "total_v3"], "sacrum", "total")])
def test_command_line_build_accepts_the_newer_model(synthetic_ct, tmp_path, tasks, roi, used):
    # A plan made without a job names the model of the protocol file.
    file = write_rtstruct(synthetic_ct, tmp_path / "model.dcm", names=("liver", "sacrum"))
    spec = synthetic_targets()
    spec["inputs"]["synthetic_missing"]["source"] = dict(kind="model", task="total", roi=roi)
    _, raw, _ = synthetic_run(synthetic_ct, tmp_path, spec,
                              *(arg for task in tasks for arg in ("--model-rtstruct", f"{task}={file}")))
    record = json.loads(raw)["inputs"]["synthetic_missing"]
    assert (record["source"]["task"], record["status"]) == (used, "segmented")


def test_mapped_masks_are_chosen_structure_by_structure(tmp_path):
    (tmp_path / "mask.nii.gz").touch()
    mapping = {"total": dict(liver="mask.nii.gz", spleen="mask.nii.gz"), "total_v3": dict(liver="mask.nii.gz")}
    loader = MaskLoader(mapping, tmp_path, None, None, None)
    for roi, used in (("liver", "total_v3"), ("spleen", "total")):
        assert loader.current(dict(kind="model", task="total", roi=roi)) == dict(kind="model", task=used, roi=roi)
    # A structure that only the earlier model found comes from there.
    loader.mapping, loader.models = {}, {"total": SimpleNamespace(names={"liver", "spleen"}), "total_v3": SimpleNamespace(names={"liver"})}
    assert [loader.current(dict(kind="model", task="total", roi=roi))["task"] for roi in ("liver", "spleen")] == ["total_v3", "total"]
    supplied = dict(kind="supplied_rtstruct", roi="liver")
    assert loader.current(supplied) == supplied


# Prostate crop --------------------------------------------------------------------------------------

def segmentation(portal, synthetic_ct, models, **data):
    folder = portal.BASE / "whole-body"
    (folder / "output").mkdir(parents=True)
    shutil.copytree(synthetic_ct, folder / "input")
    (folder / "job.json").write_text(json.dumps(dict(
        id=folder.name, status="queued", models=models, created=time.time(),
        input_manifest={"input": portal.directory_manifest(folder / "input")}, **data)))
    return folder


def draw(folder, task, name, planes):
    """Write a structure set with one ROI on these slices."""
    rt = RTStructBuilder.create_new(dicom_series_path=str(folder / "input"))
    mask = np.zeros((32, 32, 12), dtype=bool)
    mask[5:10, 5:10, planes] = True
    rt.add_roi(mask=mask, name=name)
    rt.save(str(folder / f"output/{task}_RTSTRUCT.dcm"))


@pytest.mark.parametrize("models,used", [(["total"], "total"), (["total_v3"], "total_v3"),
                                         (["total", "total_v3"], "total_v3"), (["total_v3", "total"], "total_v3")])
def test_crop_uses_the_newer_model_of_the_job(portal, synthetic_ct, monkeypatch, models, used):
    folder = segmentation(portal, synthetic_ct, models, postprocess=["prostate_sbrt_crop"])
    monkeypatch.setattr(portal, "run_local_task", lambda job, task, *args: draw(job, task, "prostate", slice(4, 7)))
    portal.process(folder)
    assert portal.metadata(folder)["status"] == "complete", portal.metadata(folder)
    crop = folder / "output/prostate_sbrt_crop"
    assert [p.name for p in crop.rglob("*RTSTRUCT*.dcm")] == [f"{used}_RTSTRUCT_cropped.dcm"]
    # Only a new run of the model behind the crop removes it.
    for task in {"total", "total_v3"} - {used}:
        portal.reset_task_output(folder, task)
        assert crop.exists()
    portal.reset_task_output(folder, used)
    assert not crop.exists()


def test_crop_note_names_the_newer_model(portal, synthetic_ct, monkeypatch):
    folder = segmentation(portal, synthetic_ct, ["total_v3"], postprocess=["prostate_sbrt_crop"])

    def empty(*args):
        raise RuntimeError("empty prediction: no RTSTRUCT created")
    monkeypatch.setattr(portal, "run_local_task", empty)
    portal.process(folder)
    assert portal.metadata(folder)["postprocess_notes"] == [
        "Prostate SBRT crop not performed: total_v3 found no structures; no prostate ROI with contours"]


def test_crop_option_needs_a_local_whole_body_ct_model(portal, monkeypatch):
    option = "prostate_sbrt_crop"
    for models in (["total"], ["total_v3"], ["total", "total_v3", "body"]):
        assert portal.validate_postprocess(option, models) == [option]
    with pytest.raises(HTTPException, match="requires the total_v3 or total model"):
        portal.validate_postprocess(option, ["total_mr"])
    monkeypatch.setattr(portal, "REMOTE_GPU_TASKS", {"total_v3"})
    assert portal.validate_postprocess(option, ["total"]) == [option]
    with pytest.raises(HTTPException, match="only with local"):
        portal.validate_postprocess(option, ["total", "total_v3"])


@pytest.mark.parametrize("task", ["total", "total_v3"])
def test_one_job_without_an_assessed_series_takes_ct_or_mr(portal, task):
    catalog = {"tasks": [dict(name=name, enabled=True) for name in ("total", "total_v3", "total_mr")]}
    assert portal.validate_job_selection([task], catalog)
    assert portal.validate_job_selection([task, "total_mr"], catalog, assessed=True, batch=True)
    with pytest.raises(HTTPException) as refused:
        portal.validate_job_selection([task, "total_mr"], catalog)
    assert refused.value.detail == f"Select either {task} (CT) or total_mr (MR), not both"


# Sixth lumbar vertebra ------------------------------------------------------------------------------

@pytest.mark.parametrize("task,name,asked", [("total_v3", "vertebrae_L6", True), ("total_v3", "vertebrae_L5", False),
                                             ("moose_clin_ct_vertebrae", "vertebrae_L6", False)])
def test_a_sixth_lumbar_vertebra_asks_for_a_check(portal, synthetic_ct, task, name, asked):
    folder = segmentation(portal, synthetic_ct, [task], postprocess_notes=["An earlier note"])
    draw(folder, task, name, slice(4, 7))
    for _ in range(2):  # Packaging again does not repeat the sentence.
        portal.finalize_results(folder)
        data = portal.metadata(folder)
        assert data["status"] == "complete" and data["detail"].count(SENTENCE) == asked
        with zipfile.ZipFile(folder / "rtstruct-results.zip") as archive:
            notes = json.loads(archive.read("rtsegmentator_manifest.json"))["notes"]
        assert sum(SENTENCE in note for note in notes) == asked and "An earlier note" in notes
