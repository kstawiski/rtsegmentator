"""Report drafts from entered findings, and the structure volumes offered as measurements."""
import json
import os
from pathlib import Path
import re

import cv2
from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pytest
from rt_utils import RTStructBuilder

from clinical_llm import Client, draft, writing
import portal_llm
import portal_report
from rtstruct_geometry import _simple_pieces, add_roi, dicom_grid
from target_engine.contours import rasterize
from target_engine.geometry import Grid
from target_engine.inputs import SuppliedContours
from test_portal_llm import KEY, environment  # noqa: F401
from test_target_contours import synthetic_box, synthetic_polygons
from test_viewer import GEOMETRIES, make_job, make_mask, make_series, ready
from viewer import Series, Slice

ROUTE = "/api/v1/llm/draft-report"
FINDINGS = dict(
    schema="rtsegmentator.report-findings", schema_version="1.0", clinical_question="Is there a focus?",
    examination=dict(modality="CT", body_region="pelvis", technique="Axial CT"),
    findings=[dict(id="F1", text="Focus in the left kidney.", measurements=[
                  dict(name="volume", value=152.3, unit="mL", structure="kidney left")]),
              dict(id="F2", text="Right *focus* measures 2 cm."), dict(id="F3", text="No effusion.")])


def sentence(text, *ids):
    return dict(text=text, ids=list(ids))


ANSWER = dict(technique=[sentence("Axial CT.", "examination")],
              findings=[sentence("The left  kidney volume is 152.3 mL.", "F1"), sentence("Right focus measures 3 cm.", "F2"),
                        sentence("Effusion.", "F9")],
              impression=[sentence("Left & right focus.", "F1", "F2"), sentence("Left focus.", "F2")])
MARKDOWN = f"""# Report draft

A language model wrote this draft from supplied findings, not images.
It requires the radiologist’s review and signature.
{writing.LIMITS}
Model scripted · Template report-2.0

{writing.LIMITS}

## Technique

- Axial CT. [examination]

## Findings

- The left kidney volume is 152.3 mL. [F1]

## Impression

- Left &amp; right focus. [F1, F2]

## Findings not used in the draft

- F3 — text = No effusion.

## Rejected sentences

- findings (unsupported measurement) Right focus measures 3 cm.
- findings (missing or unknown citation) Effusion.
- impression (unsupported laterality) Left focus.
"""


def reply(content, **choice):
    return 200, json.dumps(dict(model="scripted", choices=[dict(message=dict(content=content), **choice)])).encode()


class Fake:
    def __init__(self):
        self.requests, self.reply = [], reply(json.dumps(ANSWER))

    def __call__(self, url, headers, body, timeout):
        self.requests.append((headers, json.loads(body)))
        return self.reply


@pytest.fixture
def service(tmp_path):
    fake = Fake()
    llm = portal_llm.LLMService(tmp_path, fake)
    app = FastAPI()
    app.include_router(portal_report.report_router(None, llm))
    llm.fake, llm.http = fake, TestClient(app)
    return llm


def configure(service, **change):
    portal_llm.write_private(service.settings_path, {**dict(
        base_url="https://api.example.test/v1", model="example-model", api_key=KEY), **change})


def test_command_line_markdown_is_unchanged():
    client = Client("https://api.example.test", "m", "", 5, 20000, Fake(), True)
    assert draft(client, FINDINGS) == MARKDOWN


def test_draft_returns_checked_sentences_and_keeps_nothing(service, tmp_path, caplog):
    configure(service)
    caplog.set_level("DEBUG")
    response = service.http.post(ROUTE + "?synthetic=true", json=FINDINGS)
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "private, no-store"
    result = response.json()
    assert result == dict(
        model="scripted", template_version="report-2.0", limits=writing.LIMITS,
        sections=dict(technique=[sentence("Axial CT.", "examination")],
                      findings=[sentence("The left kidney volume is 152.3 mL.", "F1")],
                      impression=[sentence("Left & right focus.", "F1", "F2")]),
        rejected=[dict(section="findings", text="Right focus measures 3 cm.", reason="unsupported measurement"),
                  dict(section="findings", text="Effusion.", reason="missing or unknown citation"),
                  dict(section="impression", text="Left focus.", reason="unsupported laterality")],
        unused=["F3"])
    # The model gets exactly the submitted items.
    headers, payload = service.fake.requests[0]
    assert headers["Authorization"] == "Bearer " + KEY and payload["model"] == "example-model"
    assert json.loads(payload["messages"][1]["content"]) == FINDINGS
    kept = "".join(p.read_text(errors="ignore") for p in tmp_path.rglob("*") if p.is_file()) + caplog.text
    assert "kidney" not in kept and "effusion" not in kept.lower()


def test_draft_needs_a_model_and_approval_for_real_findings(service, monkeypatch):
    refused = service.http.post(ROUTE + "?synthetic=true", json=FINDINGS)
    assert refused.status_code == 409 and "No language model is configured" in refused.json()["detail"]
    configure(service)
    monkeypatch.setenv("RTSEG_LLM_PATIENT_DATA_APPROVED", "1")  # The administrator's setting decides.
    refused = service.http.post(ROUTE, json=FINDINGS)
    assert refused.status_code == 403 and "invented" in refused.json()["detail"]
    assert not service.fake.requests
    configure(service, patient_data_approved=True)
    assert service.http.post(ROUTE, json=FINDINGS).status_code == 200


@pytest.mark.parametrize("change", [
    dict(findings=[]), dict(findings=[dict(id="F1", text=" ")]), dict(findings=[dict(id="F1", text="a")] * 2),
    dict(findings=[dict(id="examination", text="a")]), dict(patient_name="x"), dict(examination=dict(modality="CT")),
    dict(findings=[dict(id="F1", text="a", measurements=[dict(name="volume", value="1", unit="mL")])])])
def test_invalid_findings(service, change):
    configure(service)
    response = service.http.post(ROUTE + "?synthetic=true", json={**FINDINGS, **change})
    assert response.status_code == 400 and response.json()["detail"].startswith("Invalid findings: ")
    assert not service.fake.requests


def test_request_limits(service, monkeypatch):
    configure(service)
    send = lambda content, kind="application/json": service.http.post(  # noqa: E731
        ROUTE + "?synthetic=true", content=content, headers={"Content-Type": kind})
    assert send(json.dumps(FINDINGS), "text/plain").status_code == 415
    assert send('{"schema": NaN}').status_code == send("[" * 100000).status_code == send("\xff").status_code == 400
    large = {**FINDINGS, "clinical_question": "x" * portal_report.MAX_BYTES}
    assert send(json.dumps(large)).status_code == 413
    configure(service, max_input_chars=100)
    over = send(json.dumps(FINDINGS))
    assert over.status_code == 502 and "limit is 100" in over.json()["detail"]
    assert not service.fake.requests


@pytest.mark.parametrize("answer,detail", [
    (reply("{", finish_reason="length"), "cut off"), (reply("no JSON"), "malformed JSON"),
    (reply(json.dumps({**ANSWER, "impression": "x"})), "invalid fields in impression"),
    (reply(json.dumps(dict(technique=[], findings=[], impression=[]))), "empty report"),
    (reply(json.dumps({**ANSWER, "note": KEY})), "missing or invalid fields"),
    ((401, KEY.encode()), "HTTP 401")])
def test_bad_answers(service, answer, detail):
    configure(service)
    service.fake.reply = answer
    response = service.http.post(ROUTE + "?synthetic=true", json=FINDINGS)
    assert response.status_code == 502 and detail in response.json()["detail"]
    assert KEY not in response.text


def test_page_explains_every_rejection():
    source = Path(writing.__file__).read_text(encoding="utf-8")
    assert writing.LIMITS in Path(portal_report.__file__).with_name("docs").joinpath(
        "language-model-layer.md").read_text(encoding="utf-8")
    checks = source[source.index("def reason("):source.index("def sentences(")]
    codes = {*re.findall(r'return "([^"]+)"', checks), *re.findall(r'else "([^"]+)"', checks), *writing.STEMS}
    assert len(codes) == 16
    text = Path(portal_report.__file__).with_name("static").joinpath("report-draft.js").read_text(encoding="utf-8")
    assert not [code for code in codes if f"'{code}':" not in text]


def write_rtstruct(source, path, masks):
    slices = dicom_grid(source, None)[2]
    rt = RTStructBuilder.create_new(dicom_series_path=str(source))
    rt.series_data = slices
    for name, mask in masks.items():
        assert add_roi(rt, mask, name, [10, 20, 30], simple_contours=True)
    rt.save(str(path))
    return Grid(slices)


def test_written_contours_rasterize_to_their_mask():
    # Random masks contain holes, islands in holes, single pixels, lines and pinches.
    rng = np.random.default_rng(3)
    for density in (.03, .2, .5, .8, .97):
        for _ in range(40):
            mask = (rng.random((17, 23)) < density).astype(np.uint8)
            contours = _simple_pieces(mask, cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[0])
            plane = np.zeros(mask.shape[::-1], bool)
            rasterize(plane, [c[:, 0, :].astype(float) for c in contours], False, (1, 1))
            np.testing.assert_array_equal(plane.T, mask)


@pytest.mark.parametrize("iop,spacing,reverse,gaps,orientation", GEOMETRIES)
def test_volumes_match_the_target_engine(portal, synthetic_ct, tmp_path, iop, spacing, reverse, gaps, orientation):
    source = tmp_path / "source"
    make_series(synthetic_ct, source, iop, spacing, reverse, gaps)
    job = make_job(portal, source)
    organ, lesion = make_mask().transpose(1, 0, 2), np.zeros((48, 32, 6), dtype=bool)
    lesion[5, 6, 2:4] = True
    grid = write_rtstruct(source, job / "output/total_RTSTRUCT.dcm", dict(kidney_left=organ, lesion=lesion))
    http = TestClient(portal.app)
    url = f"/api/v1/jobs/{job.name}/volumes"
    response = ready(http, url)
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "private, no-store"
    found = {s["name"]: s["volume_ml"] for s in response.json()["structures"]}
    assert found == {name: round(v, 1 if v >= 1 else 3) for name, v in
                     dict(kidney_left=grid.volume_cm3(organ), lesion=grid.volume_cm3(lesion)).items()}
    assert {s["model"] for s in response.json()["structures"]} == {"total"}


def test_volumes_of_any_valid_outline_match_the_target_engine(portal, synthetic_ct, tmp_path):
    source = tmp_path / "source"
    # Slightly long direction cosines move the far columns by several hundredths of a pixel.
    make_series(synthetic_ct, source, (1.00008, 0, 0, 0, 1, 0), (1, 1), False, True, shape=(64, 320))
    job = make_job(portal, source)
    _, affine, slices = dicom_grid(source, None)
    grid = Grid(slices)
    rt = RTStructBuilder.create_new(dicom_series_path=str(source))
    rt.series_data = slices
    outer = synthetic_box(0, 10)
    outlines = dict(far=[synthetic_box(300, 301, 5, 24)], touching=[outer, synthetic_box(0, 6, 2, 8)],
                    overlapping=[outer, synthetic_box(5, 15)], hole=[outer, synthetic_box(3, 6)])
    for name, polygons in outlines.items():
        synthetic_polygons(rt, grid, name, polygons)
    synthetic_polygons(rt, grid, "switched", outlines["overlapping"], xor=True)
    synthetic_polygons(rt, grid, "crossed", [[(0, 0), (9, 9), (9, 0), (0, 9)]])
    path = job / "output/total_RTSTRUCT.dcm"
    rt.save(str(path))
    engine = SuppliedContours(path, grid, affine)
    expected = {name: round(grid.volume_cm3(engine.load(name)), 3) for name in [*outlines, "switched"]}
    assert expected["far"] == .16 and expected["touching"] == .484
    structures = ready(TestClient(portal.app), f"/api/v1/jobs/{job.name}/volumes").json()["structures"]
    assert {s["name"]: s["volume_ml"] for s in structures} == expected


def test_volumes_are_measured_once_and_only_for_finished_jobs(portal, synthetic_ct, tmp_path, monkeypatch):
    source = tmp_path / "source"
    make_series(synthetic_ct, source)
    job = make_job(portal, source)
    write_rtstruct(source, job / "output/total_RTSTRUCT.dcm", dict(liver=make_mask().transpose(1, 0, 2)))
    http = TestClient(portal.app)
    url = f"/api/v1/jobs/{job.name}/volumes"
    meta = json.loads((job / "job.json").read_text())
    for change in (dict(status="processing"), dict(tool="prostate_sbrt_crop")):
        (job / "job.json").write_text(json.dumps({**meta, **change}))
        assert http.get(url).status_code == 409
    # A job without a creation time expires by its folder, which measuring must not renew.
    del meta["created"]
    (job / "job.json").write_text(json.dumps(meta))
    stored = job / "volumes.json"
    stored.write_text('{"structures": []}')  # An earlier version measured differently.
    os.utime(job, (job.stat().st_atime, job.stat().st_mtime - 3600))
    before = job.stat().st_mtime_ns
    first = ready(http, url).json()
    assert os.name == "nt" or stored.stat().st_mode & 0o777 == 0o600  # Windows has no file modes.
    assert [s["name"] for s in first["structures"]] == ["liver"] and job.stat().st_mtime_ns == before
    monkeypatch.setattr(portal_report, "measure", None)
    assert http.get(url).json() == first
    assert http.get("/api/v1/jobs/none/volumes").status_code == 404


def test_volumes_leave_out_guideline_targets():
    slices = [Slice(Path(), "", np.zeros(3), np.array([1., 0, 0]), np.array([0, 1., 0]), np.array([1., 2.]), z)
              for z in (0, 5)]
    series = Series(slices, np.array([0, 0, 1.]), dict(columns=16, rows=16), 1, "")
    square = [[0, 0], [9, 0], [9, 9], [0, 9]]
    sets = [dict(model="total", rois=[dict(key="a", name="liver"), dict(key="b", name="not contoured")]),
            dict(model="build", build_id="build", rois=[dict(key="c", name="CTV")])]
    contours = {0: [dict(key="a", paths=[square]), dict(key="c", paths=[square])]}
    assert portal_report.measure(series, (sets, contours)) == [dict(model="total", name="liver", volume_ml=1.0)]
    del slices[1]
    assert portal_report.measure(series, (sets, contours)) == []
