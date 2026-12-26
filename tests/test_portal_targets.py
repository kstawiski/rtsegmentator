"""Synthetic portal, CLI and process-lifecycle checks."""
import ast
import hashlib
import io
import json
from pathlib import Path
import shutil
import time
import zipfile

from fastapi.testclient import TestClient
import jsonschema
import pydicom
import pytest

import portal_targets
import rtseg_client as cli
from test_result_manifest import finished_job, live_portal, tampered, write_rtstruct
from test_viewer import ready

DATA = Path(__file__).parent / "fixtures/guideline_protocols"
CASE = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0", protocol_id="synthetic-switch",
            facts={"enabled": True}, basis={"enabled": "flag-42"}, parameter_selections={"size": 1})
EMPTY = dict(schema=CASE["schema"], schema_version="1.0", protocol_id="synthetic-pattern", facts={})


@pytest.fixture
def job(portal, synthetic_ct):
    portal.targets.data = DATA
    job, _ = finished_job(portal, synthetic_ct)
    shutil.copytree(synthetic_ct, job / "input", dirs_exist_ok=True)
    portal.save_metadata(job, created=time.time())
    return job


@pytest.fixture
def api(portal, job):
    return TestClient(portal.app), f"/api/v1/jobs/{job.name}/targets"


def wait(client, path, wanted=("complete", "failed")):
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        r = client.get(path)
        assert r.status_code == 200, r.text
        if r.json()["state"] in wanted:
            return r.json()
        time.sleep(.05)
    pytest.fail("Target wait expired")


def submit(client, base, case=CASE):
    response = client.post(base, json=case)
    assert response.status_code == 202, response.text
    return base + "/" + response.json()["id"]


def snapshot(job):
    return {p: p.read_bytes() for p in job.rglob("*") if p.is_file() and job / "targets" not in p.parents}


def test_target_path(api, portal, job, tmp_path):
    client, base = api
    parent = base.removesuffix("/targets")
    before = snapshot(job)
    original = cli.verify_result_zip(job / "rtstruct-results.zip")
    model = ready(client, parent + "/viewer").json()["structure_sets"]
    catalog = client.get("/api/v1/guidelines/protocols").json()
    assert len(catalog) == 3
    assert [f["key"] for f in catalog[0]["facts"]] == ["colour", "shapes"]
    assert catalog[1]["currency"]["newer_current_sources"][0]["id"] == "synthetic-new"
    assert catalog[1]["source"]["superseded_by"] == ["synthetic-new"]
    assert catalog[1]["replacements"]["synthetic-new"] == catalog[0]["source"]["title"]
    assert catalog[1]["facts"][0]["kind"] == "clinical"
    assert catalog[0]["parameters"][-1]["range"] == {"min": 2, "max": 4}
    assert client.get("/api/v1/guidelines/status").json()[0]["stale"]
    assert client.get(base + "/protocols").json()[1]["model_sources"][0]["status"] == "available"
    plan = client.post(base + "/plan", json=CASE).json()
    assert plan["spec_sha256"] and not (job / "targets").exists()
    path = submit(client, base)
    record = wait(client, path)
    root = job / "targets" / record["id"]
    assert record["state"] == "complete", (root / "build.log").read_text()
    assert record["plan"] == plan and record["facts"] == CASE
    assert record["counts"] == dict(complete=2, partial=1, not_constructed=0, manual_only=1)
    assert record["counts"]["complete"] + record["counts"]["partial"] == 3
    assert record["structures"][0]["inputs"]["seed"]["source_kind"] == "model_rtstruct"
    assert record["structures"][0]["volume_cm3"] > 0
    assert client.get(parent).json()["target_builds"] == 1
    assert client.get(base).json()[0]["id"] == record["id"]
    overlays = ready(client, parent + "/viewer").json()["structure_sets"]
    assert overlays[:-1] == model
    overlay = overlays[-1]
    assert overlay["kind"] == "guideline_targets" and overlay["build_id"] == record["id"]
    assert overlay["label"].startswith("Synthetic shapes ")
    assert "Protocol not verified (absent) · Source superseded" in overlay["label"]
    listing = client.get(base).json()[0]
    assert listing["verification_status"] == "absent" and listing["superseded"]
    assert {r["name"]: (r["dicom_type"], r["partial"]) for r in overlay["rois"]} == {
        "Shape": ("CTV", False), "Trimmed": ("CTV", True), "Sample": ("ORGAN", False)}
    target = tmp_path / "targets.zip"
    target.write_bytes(client.get(path + "/download").content)
    manifest = cli.verify_target_zip(target)
    schema = Path(__file__).parents[1] / "schemas/target-manifest-1.0.schema.json"
    jsonschema.validate(manifest, json.loads(schema.read_text()))
    assert manifest["source_series"] == original["source_series"]
    assert manifest["spec_sha256"] == plan["spec_sha256"]
    assert manifest["model_rtstructs"][0]["sha256"] == hashlib.sha256(
        (job / "output/total_RTSTRUCT.dcm").read_bytes()).hexdigest()
    assert not any(f["path"].endswith(".gz") for f in manifest["files"])
    with pytest.raises(cli.ManifestError):
        cli.verify_target_zip(tampered(target, tmp_path / "bad.zip", replace="target_result.json"))
    wait(client, submit(client, base, EMPTY))
    assert snapshot(job) == before
    assert cli.verify_result_zip(job / "rtstruct-results.zip") == original
    assert client.delete(path).status_code == 200
    assert client.get(path).status_code == 404
    assert ready(client, parent + "/viewer").json()["structure_sets"] == model


def test_client_transcript(live_portal, job, tmp_path, capsys):
    facts = tmp_path / "facts.json"
    facts.write_text(json.dumps(CASE))
    target = tmp_path / "targets.zip"

    def command(*args):
        capsys.readouterr()
        assert cli.main(["--url", live_portal, *args]) == 0
        result = json.loads(capsys.readouterr().out)
        return result

    assert command("protocols")[1]["id"] == CASE["protocol_id"]
    assert command("target-sources", job.name)[0]["model_sources"][0]["status"] == "available"
    plan = command("target-plan", job.name, str(facts))
    build = command("target-build", job.name, str(facts), "--poll", "0.1")
    assert build["state"] == "complete"
    download = command("target-download", job.name, build["id"], "--out", str(target))
    assert download["verified"] and download == command("target-verify", str(target))
    with capsys.disabled():
        print("CLI", job.name, plan["protocol_id"], plan["spec_sha256"], build, download)


def test_empty_and_limit(api, portal):
    client, base = api
    portal.targets.limit = 2
    preview = client.post(base + "/plan", json=dict(EMPTY, facts={"colour": "unknown"})).json()
    assert "colour" in preview["unknown_facts"] and preview["spec_sha256"] is None
    paths = [submit(client, base, EMPTY) for _ in range(3)]
    assert client.get(paths[0]).status_code == 404
    assert [x["id"] for x in client.get(base).json()] == [p.split("/")[-1] for p in paths[:0:-1]]
    assert wait(client, paths[-1])["structures"] == []
    with zipfile.ZipFile(io.BytesIO(client.get(paths[-1] + "/download").content)) as z:
        assert "targets.rtstruct.dcm" not in z.namelist() and "target_plan.json" in z.namelist()


def test_invalid_facts(api):
    client, base = api
    for changes in (dict(facts={"other": True}), dict(facts={"enabled": 1}), dict(note="text"),
                    dict(facts={"enabled": "some prose"}), dict(protocol_id="missing"),
                    dict(basis={"enabled": "free text"}), dict(parameter_selections={"size": 3}),
                    dict(EMPTY, facts={"colour": "orange"}), dict(EMPTY, facts={"shapes": ["dot"]}),
                    dict(declarations={"seed": dict(status="failed", basis="free text")})):
        for url in (base, base + "/plan"):
            body = changes if "schema" in changes else {**CASE, **changes}
            assert client.post(url, json=body).status_code == 400
    topic = dict(EMPTY, topic="synthetic-topic")
    del topic["protocol_id"]
    assert client.post(base, json=topic).status_code == 400
    def send(url, kind, content=json.dumps(CASE)):
        return client.post(url, content=content, headers={"Content-Type": kind}).status_code
    assert send(base, "application/json", '{"facts":{},"facts":{}}') == 400
    assert send(base + "/plan", "application/json; charset=utf-8") == 200
    for url in (base, base + "/plan"):
        assert send(url, "text/plain") == send(url, "application/x-www-form-urlencoded") == 415
        assert client.post(url, content=json.dumps(CASE)).status_code == 415
    assert client.get(base).json() == []


def test_eligibility(api, portal, job):
    client, base = api
    path = job / "output/total_RTSTRUCT.dcm"
    ds = pydicom.dcmread(path)
    ds.StructureSetROISequence[0].ROIName = "other"
    ds.save_as(path)
    def source():
        return client.get(base + "/protocols").json()[0]["model_sources"][0]
    assert source()["reason"] == "missing_roi"
    frame = ds.ReferencedFrameOfReferenceSequence[0]
    frame.RTReferencedStudySequence[0].RTReferencedSeriesSequence[0].SeriesInstanceUID = "2.25.9"
    ds.save_as(path)
    assert source()["status"] == "not_eligible" and source()["reason"] == "series_mismatch"
    response = client.post(base, json=CASE)
    assert response.status_code == 409 and response.json()["detail"]["reason"] == "series_mismatch"
    assert not (job / "targets").exists()
    path.unlink()
    # Without either whole-body CT model the newer one is the model to run.
    assert source()["status"] == "missing" and source()["task"] == "total_v3"
    response = client.post(base, json=CASE)
    assert response.status_code == 409 and response.json()["detail"]["reason"] == "missing_file"
    assert not (job / "targets").exists()
    for update, status in [(dict(status="processing"), 409), (dict(status="complete", tool="crop"), 409),
                           (dict(created=1, tool=None), 404)]:
        portal.save_metadata(job, **update)
        assert client.post(base, json=CASE).status_code == status
        assert client.get(base + "/protocols").status_code == status


def test_privacy_and_quotes(api, portal, job, caplog):
    client, base = api
    other = job.with_name("other")
    shutil.copytree(job, other)
    portal.save_metadata(other, id=other.name)
    case = dict(EMPTY, facts={"colour": "blue", "shapes": ["circle"]}, basis={"colour": "marker-6237"},
                parameter_selections={"amount": 3, "size": 1, "depth": 1})
    preview = client.post(base + "/plan", json=case)
    path = submit(client, base, case)
    record = wait(client, path)
    root = job / "targets" / record["id"]
    assert record["state"] == "complete" and record["facts"] == case
    assert record["structures"] and any(s["volume_cm3"] > 0 for s in record["structures"])
    for mark in (b'"blue"', b'"circle"', b"marker-6237"):
        for p in job.rglob("*"):
            if p.is_file() and (root not in p.parents or p.name == "build.log"):
                assert mark not in p.read_bytes()
        assert mark not in caplog.text.encode()
        for suffix in ("", "/targets", "/targets/" + root.name, "/manifest"):
            assert mark not in client.get("/api/v1/jobs/other" + suffix).content
    quotes = set()
    def visit(obj):
        if isinstance(obj, dict):
            if "quote" in obj:
                quotes.add(obj["quote"].encode())
            for v in obj.values():
                visit(v)
        if isinstance(obj, list):
            for v in obj:
                visit(v)
    visit(json.loads((DATA / "protocols/synthetic-pattern.json").read_text()))
    assert quotes and any(q in (root / "target_plan.json").read_bytes() for q in quotes)
    for show in (False, True, False):
        portal.targets.show_quotes = show
        responses = [client.post(base + "/plan", json=case).content, client.get(path).content,
                     client.get(base + "/protocols").content, client.get("/api/v1/guidelines/protocols").content]
        with zipfile.ZipFile(io.BytesIO(client.get(path + "/download").content)) as z:
            responses.append(z.read("target_plan.json"))
            if not show:
                responses.extend([preview.content, client.get(base).content, *(z.read(n) for n in z.namelist())])
        for body in responses:
            assert any(q in body for q in quotes) == show
    ref = record["plan"]["anatomy"]["seed"]["rule_refs"][0]
    assert set(ref) == {"source_id", "rule_id", "locator", "place"}


# A builder that starts another process, which keeps the log open.
CHILD = ("import subprocess, sys\nchild = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
         "print(child.pid, flush=True)\n")


@pytest.fixture
def slow(portal, tmp_path, monkeypatch):
    monkeypatch.setattr(portal_targets, "BUILDER", tmp_path / "builder.py")
    portal_targets.BUILDER.write_text(CHILD + "child.wait()\n")
    return portal.targets


def test_fifo_timeout(api, slow):
    client, base = api
    slow.timeout = 5  # The first job must still run when the others are checked.
    slow.limit = 3
    first = submit(client, base)
    wait(client, first, ("running",))
    second, third = submit(client, base), submit(client, base)
    assert [client.get(p).json()["queue_position"] for p in (second, third)] == [1, 2]
    assert client.delete(first).status_code == client.delete(second).status_code == 409
    assert client.get(first + "/download").status_code == 409
    assert client.post(base, json=CASE).status_code == 409
    slow.timeout = 2
    assert wait(client, first)["reason"] == "timeout"
    assert wait(client, second, ("running",))["queue_position"] is None
    assert client.get(third).json()["queue_position"] == 1
    assert wait(client, third)["reason"] == "timeout"
    assert wait(client, second)["reason"] == "timeout"


def test_builder_does_not_get_the_language_model_key(api, monkeypatch):
    client, base = api
    monkeypatch.setenv("RTSEG_LLM_API_KEY", "synthetic-key")
    seen, start = [], portal_targets.subprocess.Popen
    monkeypatch.setattr(portal_targets.subprocess, "Popen", lambda *args, **kw: seen.append(kw["env"]) or start(*args, **kw))
    assert wait(client, submit(client, base))["state"] == "complete"
    assert len(seen) == 1 and seen[0]["PATH"] and "RTSEG_LLM_API_KEY" not in seen[0]


@pytest.mark.parametrize("expire", [False, True])
def test_parent_removal(api, job, portal, slow, expire):
    client, base = api
    first = submit(client, base)
    wait(client, first, ("running",))
    submit(client, base)
    log = job / "targets" / first.split("/")[-1] / ".work/build.log"
    deadline = time.monotonic() + 45
    while not log.exists() or not log.read_text().strip():
        assert time.monotonic() < deadline
        time.sleep(.01)
    process = next(iter(slow.running.values()))
    child = int(log.read_text())
    if expire:
        portal.save_metadata(job, created=1)
        portal.cleanup_once()
    else:
        assert client.delete(base.removesuffix("/targets")).status_code == 200
    slow.executor.shutdown()
    assert not job.exists() and process.poll() is not None
    assert not slow.pending and not slow.running
    while (stat := portal.proc_stat(child)) and stat[0] != "Z":
        assert time.monotonic() < deadline
        time.sleep(.01)


def test_startup_recovery(api, portal, slow):
    client, base = api
    first = submit(client, base)
    wait(client, first, ("running",))
    paths = [first, submit(client, base)]
    assert client.get(paths[1]).json()["state"] == "queued"
    slow.shutdown()
    slow.executor.shutdown()
    portal.targets.recover(portal.BASE)
    for path in paths:
        result = client.get(path).json()
        assert result["state"] == "failed" and result["reason"] == "interrupted"


def test_portal_imports_python310():
    root = DATA.parents[2]
    for package in ("guideline_registry", "target_engine"):
        for path in (root / package).rglob("*.py"):
            tree = ast.parse(path.read_text(), feature_version=(3, 10))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    assert node.attr != "UTC"
                if isinstance(node, ast.ImportFrom):
                    forbidden = {"datetime": {"UTC"}, "enum": {"StrEnum"}, "typing": {"Self", "Never", "LiteralString"}}
                    assert not forbidden.get(node.module, set()).intersection(n.name for n in node.names)
                    assert node.module != "tomllib"
                if isinstance(node, ast.Import):
                    assert all(alias.name != "tomllib" for alias in node.names)


def supplied(job, change=None):
    ds = pydicom.dcmread(job / "output/total_RTSTRUCT.dcm")
    ds.PatientName = "PrivateMarker"
    ds.StructureSetROISequence[0].ROIName = "sample"
    if change:
        change(ds)
    stream = io.BytesIO()
    ds.save_as(stream)
    return stream.getvalue()


def upload(client, base, data, case=CASE):
    return client.post(base, data={"facts": json.dumps(case)}, files={"rtstruct": ("PrivateName", data)})


def test_supplied_catalog_and_steps(api):
    client, base = api
    for path in (base + "/protocols", "/api/v1/guidelines/protocols"):
        entry = client.get(path).json()[1]
        assert dict(input="seed", roi="sample", required=True, alternative=True,
                    definition_note="Same test shape.") in entry["supplied_sources"]
        newer = entry["currency"]["newer_current_sources"][0]
        source = client.get(path).json()[0]["source"]
        assert all(newer[k] == source[k] for k in ("id", "title", "issuing_body", "document_type"))
    response = client.post(base + "/plan?steps=true", json=CASE).json()
    assert response["plan"] == client.post(base + "/plan", json=CASE).json()
    step = response["steps"]["Shape"][0]
    assert step["margin_mm"] == 1 and any(r["rule_id"] == "grow" for r in step["rule_refs"])
    assert "quote" not in step["rule_refs"][0]


@pytest.mark.parametrize("delete_job", [False, True])
def test_supplied_lifecycle(api, job, caplog, delete_job):
    client, base = api
    data = supplied(job)
    (job / "output/total_RTSTRUCT.dcm").unlink()
    before = snapshot(job)
    response = upload(client, base, data)
    assert response.status_code == 202, response.text
    path = base + "/" + response.json()["id"]
    record = wait(client, path)
    root = job / "targets" / record["id"]
    assert record["state"] == "complete"
    assert (root / "supplied.dcm").read_bytes() == data
    assert snapshot(job) == before
    info = record["supplied_rtstruct"]
    assert info["sha256"] == hashlib.sha256(data).hexdigest()
    assert {s["input"]: s["found"] for s in info["sources"]} == {"seed": True, "sample": True}
    used = record["structures"][0]["inputs"]["seed"]
    assert used["source_kind"] == "supplied_rtstruct" and used["sha256"] == info["sha256"]
    sets = ready(client, base.removesuffix("targets") + "viewer").json()["structure_sets"]
    assert [s["build_id"] for s in sets] == [record["id"]]
    with zipfile.ZipFile(io.BytesIO(client.get(path + "/download").content)) as archive:
        assert "supplied.dcm" not in archive.namelist()
        manifest = json.loads(archive.read("rtsegmentator_manifest.json"))
        assert manifest["supplied_rtstruct"] == info
        schema = Path(__file__).parents[1] / "schemas/target-manifest-1.0.schema.json"
        jsonschema.validate(manifest, json.loads(schema.read_text()))
        for name in archive.namelist():
            assert b"PrivateMarker" not in archive.read(name)
    for marker in ("PrivateName", "PrivateMarker"):
        assert marker not in caplog.text and marker not in (root / "build.log").read_text()
    assert client.delete(base.removesuffix("/targets") if delete_job else path).status_code == 200
    assert not root.exists() and job.exists() != delete_job


@pytest.mark.parametrize("reason", ["invalid_rtstruct", "frame_mismatch", "series_mismatch",
                                    "image_mismatch", "invalid_roi", "no_retained_series"])
def test_supplied_refusal(api, job, reason):
    def alter(ds):
        frame = ds.ReferencedFrameOfReferenceSequence[0]
        series = frame.RTReferencedStudySequence[0].RTReferencedSeriesSequence[0]
        if reason == "frame_mismatch":
            frame.FrameOfReferenceUID = "2.25.1"
        elif reason == "series_mismatch":
            series.SeriesInstanceUID = "2.25.1"
        elif reason == "image_mismatch":
            ds.ROIContourSequence[0].ContourSequence[0].ContourImageSequence[0].ReferencedSOPInstanceUID = "2.25.1"
        elif reason == "invalid_roi":
            ds.StructureSetROISequence[1].ROIName = "sample"
        elif reason == "no_retained_series":
            shutil.rmtree(job / "input")
        else:
            ds.Modality = "CT"

    client, base = api
    result = upload(client, base, supplied(job, alter))
    assert result.status_code == 400 and result.json() == {"detail": reason}
    assert not (job / "targets").exists()


def test_supplied_stream_limit(api, job, monkeypatch):
    client, base = api
    monkeypatch.setenv("TARGET_MAX_RTSTRUCT_BYTES", "8")
    # Exercise the ASGI stream directly. TestClient coalesces body iterators.
    import asyncio
    from starlette.requests import Request
    from fastapi import HTTPException
    from portal_targets import build_body

    async def receive():
        nonlocal reads
        reads += 1
        assert reads == 1
        return dict(type="http.request", more_body=True,
                    body=b'--abc\r\nContent-Disposition: form-data; name="rtstruct"; filename="x"\r\n\r\n1234567890123456')

    reads = 0
    request = Request(dict(type="http", headers=[(b"content-type", b"multipart/form-data; boundary=abc")]), receive)
    with pytest.raises(HTTPException) as caught:
        asyncio.run(build_body(request))
    assert caught.value.detail == "too_large" and caught.value.status_code == 400
    assert upload(client, base, supplied(job)).json() == {"detail": "too_large"}
    assert not (job / "targets").exists()


def test_supplied_client(live_portal, job, tmp_path):
    facts = tmp_path / "facts.json"
    facts.write_text(json.dumps(CASE))
    assert cli.main(["--url", live_portal, "target-build", job.name, str(facts),
                     "--confirmed-by", "Dr Example", "--rtstruct", str(job / "output/total_RTSTRUCT.dcm"), "--poll", "0.1"]) == 0
    state = json.loads(next((job / "targets").glob("*/build.json")).read_text())
    assert state["confirmed_by"] == "Dr Example"
    assert all(not s["found"] for s in state["supplied_rtstruct"]["sources"])


def test_supplied_optional(api, job):
    client, base = api
    assert upload(client, base + "/plan", supplied(job)).status_code == 415
    assert upload(client, base, b"PrivateMarker").json() == {"detail": "invalid_rtstruct"}
    response = client.post(base, files={"facts": ("facts.json", json.dumps(EMPTY))})
    assert response.status_code == 202
    assert "supplied_rtstruct" not in wait(client, base + "/" + response.json()["id"])


def test_supplied_bed_preview_and_build(api, job, portal):
    """Exercise the indexed bed guideline on the synthetic job and a renamed test ROI."""
    client, base = api
    portal.targets.data = DATA.parents[2] / "guidelines"
    catalog = client.get(base + "/protocols").json()
    bed = next(p for p in catalog if p["id"] == "prostate-bed-estro-acrop-2023")
    source, = bed["supplied_sources"]
    assert source["roi"] == "CTV_Bed" and source["required"] and not source["alternative"]
    assert source["definition_note"]
    facts = {f["key"]: True if f["type"] == "boolean" else f["values"][0] for f in bed["facts"]}
    case = dict(EMPTY, protocol_id=bed["id"], facts=facts)
    response = client.post(base + "/plan?steps=true", json=case)
    assert response.status_code == 200
    preview = response.json()
    step, = preview["steps"]["PTV_Bed"]
    assert step["inputs"] == ["supplied_bed"] and step["margin_mm"] == 5
    assert step["rule_refs"][0]["rule_id"] == "bed-009"
    assert preview["plan"]["source_conflicts"] == {}
    rectum = next(p for p in catalog if p["id"] == "rectum-ctv-international-2016")
    answers = {f["key"]: f["key"] in ("ct4", "sphincter_infiltration") for f in rectum["facts"] if f["type"] == "boolean"}
    response = client.post(base + "/plan?steps=true", json=dict(EMPTY, protocol_id=rectum["id"], facts=answers))
    assert response.status_code == 200, response.text
    assert list(response.json()["plan"]["source_conflicts"]) == ["anterior_nodes"]
    data = supplied(job, lambda ds: setattr(ds.StructureSetROISequence[0], "ROIName", "CTV_Bed"))
    response = upload(client, base, data, case)
    result = wait(client, base + "/" + response.json()["id"])
    structure, = result["structures"]
    assert structure["partial"] and structure["name"] == "PTV_Bed" and structure["dicom_type"] == "PTV"
    assert result["supplied_rtstruct"]["sources"] == [dict(input="supplied_bed", roi="CTV_Bed", found=True)]


def test_confirmation(api, job, tmp_path):
    client, base = api
    for value in ("", " ", None, 1, "x"*201, "a\nb", "a\tb", "a\x7fb", "a\u2028b"):
        assert client.post(base, json=dict(EMPTY, confirmed_by=value)).status_code == 400
    name = "Dr " + "É"*197
    path = submit(client, base, dict(EMPTY, confirmed_by=name))
    detail = wait(client, path)
    assert detail["confirmed_by"] == name and detail["facts"] == EMPTY
    root = job/"targets"/detail["id"]
    assert json.loads((root/"build.json").read_text())["confirmed_by"] == name
    target = tmp_path/"named.zip"
    target.write_bytes(client.get(path+"/download").content)
    manifest = cli.verify_target_zip(target)
    assert manifest["confirmed_by"] == name
    schema = Path(__file__).parents[1] / "schemas/target-manifest-1.0.schema.json"
    jsonschema.validate(manifest, json.loads(schema.read_text()))
    assert client.delete(path).status_code == 200 and not root.exists()


def test_preview_digest(api, job):
    client, base = api
    preview = client.post(base + "/plan", json=CASE).json()
    digest = preview["plan_sha256"]
    assert len(bytes.fromhex(digest)) == 32
    assert client.post(base + "/plan?steps=true", json=dict(reversed(list(CASE.items())))).json()["plan"] == preview
    changed = dict(CASE, facts={"enabled": False}, expected_plan_sha256=digest)
    refused = client.post(base, json=changed)
    assert refused.status_code == 409
    assert refused.json() == {"detail": "The plan changed after the preview. Preview it again."}
    assert not (job / "targets").exists()
    record = wait(client, submit(client, base, dict(CASE, expected_plan_sha256=digest)))
    assert record["expected_plan_sha256"] == record["plan"]["plan_sha256"] == digest
    assert record["facts"] == CASE
    assert wait(client, submit(client, base, EMPTY))["expected_plan_sha256"] is None


def test_plan_digest_content(tmp_path):
    from target_planning import plan_digest

    record = dict(protocol_id="demo", facts={"flag": False}, parameter_selections={"size": 0},
                  currency={"age_days": 1, "stale": False}, warnings=[{"code": "a"}],
                  evidence_verification={"status": "verified"}, volumes=[{"instruction": "A"}],
                  organs_at_risk={"organ": {"status": "included"}},
                  anatomy={"seed": {"source": {"kind": "model", "task": "total"}}})
    meta = {"id": "job-a", "series": {"series_uid": "2.25.1"}}

    def digest(**changes):
        return plan_digest(dict(record, **changes), "a" * 64, tmp_path, meta)

    original = digest()
    assert original == digest(extra={"empty": [], "note": None}, currency={"stale": False, "age_days": 2})
    assert original != plan_digest(record, "b" * 64, tmp_path, meta)
    for change in (dict(facts={}), dict(parameter_selections={}), dict(spec_sha256="a" * 64),
                   dict(currency={"stale": True}), dict(evidence_verification={"status": "absent"}),
                   dict(volumes=[{"instruction": "B"}]), dict(warnings=[{"code": "b"}]),
                   dict(organs_at_risk={"organ": {"status": "excluded"}})):
        assert digest(**change) != original

    # The digest names the job and the CT series instance UID recorded for it.
    for other in (dict(meta, id="job-b"), dict(meta, series={"series_uid": "2.25.2"}), {"id": "job-a"}):
        assert plan_digest(record, "a" * 64, tmp_path, other) != original

    # Model contour files bind from their bytes on disk, not from the result zip manifest.
    folder = tmp_path / "output"
    folder.mkdir()
    model = folder / "total_RTSTRUCT.dcm"
    model.write_bytes(b"first contour")
    first = digest()
    assert first != original
    model.write_bytes(b"second contour")
    second = digest()
    assert second != first
    model.write_bytes(b"first contour")
    assert digest() == first
    model.unlink()
    assert digest() == original != first


def test_digest_binds_job_and_model_files(api, portal, job):
    client, base = api
    preview = client.post(base + "/plan", json=CASE).json()
    digest = preview["plan_sha256"]
    # Another job with the same scan and model contours has another digest.
    other = portal.BASE / "20260101-000000-00000000000000000002-abcd1234"
    shutil.copytree(job, other)
    meta = json.loads((other / "job.json").read_text())
    (other / "job.json").write_text(json.dumps(dict(meta, id=other.name, created=time.time())))
    other_base = f"/api/v1/jobs/{other.name}/targets"
    assert client.post(other_base + "/plan", json=CASE).json()["plan_sha256"] != digest
    swapped = client.post(other_base, json=dict(CASE, expected_plan_sha256=digest))
    assert swapped.status_code == 409
    assert swapped.json() == {"detail": "The plan changed after the preview. Preview it again."}
    assert not (other / "targets").exists()
    # Unchanged files still build with the preview digest.
    assert wait(client, submit(client, base, dict(CASE, expected_plan_sha256=digest)))["state"] == "complete"
    # A model contour file replaced on disk after the preview is refused.
    model = job / "output/total_RTSTRUCT.dcm"
    write_rtstruct(job / "input", model)
    replaced = client.post(base, json=dict(CASE, expected_plan_sha256=digest))
    assert replaced.status_code == 409
    assert replaced.json() == {"detail": "The plan changed after the preview. Preview it again."}
    assert len(client.get(base).json()) == 1
    with zipfile.ZipFile(job / "rtstruct-results.zip") as archive:
        assert archive.read("total_RTSTRUCT.dcm") != model.read_bytes()
    # The preview follows the file now on disk.
    preview = client.post(base + "/plan", json=CASE).json()
    assert preview["plan_sha256"] != digest
    # A model contour file missing at build time is an error, not a silent pass.
    model.unlink()
    missing = client.post(base, json=dict(CASE, expected_plan_sha256=preview["plan_sha256"]))
    assert missing.status_code == 409
    assert missing.json() == {"detail": "The plan changed after the preview. Preview it again."}
    assert len(client.get(base).json()) == 1


def test_distance_limit(api, portal):
    client, base = api
    portal.targets.data = Path(__file__).parents[1] / "guidelines"
    case = dict(EMPTY, protocol_id="bladder-radical-2021", parameter_selections={"index_sa": 100000})
    preview = client.post(base + "/plan", json=case)
    assert preview.status_code == 200
    response = client.post(base, json=dict(case, expected_plan_sha256=preview.json()["plan_sha256"]))
    assert response.status_code == 400
    assert response.json() == {"detail": "The selected distance is larger than the image."}


def test_indexed_previews_match_planner(api, portal, tmp_path):
    from argparse import Namespace
    from plan_targets import run
    from target_engine.spec import spec_hash
    from target_planning import public

    client, base = api
    data = portal.targets.data = DATA.parents[2] / "guidelines"
    catalog = client.get(base + "/protocols").json()
    assert len(catalog) == len(list((data / "protocols").glob("*[0-9].json"))) >= 7
    for entry in catalog:
        pid = entry["id"]
        answers = {f["key"]: (True if f["type"] == "boolean" else
                              f["values"][:1] if f["type"] == "enum_set" else f["values"][0])
                   for f in entry["facts"]}
        case = dict(EMPTY, protocol_id=pid, facts=answers)
        path = tmp_path / "answers.json"
        path.write_text(json.dumps(case))
        output = tmp_path / pid
        run(Namespace(command=None, protocol=pid, data_dir=data, facts=path, output_dir=output,
                      today=None, max_age_days=90, report=None, max_combinations=4, rules_dir=None))
        expected = json.loads((output / "target_plan.json").read_text())
        if expected["spec_sha256"]:
            # The package always uses a quotation-free executable specification.
            spec = json.loads((output / "target_spec.json").read_text())
            expected["spec_sha256"] = spec_hash(public(spec, False))
        response = client.post(base + "/plan?steps=true", json=case)
        assert response.status_code == 200, (pid, response.text)
        preview = response.json()["plan"]
        assert len(preview.pop("plan_sha256")) == 64
        assert preview == public(expected, portal.targets.show_quotes), pid


def test_portal_references_show_the_paper_place(api, portal, job):
    client, base = api
    portal.targets.data = DATA.parents[2] / "guidelines"
    catalog = client.get(base + "/protocols").json()
    entry = next(item for item in catalog if item["id"] == "bladder-radical-2021")
    case = dict(EMPTY, protocol_id="bladder-radical-2021")
    preview = client.post(base + "/plan", json=case)
    assert preview.status_code == 200, preview.text

    def references(value):
        if isinstance(value, dict):
            if "source_id" in value and "locator" in value:
                yield value
            for child in value.values():
                yield from references(child)
        elif isinstance(value, list):
            for child in value:
                yield from references(child)

    for refs in (list(references(entry)), list(references(preview.json()))):
        assert refs
        for ref in refs:
            assert ref.get("place"), ref
            assert ".txt" not in ref["place"] and "text L" not in ref["place"], ref
            assert ref.get("locator"), ref
    assert any(ref["place"] == "Table 4" for ref in references(preview.json()))


def test_invalid_record_archive_and_legacy_read(api, portal, job, tmp_path):
    from guideline_registry.protocol_schema import check_schema

    client, base = api
    data = portal.targets.data = shutil.copytree(DATA, tmp_path / "registry")
    (data / "protocols/synthetic-switch.json.verification.json").write_text("{")
    path = submit(client, base)
    build = wait(client, path)
    root = job / "targets" / build["id"]
    assert build["state"] == "complete", (root / "build.log").read_text()
    plan = json.loads((root / "target_plan.json").read_text())
    spec = json.loads((root / "target_spec.json").read_text())
    assert spec["evidence_verification"] == plan["evidence_verification"]["status"] == "invalid"
    check_schema(plan, "target-plan")
    check_schema(spec, "target-spec")
    with zipfile.ZipFile(io.BytesIO(client.get(path + "/download").content)) as archive:
        assert json.loads(archive.read("target_plan.json"))["evidence_verification"]["status"] == "invalid"
        names = archive.namelist()
        files = {name: json.loads(archive.read(name)) for name in names if name.endswith(".json")}
    manifest = next(v for k, v in files.items() if "manifest" in k)
    result = next(v for k, v in files.items() if "result" in k)
    assert manifest["evidence_verification"]["status"] == result["evidence_verification"] == "invalid", names
    for record, name in ((manifest, "target-manifest"), (result, "target-result")):
        schema = Path(__file__).parents[1] / f"schemas/{name}-1.0.schema.json"
        jsonschema.validate(record, json.loads(schema.read_text()))
    plan["evidence_verification"]["status"] = "absent"
    (root / "target_plan.json").write_text(json.dumps(plan))
    old = client.get(path).json()
    assert old["plan"]["evidence_verification"]["status"] == "absent"
    assert old["verification_status"] == "invalid"


def test_labels_and_manual_organ_only(api, portal, tmp_path):
    client, base = api
    data = portal.targets.data = shutil.copytree(DATA, tmp_path / "registry")
    pattern = data / "protocols/synthetic-pattern.json"
    protocol = json.loads(pattern.read_text())
    protocol["facts"]["colour"]["labels"] = {"red": "Red sample"}
    pattern.write_text(json.dumps(protocol))
    path = data / "protocols/synthetic-switch.json"
    protocol = json.loads(path.read_text())
    protocol.update(volumes=[], anatomy={}, parameters={}, facts={})
    organ = protocol["organs_at_risk"]["sample"]
    for field in ("source", "alternatives", "required"):
        del organ[field]
    organ.update(definition_match="unavailable",
                 rules_not_executed=[dict(reason="Draw the sample.", rule_refs=organ["rule_refs"])])
    path.write_text(json.dumps(protocol))
    catalog = client.get(base + "/protocols").json()
    assert catalog[0]["facts"][0]["labels"] == {"red": "Red sample"}
    case = dict(EMPTY, protocol_id=protocol["id"])
    preview = client.post(base + "/plan?steps=true", json=case).json()
    assert preview["steps"] == {} and preview["plan"]["volumes"] == []
    assert preview["plan"]["organs_at_risk"]["sample"]["state"] == "to be drawn manually"
    detail = wait(client, submit(client, base, case))
    assert detail["state"] == "complete" and detail["counts"]["manual_only"] == 1
    assert detail["plan"] == preview["plan"]


def test_contours_are_read_again_only_when_a_file_changes(api, job, monkeypatch):
    import target_planning
    client, base = api
    read, inspect = [], target_planning.inspect_model
    def counted(path, grid, affine, rois):
        read.append(sorted(rois))
        return inspect(path, grid, affine, rois)
    monkeypatch.setattr(target_planning, "inspect_model", counted)
    def sources():
        return [s for p in client.get(base + "/protocols").json() for s in p["model_sources"]]
    first = sources()
    assert len(read) == 1 and any(s["status"] == "available" for s in first)
    assert sources() == first and len(read) == 1
    wait(client, submit(client, base))
    assert len(read) == 1  # A build asks for a part of the same contours.
    path = job / "output/total_RTSTRUCT.dcm"
    ds = pydicom.dcmread(path)
    ds.StructureSetROISequence[0].ROIName = "other"
    ds.save_as(path)
    assert any(s.get("reason") == "missing_roi" for s in sources()) and len(read) == 2
    image = next((job / "input").iterdir())
    image.write_bytes(image.read_bytes() + b"\0\0")
    sources()
    assert len(read) == 3
    path.write_bytes(b"not DICOM")
    assert any(s.get("reason") == "invalid_rtstruct" for s in sources())
    sources()
    assert len(read) == 5  # A failed read is tried again.


def test_a_restart_reads_guidelines_and_contours_before_targets_is_opened(portal, job, monkeypatch):
    import target_planning
    monkeypatch.setattr(target_planning, "_checked", type(target_planning._checked)())
    target_planning._registry.cache_clear()
    inspect, load, read = target_planning.inspect_model, target_planning.load_protocol, []
    monkeypatch.setattr(target_planning, "inspect_model", lambda *args: read.append("contours") or inspect(*args))
    monkeypatch.setattr(target_planning, "load_protocol", lambda *args: read.append("guideline") or load(*args))
    with TestClient(portal.app) as client:
        deadline = time.monotonic() + 30
        while "contours" not in read and time.monotonic() < deadline:
            time.sleep(.05)
        assert sorted(set(read)) == ["contours", "guideline"]
        before = len(read)
        items = client.get(f"/api/v1/jobs/{job.name}/targets/protocols").json()
        assert any(s["status"] == "available" for p in items for s in p["model_sources"])
        assert len(read) == before
        # A contour file that changed since then is read again.
        path = job / "output/total_RTSTRUCT.dcm"
        path.write_bytes(path.read_bytes() + b"\0\0")
        client.get(f"/api/v1/jobs/{job.name}/targets/protocols")
        assert read[before:] == ["contours"]


@pytest.mark.parametrize("failing", ["running", "complete"])
def test_a_build_whose_state_cannot_be_written_ends_and_can_be_deleted(api, job, monkeypatch, failing):
    client, base = api
    write = portal_targets.write_state
    def full(root, state):
        if state["state"] == failing:
            raise OSError(28, "No space left on device")
        write(root, state)
    monkeypatch.setattr(portal_targets, "write_state", full)
    path = submit(client, base)
    record = wait(client, path)
    assert (record["state"], record["reason"]) == ("failed", "not_saved")
    assert [b["state"] for b in client.get(base).json()] == ["failed"]
    assert client.delete(path).status_code == 200


def test_reading_one_job_does_not_block_another(api, job, monkeypatch):
    import gc
    import target_planning
    from threading import Event, Thread
    client, base = api
    other = job.with_name("other")
    shutil.copytree(job, other)
    entered, release, inspect = Event(), Event(), target_planning.inspect_model
    def blocked(path, *args):
        if job.name in str(path):
            entered.set()
            assert release.wait(30)
        return inspect(path, *args)
    monkeypatch.setattr(target_planning, "inspect_model", blocked)
    first = []
    reader = Thread(target=lambda: first.append(client.get(base + "/protocols").status_code))
    reader.start()
    try:
        assert entered.wait(30)
        assert client.get(base.replace(job.name, other.name) + "/protocols").status_code == 200
        monkeypatch.setattr(target_planning.inventory, "__defaults__", (0.01,))
        response = client.get(base + "/protocols")
        assert response.status_code == 409 and "still being read" in response.json()["detail"]
    finally:
        release.set()
        reader.join()
    assert first == [200] and client.get(base + "/protocols").status_code == 200
    gc.collect()
    assert not target_planning._readers


def test_guideline_files_are_read_again_only_when_they_change(tmp_path, monkeypatch):
    import target_planning
    data = shutil.copytree(DATA, tmp_path / "data")
    target_planning.registry(data)
    read, original = [], Path.read_bytes
    def counted(path):
        read.append(path.name)
        return original(path)
    monkeypatch.setattr(Path, "read_bytes", counted)
    target_planning.registry(data)
    assert not read
    path = data / "protocols/synthetic-pattern.json"
    path.write_text(path.read_text().replace('"title": "', '"title": "Changed ', 1))
    assert any(p["title"].startswith("Changed ") for p in target_planning.registry(data)[0])
    assert path.name in read
    sources, stored = data / "sources.json", tmp_path / "stored.json"
    sources.rename(stored)
    sources.symlink_to(stored)
    title = target_planning.registry(data)[2][0]["title"]
    stored.write_text(stored.read_text().replace(json.dumps(title), '"Changed behind the link"', 1))
    assert target_planning.registry(data)[2][0]["title"] == "Changed behind the link"
