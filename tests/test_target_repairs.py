"""Synthetic regression checks for target packages, routes and worker lifecycle."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
from threading import Event
import time
import zipfile

import jsonschema
import numpy as np
import pydicom
import pytest

import portal_targets as service
import rtseg_client as cli
import target_planning as planning
from rtstruct_geometry import dicom_grid
from target_engine.geometry import Grid
from target_engine.inputs import MaskLoader
from test_portal_targets import (api, job, slow, CASE, CHILD, DATA, EMPTY, ready, submit,
                                 supplied, upload, wait)

ROOT = DATA.parents[2]
ZERO = dict(complete=0, partial=0, manual_only=0, not_constructed=0)


def test_package_consistency(api, job, tmp_path, monkeypatch):
    client, base = api
    path = submit(client, base)
    detail = wait(client, path)
    target = tmp_path / "test.zip"
    target.write_bytes(client.get(path + "/download").content)
    bid = detail["id"]
    manifest = cli.verify_target_zip(target, job.name, bid)
    assert manifest["counts"] == client.get(base).json()[0]["counts"] == detail["counts"]
    assert cli.main(["target-verify", str(target), "--job", job.name, "--build", bid]) == 0
    for other in [("other", bid), (job.name, "a"*32)]:
        with pytest.raises(cli.ManifestError):
            cli.verify_target_zip(target, *other)
    with zipfile.ZipFile(target) as archive:
        members = {key: archive.read(key) for key in archive.namelist() if key != cli.MANIFEST_NAME}
    assert b'"quote"' not in members["target_spec.json"]
    def reject(changes=None, drop=None, edit=None, directory=False):
        data = deepcopy(manifest)
        data.update(changes or {})
        with zipfile.ZipFile(target, "w") as z:
            for name, body in members.items():
                if drop == name:
                    data["files"] = [e for e in data["files"] if e["path"] != name]
                    continue
                if name == edit:
                    content = json.loads(body)
                    content["spec_sha256"] = "0"*64
                    body = json.dumps(content).encode()
                    digest = hashlib.sha256(body).hexdigest()
                    next(e for e in data["files"] if e["path"] == name).update(size=len(body), sha256=digest)
                    if name == "target_plan.json":
                        data["plan_sha256"] = digest
                z.writestr(name, body)
            if directory:
                z.writestr("empty/", b"")
            z.writestr(cli.MANIFEST_NAME, json.dumps(data))
        with pytest.raises(cli.ManifestError):
            cli.verify_target_zip(target)
    for key, value in dict(job_id="../bad", build_id="A"*32, spec_sha256=None, protocol_id="wrong",
                           source_id="wrong", evidence_verification={}, model_rtstructs=[],
                           source_series={"series_instance_uid": "2.25.9"}, counts=ZERO).items():
        reject({key: value})
    for name in ("target_spec.json", "target_plan.json", "target_result.json"):
        reject(edit=name)
    for name in ("target_spec.json", service.RT, service.RT+".orientation.json"):
        reject(drop=name)
    reject(directory=True)
    local = cli.RTsegClient("http://localhost")
    monkeypatch.setattr(local, "_request", lambda *a, sink, **kw: shutil.copyfile(target, sink))
    dst = tmp_path / "unverified.zip"
    with pytest.raises(cli.ManifestError):
        local.download_targets(job.name, bid, dst)
    assert not dst.exists()


def test_plan_only_schema(api, job, tmp_path):
    client, base = api
    path = submit(client, base, EMPTY)
    detail = wait(client, path)
    result = json.loads((job / "targets" / detail["id"] / "target_result.json").read_text())
    schema = json.loads((ROOT / "schemas/target-result-1.0.schema.json").read_text())
    jsonschema.validate(result, schema)
    assert result["structures"] == [] and result["spec_sha256"] is None
    assert detail["counts"] == ZERO
    refusal = upload(client, base, supplied(job), EMPTY)
    assert refusal.status_code == 400 and refusal.json()["detail"] == "no_supplied_contours"
    assert not list((job/"targets").glob("*/supplied.dcm"))
    target = tmp_path / "empty.zip"
    target.write_bytes(client.get(path + "/download").content)
    assert cli.verify_target_zip(target)["counts"] == ZERO


def test_storage_and_recovery(api, job, portal, caplog, tmp_path):
    client, base = api
    parent = base.removesuffix("/targets")
    metadata = json.loads((job / "job.json").read_text())
    del metadata["created"]
    (job / "job.json").write_text(json.dumps(metadata))
    stamp = time.time_ns() - 5000000000
    os.utime(job, ns=(stamp, stamp))
    first = submit(client, base, EMPTY)
    assert job.stat().st_mtime_ns == stamp
    targets = job / "targets"
    good = targets / first.split("/")[-1]
    state = json.loads((good / "build.json").read_text())
    outside = tmp_path / "untouched"
    outside.mkdir()
    (outside / "build.json").write_text("PrivateMarker")
    for name in (".stage-hidden", "bad", "A"*32, "1"*32, "2"*32, "3"*32):
        path = targets / name
        path.mkdir()
        (path / "build.json").write_text(json.dumps(dict(state, state="queued", id=str(outside))))
    (targets / ("2"*32) / "build.json").write_text("PrivateMarker")
    (targets / ("3"*32) / "build.json").unlink()
    (targets / ("3"*32) / "build.json").symlink_to(outside / "build.json")
    (targets / ("4"*32)).symlink_to(outside)
    for invalid in ("bad", ".stage-hidden", "A"*32, "1"*32, "2"*32, "3"*32, "4"*32, "%2e%2e%5cx"):
        assert client.get(base + "/" + invalid).status_code == 404
    assert client.get(parent).json()["target_builds"] == len(client.get(base).json()) == 1
    assert ready(client, parent + "/viewer").status_code == 200
    other = job.with_name("other")
    other.mkdir()
    (other / "targets").symlink_to(targets)
    link = job.with_name("linked")
    link.symlink_to(job)
    for suffix in ("", "/targets", "/viewer"):
        assert client.get("/api/v1/jobs/linked" + suffix).status_code == 404
    for bad in ("upload-abc", "session-abc", "evil%5cpath", "a"*129):
        assert client.get(f"/api/v1/jobs/{bad}/targets").status_code == 404
    for bad in ("../sources", "/etc/passwd", "x\\y", ".stage-hidden"):
        assert client.post(base, json=dict(CASE, protocol_id=bad)).status_code == 400
    (good / "build.json").write_text(json.dumps(dict(state, state="running")))
    portal.targets.recover(portal.BASE)
    assert client.get(first).json()["reason"] == "interrupted"
    assert "PrivateMarker" not in caplog.text and (outside / "build.json").read_text() == "PrivateMarker"
    newer = targets / ("f"*32)
    newer.mkdir()
    (newer / "build.json").write_text(json.dumps(dict(state, id=newer.name)))
    portal.targets.limit = 2
    submit(client, base, EMPTY)
    assert newer.exists() and not good.exists() and outside.exists()
    targets.rename(job / "saved")
    targets.symlink_to(job / "saved")
    assert client.get(base).json() == [] and client.get(base + "/" + newer.name).status_code == 404


def test_delete_during_package(api, job, monkeypatch):
    client, base = api
    entered, release, done = Event(), Event(), Event()
    original = service.package
    def hold(*args):
        entered.set()
        assert release.wait(10)
        original(*args)
        done.set()
    monkeypatch.setattr(service, "package", hold)
    submit(client, base)
    assert entered.wait(20)
    with ThreadPoolExecutor() as pool:
        result = pool.submit(client.delete, base.removesuffix("/targets"))
        time.sleep(.1)
        assert not result.done()
        release.set()
        assert result.result(10).status_code == 200
    assert done.is_set() and not job.exists()


@pytest.mark.parametrize("key,value", [("TARGET_TIMEOUT_SECONDS", s) for s in ("nan","inf","0","-1","oops")] +
                         [(key, s) for key in ("TARGET_WORKERS","TARGET_MAX_QUEUE","TARGET_MAX_LOG_BYTES",
                          "TARGET_MAX_RTSTRUCT_BYTES","TARGET_MAX_FACTS_BYTES","TARGET_MAX_BUILDS_PER_JOB") for s in ("0","-1","oops")])
def test_configuration(key, value, monkeypatch):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match=key):
        service.TargetService(None, "")


def test_global_limits(api, job, slow, monkeypatch):
    client, base = api
    monkeypatch.setenv("TARGET_MAX_FACTS_BYTES", "8")
    for path in (base, base+"/plan"):
        response = client.post(path, content=b"bad-json!", headers={"Content-Type": "application/json"})
        assert response.status_code == 413 and response.headers["cache-control"] == "private, no-store"
    assert upload(client, base, supplied(job)).status_code == 413
    monkeypatch.delenv("TARGET_MAX_FACTS_BYTES")
    other = job.with_name("other")
    shutil.copytree(job, other)
    slow.queue_limit = 1
    wait(client, submit(client, base), ("running",))
    second = submit(client, base)
    assert client.get(second).json()["queue_position"] == 1
    assert client.post(base.replace(job.name, other.name), json=CASE).status_code == 429
    assert not (other / "targets").exists()
    slow.shutdown()
    with pytest.raises(RuntimeError):
        slow.executor.submit(lambda: None)


def test_exit_and_bounded_log(api, job, slow, portal, caplog):
    client, base = api
    slow.log_limit = 128
    service.BUILDER.write_text(CHILD + "sys.stdout.buffer.write(b'0' * 100000 + b'END\\n')\nsys.stdout.flush()\nsys.exit(1)\n")
    marker = "PrivateBasis-75"
    case = dict(CASE, declarations={"seed": {"status": "failed", "basis": marker}})
    bad = client.post(base, json=dict(case, note=marker))
    assert bad.status_code == 400 and marker not in bad.text
    path = submit(client, base, case)
    result = wait(client, path)
    assert result["reason"] == "builder_failed" and result["counts"] == dict(ZERO, manual_only=1)
    assert marker in json.dumps(result["facts"])
    root = job / "targets" / result["id"]
    assert not (root / service.RT).exists()
    log = (root / "build.log").read_bytes()
    assert len(log) == 128 and b"truncated" in log and log.endswith(b"END\n")
    child = int(log.splitlines()[0])
    until = time.monotonic()+5
    while (stat := portal.proc_stat(child)) and stat[0] != "Z":
        assert time.monotonic() < until
        time.sleep(.01)
    for url in (base, base.removesuffix("/targets"), base+"/protocols", path+"/download"):
        assert marker not in client.get(url).text
    for p in job.rglob("*"):
        if p.is_file() and (root not in p.parents or p.name == "build.log"):
            assert marker.encode() not in p.read_bytes()
    assert marker not in caplog.text


def test_live_python310():
    python = Path.home()/".local/bin/python3.10"
    if not python.is_file():
        pytest.skip("Python 3.10 interpreter unavailable")
    subprocess.run([python, "-c", """
import portal_targets, target_planning, target_package, guideline_registry, plan_targets, rtseg_client
from guideline_registry.index import _report_time
assert _report_time(dict(date="2001-01-01", created_at="2001-01-01T12:00:00Z")).endswith("+00:00")
data = guideline_registry.DATA
name = "prostate-bed-estro-acrop-2023"
p = plan_targets.load_protocol(data / "protocols" / (name + ".json"))
facts = {k: True if f["type"] == "boolean" else f["values"][0] for k,f in p["facts"].items()}
spec, plan = target_planning.plan(data, dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                                            protocol_id=name, facts=facts))
assert spec["structures"][0]["name"] == "PTV_Bed"
assert target_package.counts(plan)["complete"] == 0
assert rtseg_client.checked_job_id("sample") == "sample"
assert portal_targets.setting("TARGET_WORKERS", 1) >= 1
"""], cwd=ROOT, check=True)


def test_registry_cache(api, portal, job, tmp_path, monkeypatch, caplog):
    client, base = api
    data = portal.targets.data = Path(shutil.copytree(DATA, tmp_path/"registry"))
    protocol = data / "protocols/synthetic-switch.json"
    calls = []
    original = planning.validate_protocol
    def track(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(planning, "validate_protocol", track)
    url = "/api/v1/guidelines/protocols"
    assert client.get(url).status_code == 200
    assert client.get(base+"/protocols").status_code == 200
    assert client.post(base+"/plan", json=CASE).status_code == 200
    assert len(calls) == 3
    stamp = protocol.stat().st_mtime_ns
    protocol.write_text(protocol.read_text().replace("Synthetic shapes", "Synthetic Shapes"))
    os.utime(protocol, ns=(stamp, stamp))
    assert client.get(url).json()[1]["title"] == "Synthetic Shapes"
    assert len(calls) == 6
    for key in ("facts", "sources", "topics"):
        path = data / (key+".json")
        path.write_bytes(path.read_bytes()+b" ")
        assert client.get(url).status_code == 200
    assert len(calls) == 15
    verification = Path(str(protocol)+".verification.json")
    verification.write_text("PrivateRecord")
    for path in (url, "/api/v1/guidelines/status", base+"/protocols", base+"/plan", base):
        response = client.post(path, json=CASE) if path in (base,base+"/plan") else client.get(path)
        assert response.status_code in (200, 202) and "PrivateRecord" not in response.text
        if path in (url, base+"/protocols"):
            assert [p["evidence_verification"]["status"] for p in response.json()] == ["absent", "invalid", "absent"]
        if path == base+"/plan":
            assert response.json()["evidence_verification"]["status"] == "invalid"
        if path == base:
            detail = wait(client, base+"/"+response.json()["id"])
            assert detail["plan"]["evidence_verification"]["status"] == "invalid"
            assert detail["state"] == "complete" and detail["verification_status"] == "invalid"
            assert "Protocol not verified (invalid)" in next(portal.targets.overlays(job))[1][1]
        assert response.headers["cache-control"] == "private, no-store"
    assert "PrivateRecord" not in caplog.text
    assert client.post(base+"/plan", json=EMPTY).status_code == 200
    verification.unlink()
    protocol.unlink()
    protocol.symlink_to(DATA/"protocols"/protocol.name)
    assert len(client.get(url).json()) == 2
    assert client.post(base+"/plan", json=CASE).status_code == 400


@pytest.mark.parametrize("reason", ["multiple_series", "no_series", "frame_mismatch", "image_mismatch",
                                    "invalid_rtstruct", "invalid_roi"])
def test_model_reasons(api, job, reason):
    client, base = api
    path = job / "output/total_RTSTRUCT.dcm"
    ds = pydicom.dcmread(path)
    if reason == "multiple_series":
        image = next((job/"input").iterdir())
        ct = pydicom.dcmread(image)
        ct.SeriesInstanceUID = "2.25.8"
        ct.save_as(image)
    elif reason == "no_series":
        shutil.rmtree(job/"input")
    elif reason == "frame_mismatch":
        ds.ReferencedFrameOfReferenceSequence[0].FrameOfReferenceUID = "2.25.7"
    elif reason == "image_mismatch":
        ds.ROIContourSequence[0].ContourSequence[0].ContourImageSequence[0].ReferencedSOPInstanceUID = "2.25.7"
    elif reason == "invalid_roi":
        ds.ROIContourSequence[0].ContourSequence[0].ContourGeometricType = "OPEN_PLANAR"
    else:
        ds.Modality = "CT"
    ds.save_as(path)
    source = client.get(base+"/protocols").json()[1]["model_sources"][0]
    assert source["status"] == "not_eligible" and source["reason"] == reason
    result = client.post(base, json=CASE)
    assert result.status_code == 409 and result.json()["detail"]["reason"] == reason
    assert not (job/"targets").exists()


def test_late_input_failure(api, job, monkeypatch):
    client, base = api
    original = service.inventory
    def changing(*args):
        files = original(*args)
        if (job/"targets").exists():
            files["total"].write_bytes(b"PrivateInput")
        return files
    monkeypatch.setattr(service, "inventory", changing)
    result = wait(client, submit(client, base))
    assert result["reason"] == "input_failed"
    assert result["input_kind"] == "model_rtstruct" and result["task"] == "total"
    assert "PrivateInput" not in json.dumps(result)


def test_upload_lock_and_reader(api, job, portal, monkeypatch):
    client, base = api
    def break_roi(ds):
        ds.ROIContourSequence[0].ContourSequence[0].ContourGeometricType = "OPEN_PLANAR"
    data = supplied(job, break_roi)
    assert upload(client, base, data).json() == {"detail":"invalid_roi"}
    # A selected plan with no supplied source rejects any upload.
    directory = portal.targets.data = Path(shutil.copytree(DATA, job.parent/"protocol-test"))
    path = directory/"protocols/synthetic-switch.json"
    protocol = json.loads(path.read_text())
    for group in ("anatomy", "organs_at_risk"):
        for entry in protocol[group].values():
            del entry["alternatives"]
    path.write_text(json.dumps(protocol))
    def unused(ds):
        del ds.ROIContourSequence
    response = upload(client, base, supplied(job, unused))
    assert response.status_code == 400 and response.json()["detail"] == "no_supplied_contours"
    assert not (job/"targets").exists()
    portal.targets.data = DATA
    data = supplied(job)
    entered, release = Event(), Event()
    original = service.check_upload
    def hold(*args):
        value = original(*args)
        entered.set()
        assert release.wait(10)
        return value
    monkeypatch.setattr(service, "check_upload", hold)
    with ThreadPoolExecutor() as pool:
        creating = pool.submit(upload, client, base, data)
        assert entered.wait(5)
        try:
            assert pool.submit(client.get, base).result(3).status_code == 200
            assert pool.submit(client.delete, base.removesuffix("/targets")).result(3).status_code == 200
        finally:
            release.set()
        assert creating.result().status_code == 404 and not job.exists()


def test_required_supplied(api, job, portal):
    client, base = api
    portal.targets.data = ROOT/"guidelines"
    bed = next(p for p in client.get(base+"/protocols").json() if p["id"] == "prostate-bed-estro-acrop-2023")
    facts = {f["key"]: True if f["type"] == "boolean" else f["values"][0] for f in bed["facts"]}
    case = dict(EMPTY, protocol_id=bed["id"], facts=facts)
    for result in [client.post(base, json=case), upload(client, base, supplied(job), case)]:
        assert result.status_code == 409 and result.json()["detail"]["roi"] == "CTV_Bed"
    assert not (job/"targets").exists()


def test_overlay_isolation(api, job):
    client, base = api
    url = base.removesuffix("targets")+"viewer"
    before = ready(client, url).json()["structure_sets"]
    record = wait(client, submit(client, base))
    (job/"targets"/record["id"]/service.RT).write_bytes(b"bad")
    sets = ready(client, url).json()["structure_sets"]
    assert sets[:-1] == before
    assert sets[-1]["build_id"] == record["id"] and sets[-1]["overlay_status"] == "failed"


def test_single_plane_and_mask_paths(synthetic_ct, tmp_path):
    paths = list(synthetic_ct.iterdir())
    for p in paths[1:]:
        p.unlink()
    ds = pydicom.dcmread(paths[0])
    del ds.SliceThickness
    ds.SpacingBetweenSlices = 3
    ds.save_as(paths[0])
    shape, affine, slices = dicom_grid(synthetic_ct, None)
    grid = Grid(slices)
    assert grid.volume_cm3(np.ones(shape, bool)) == pytest.approx(np.prod(shape)*grid.areas[0]*3/1000)
    del ds.SpacingBetweenSlices
    ds.save_as(paths[0])
    with pytest.raises(ValueError, match="spacing"):
        dicom_grid(synthetic_ct, None)
    directory = tmp_path/"masks"
    directory.mkdir()
    outside = tmp_path/"outside"
    outside.touch()
    (directory/"linked").symlink_to(outside)
    for name in ("../outside", str(outside), "linked"):
        with pytest.raises(ValueError, match="outside mask directory"):
            MaskLoader({"a":{"b": name}}, directory, None, grid, affine)


def test_route_outcomes_and_evidence(api, portal, job, tmp_path):
    from guideline_registry.protocol_verification import TOOL_VERSION, LISTS, checker_digest
    client, base = api
    directory = portal.targets.data = Path(shutil.copytree(DATA, tmp_path/"evidence"))
    path = directory/"protocols/synthetic-switch.json"
    protocol = json.loads(path.read_text())
    protocol["parameters"] = {}
    protocol["organs_at_risk"] = {}
    seed = protocol["anatomy"]["seed"]
    del seed["alternatives"]
    for key, roi in [("edge", "spleen"), ("optional", "pancreas"), ("absent", "kidney_right")]:
        protocol["anatomy"][key] = dict(seed, source=dict(seed["source"], roi=roi), required=key!="optional")
    shape, _, manual = protocol["volumes"]
    def volume(name, *operands, peer=None):
        step = dict(id="copy", op="subtract" if len(operands)>1 else "union",
                    inputs=list(operands), rule_refs=shape["rule_refs"])
        item = dict(shape, name=name, steps=[step])
        if peer:
            item["part_of_target"] = {"name":"Group", "with":[peer]}
        return item
    protocol["volumes"] = [volume("Full","seed"), volume("Edge","edge"),
                           volume("Omit","seed","optional"), volume("PartA","seed",peer="PartB"),
                           volume("PartB","absent",peer="PartA"), manual]
    path.write_text(json.dumps(protocol))
    case = dict(CASE, parameter_selections={}, declarations={"absent":dict(status="failed",basis="flag-7")})
    model = job/"output/total_RTSTRUCT.dcm"
    ds = pydicom.dcmread(model)
    for contour in ds.ROIContourSequence[1].ContourSequence:
        points = np.array(contour.ContourData, float).reshape(-1,3)
        points[:,0] -= points[:,0].min()
        contour.ContourData = points.ravel().tolist()
    ds.save_as(model)
    verification = Path(str(path)+".verification.json")
    for status in ("verified", "stale", "foreign"):
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if status == "verified" else "a"*64
        owner = "synthetic-other" if status == "foreign" else protocol["id"]
        verification.write_text(json.dumps(dict(protocol_id=owner, protocol_sha256=digest,
            checker_sha256=checker_digest(), rules_sha256="a"*64, tool_version=TOOL_VERSION, date="2001-01-01", **{k:[] for k in LISTS})))
        assert client.get(base+"/protocols").json()[1]["evidence_verification"]["status"] == status
        route = submit(client, base, case)
        detail = wait(client, route)
        assert detail["state"] == "complete", detail
        assert detail["plan"]["evidence_verification"]["status"] == status
        assert client.get(base).json()[0]["verification_status"] == status
        overlays = {bid: label for _, (bid, label, _) in portal.targets.overlays(job)}
        assert ("Protocol not verified" in overlays[detail["id"]]) == (status != "verified")
        if status != "verified":
            assert f"Protocol not verified ({status})" in overlays[detail["id"]]
        assert detail["counts"] == dict(complete=1, partial=3, not_constructed=1, manual_only=1)
        assert client.get(base).json()[0]["counts"] == detail["counts"]
        structures = {s["name"]:s for s in detail["structures"]}
        assert structures["Omit"]["outcome"] == "constructed_with_omissions"
        assert structures["Edge"]["truncated_inputs"] == ["edge"]
        assert "target_part_missing" in structures["PartA"]["partial_causes"]
        with zipfile.ZipFile(io.BytesIO(client.get(route+"/download").content)) as archive:
            manifest = json.loads(archive.read(cli.MANIFEST_NAME))
            assert manifest["counts"] == detail["counts"]
            assert manifest["evidence_verification"]["status"] == status
            rt = pydicom.dcmread(io.BytesIO(archive.read(service.RT)))
            labels = {r.ROIName:r.get("ROIDescription","") for r in rt.StructureSetROISequence}
            assert set(labels) == {"Full","Omit","Edge","PartA"}
            assert "Group incomplete" in labels["PartA"]
            for name, description in labels.items():
                assert ("Partial" in description) == (name!="Full")
                assert ("Unverified (stale)" in description) == (status=="stale")


def test_successful_builder_group(api, job, slow, portal):
    client, base = api
    real = Path(service.__file__).with_name("build_targets.py")
    service.BUILDER.write_text(CHILD + f"sys.exit(subprocess.call([sys.executable, {str(real)!r}, *sys.argv[1:]]))\n")
    record = wait(client, submit(client, base))
    assert record["state"] == "complete" and not slow.readers
    log = job/"targets"/record["id"]/"build.log"
    child = int(log.read_text().splitlines()[0])
    until = time.monotonic()+5
    while (stat := portal.proc_stat(child)) and stat[0] != "Z":
        assert time.monotonic() < until
        time.sleep(.01)


def test_declared_missing_and_expired(api, portal, job):
    client, base = api
    case = dict(CASE, declarations={k: dict(status="failed", basis="test") for k in ("seed","sample")})
    route = submit(client, base, case)
    record = wait(client, route)
    assert record["counts"] == dict(ZERO, not_constructed=3, manual_only=1)
    assert all(s["outcome"] == "not_constructed" for s in record["structures"])
    portal.save_metadata(job, created=1)
    for path in (route, route+"/download", base, base+"/protocols"):
        response = client.get(path)
        assert response.status_code == 404 and response.headers["Cache-Control"] == "private, no-store"
    assert client.delete(route).status_code == 404
    for path in (base, base+"/plan"):
        assert client.post(path, json=CASE).status_code == 404
    parent = base.removesuffix("/targets")
    assert client.get(parent).status_code == 200 and client.delete(parent).status_code == 200


@pytest.mark.parametrize("part", ["input", "output", "image", "model"])
def test_linked_source_rejected(api, job, part):
    client, base = api
    path = {"image": next((job/"input").iterdir()), "model": job/"output/total_RTSTRUCT.dcm"}.get(part, job/part)
    saved = job.parent/"saved-source"
    path.rename(saved)
    path.symlink_to(saved)
    for response in [client.get(base+"/protocols"), client.post(base, json=CASE)]:
        assert response.status_code == 404
        assert response.headers["cache-control"] == "private, no-store"
    assert not (job/"targets").exists()


def test_recovery_continues_across_jobs(api, job, portal, caplog):
    client, base = api
    route = submit(client, base, EMPTY)
    good = job/"targets"/route.split("/")[-1]
    other = job.with_name("second")
    shutil.copytree(job, other)
    for directory in (job, other):
        path = directory/"targets"/good.name/"build.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text()), state="queued")))
        bad = directory/"targets"/("a"*32)
        bad.mkdir()
        (bad/"build.json").write_text("PrivateMalformed")
    portal.targets.recover(portal.BASE)
    for directory in (job, other):
        assert client.get(route.replace(job.name, directory.name)).json()["reason"] == "interrupted"
    assert "Skipping invalid target build" in caplog.text and "PrivateMalformed" not in caplog.text


@pytest.mark.parametrize("syntax", [pydicom.uid.DeflatedExplicitVRLittleEndian, pydicom.uid.JPEGBaseline8Bit])
def test_transfer_syntax_before_dataset(api, job, monkeypatch, syntax):
    client, base = api
    data = supplied(job, lambda ds: setattr(ds.file_meta, "TransferSyntaxUID", syntax))
    def unexpected(*args):
        pytest.fail("Dataset reader called for forbidden syntax")
    monkeypatch.setattr(service, "inspect_model", unexpected)
    result = upload(client, base, data)
    assert result.status_code == 400 and result.json()["detail"] == "unsupported_transfer_syntax"
    assert not (job/"targets").exists()


@pytest.mark.parametrize("syntax", [pydicom.uid.ImplicitVRLittleEndian, pydicom.uid.ExplicitVRLittleEndian])
def test_clipped_roi(api, job, syntax):
    client, base = api
    def clip(ds):
        ds.file_meta.TransferSyntaxUID = syntax
        for contour in ds.ROIContourSequence[0].ContourSequence:
            z = contour.ContourData[2]
            contour.ContourData = [-3,5,z, 10,5,z, 10,15,z, -3,15,z]
            contour.NumberOfContourPoints = 4
    data = supplied(job, clip)
    (job/"output/total_RTSTRUCT.dcm").unlink()
    response = upload(client, base, data)
    assert response.status_code == 202, response.text
    detail = wait(client, base+"/"+response.json()["id"])
    shape = detail["structures"][0]
    assert shape["partial"] and "seed" in shape["truncated_inputs"]
    assert "truncated_inputs" in shape["partial_causes"]


def test_empty_roi(api, job):
    client, base = api
    def move(ds):
        for contour in ds.ROIContourSequence[0].ContourSequence:
            pts = list(contour.ContourData)
            pts[::3] = [float(x)+100 for x in pts[::3]]
            contour.ContourData = pts
    response = upload(client, base, supplied(job, move))
    assert response.status_code == 400
    assert response.json()["detail"] == dict(reason="empty_roi", roi="sample")
    assert not (job/"targets").exists()
    path = job/"output/total_RTSTRUCT.dcm"
    ds = pydicom.dcmread(path)
    move(ds)
    ds.save_as(path)
    source = client.get(base+"/protocols").json()[1]["model_sources"][0]
    assert source["status"] == "not_eligible" and source["reason"] == "empty_roi"


@pytest.mark.parametrize("decimals", [2, 3, 4])
def test_rounded_contours(job, decimals):
    from target_engine.inputs import SuppliedContours
    angle = np.deg2rad(25)
    col = np.array([np.cos(angle), 0, np.sin(angle)])
    row = np.array([0.,1.,0.])
    for k, path in enumerate(sorted((job/"input").glob("slice-*.dcm"))):
        ds = pydicom.dcmread(path)
        ds.PixelSpacing = [1.5, .8]
        ds.ImageOrientationPatient = [*col, *row]
        ds.ImagePositionPatient = list(2*k*np.cross(col,row))
        ds.save_as(path)
    grid, affine = planning.retained(job)
    expected = np.zeros(grid.shape, bool)
    expected[3,4,0] = True
    expected[5:20,6:18,3] = True
    def draw(ds):
        contours = ds.ROIContourSequence[0]
        template = contours.ContourSequence[0]
        contours.ContourSequence = []
        for k, vertices in [(0, [(3,4)]), (3, [(5,6),(19,6),(19,17),(5,17)])]:
            image = grid.slices[k]
            item = deepcopy(template)
            item.ContourImageSequence[0].ReferencedSOPInstanceUID = image.SOPInstanceUID
            item.NumberOfContourPoints = len(vertices)
            item.ContourData = [round(float(v), decimals) for x,y in vertices
                                for v in np.asarray(image.ImagePositionPatient)+x*.8*col+y*1.5*row]
            contours.ContourSequence.append(item)
    actual = SuppliedContours(io.BytesIO(supplied(job, draw)), grid, affine).load("sample")
    np.testing.assert_array_equal(actual, expected)


def test_quotation_fields():
    data = {"nested": [dict(quote="text", border_clause="text", side_clause="text", clauses=["text"])]}
    assert planning.public(data, False) == {"nested":[{}]}
    assert planning.public(data, True) == data


@pytest.mark.parametrize("problem", ["nonplanar", "self_intersection", "unused"])
def test_requested_geometry(api, job, problem):
    client, base = api

    def change(ds):
        item = ds.ROIContourSequence[0].ContourSequence[0]
        if problem == "unused":
            ds.ROIContourSequence[1].ContourSequence[0].ContourGeometricType = "OPEN_PLANAR"
        elif problem == "nonplanar":
            item.ContourData[2] += 10
        else:
            z = item.ContourData[2]
            item.ContourData = [1,1,z, 8,8,z, 1,8,z, 8,1,z]
            item.NumberOfContourPoints = 4

    result = upload(client, base, supplied(job, change))
    if problem == "unused":
        assert result.status_code == 202
        assert wait(client, base+"/"+result.json()["id"])["state"] == "complete"
    else:
        assert result.status_code == 400 and result.json()["detail"] == "invalid_roi"


def test_inner_boundary_centres():
    from target_engine.contours import rasterize
    plane = np.zeros((10,10), bool)
    outer = np.array([[1.,1.],[1.,8.],[8.,8.],[8.,1.]])
    inner = np.array([[3.,3.],[3.,6.],[6.,6.],[6.,3.]])
    rasterize(plane, [outer, inner], False, (.8,1.5))
    expected = np.zeros_like(plane)
    expected[1:9,1:9] = True
    expected[4:6,4:6] = False
    np.testing.assert_array_equal(plane, expected)


def test_boundary_uses_referenced_plane_spacing(job):
    from target_engine.inputs import SuppliedContours
    grid, affine = planning.retained(job)
    grid.slices[0].PixelSpacing = [1., .8]
    grid.slices[1].PixelSpacing = [1., 1.5]

    def draw(ds):
        roi = ds.ROIContourSequence[0]
        template = roi.ContourSequence[0]
        roi.ContourSequence = []
        for image in grid.slices[:2]:
            item = deepcopy(template)
            item.ContourImageSequence[0].ReferencedSOPInstanceUID = image.SOPInstanceUID
            z = image.ImagePositionPatient[2]
            x = 5.008 * float(image.PixelSpacing[1])
            item.NumberOfContourPoints = 2
            item.ContourData = [x, 2.5, z, x, 8.5, z]
            roi.ContourSequence.append(item)

    mask = SuppliedContours(io.BytesIO(supplied(job, draw)), grid, affine).load("sample")
    assert mask[5, 3:9, 0].all() and not mask[:, :, 1].any()
