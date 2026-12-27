"""CPU coverage for the upload contracts named in deployment validation notes."""
import errno
import json
from pathlib import Path
import pytest
import time

from fastapi.testclient import TestClient


def test_resume_offsets_limits_and_path_sanitization(portal, monkeypatch):
    client = TestClient(portal.app)
    created = client.post("/api/v1/upload-sessions").json()
    assert created["max_request_bytes"] == 32 * 1024**2
    sid = created["session_id"]
    url = f"/api/v1/upload-sessions/{sid}/files/0"
    params = {"name": "../../CT.dcm", "offset": 0, "size": 6}
    assert client.put(url, params=params, content=b"abc").json()["received"] == 3
    conflict = client.put(url, params=params, content=b"abc")
    assert conflict.status_code == 409
    assert conflict.json()["expected_offset"] == 3
    params["offset"] = 3
    assert client.put(url, params=params, content=b"def").json()["complete"]
    assert (portal.BASE / sid / "files/0").read_bytes() == b"abcdef"
    record = json.loads((portal.BASE / sid / "session.json").read_text())
    assert record["files"]["0"]["name"] == "CT.dcm"
    assert record["received_bytes"] == 6
    monkeypatch.setattr(portal, "MAX_REQUEST_BYTES", 2)
    params.update(offset=0, size=3)
    assert client.put(url.replace("/0", "/1"), params=params, content=b"abc").status_code == 413


def test_completed_synthetic_upload_assesses_once(portal, synthetic_ct):
    client = TestClient(portal.app)
    sid = client.post("/api/v1/upload-sessions").json()["session_id"]
    for index, path in enumerate(sorted(synthetic_ct.iterdir())):
        payload = path.read_bytes()
        response = client.put(f"/api/v1/upload-sessions/{sid}/files/{index}",
                              params={"name": path.name, "offset": 0, "size": len(payload)}, content=payload)
        assert response.status_code == 200
    assess = f"/api/v1/upload-sessions/{sid}/assess"
    assert client.post(assess).status_code == 202
    assert client.post(assess).status_code == 202
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = client.get(f"/api/v1/upload-sessions/{sid}").json()
        if status["status"] != "assessing":
            break
        time.sleep(.01)
    assert status["status"] == "ready", status
    assert status["result"]["series"][0]["slices"] == 12
    assert len(list(portal.BASE.glob("upload-*"))) == 1


def test_incomplete_session_cannot_finalize(portal):
    client = TestClient(portal.app)
    sid = client.post("/api/v1/upload-sessions").json()["session_id"]
    assert client.post(f"/api/v1/upload-sessions/{sid}/assess").status_code == 409


def test_report_session_cbct_rejected_after_staging(portal, synthetic_ct, monkeypatch):
    import pydicom
    from types import SimpleNamespace
    from nv_reason_ct_report import TASK
    source = next(synthetic_ct.iterdir())
    ds=pydicom.dcmread(source); ds.ManufacturerModelName='Patient Verification'; ds.save_as(source,enforce_file_format=True)
    monkeypatch.setattr(portal, 'tasks', lambda: {'tasks':[{'name':TASK,'enabled':True}]})
    monkeypatch.setattr(portal.threading, 'Thread', lambda target,args,**kw: SimpleNamespace(start=lambda: target(*args)))
    monkeypatch.setattr(portal, 'process', lambda *args: pytest.fail('CBCT reached inference'))
    client=TestClient(portal.app)
    sid=client.post('/api/v1/upload-sessions').json()['session_id']; payload=source.read_bytes()
    assert client.put(f'/api/v1/upload-sessions/{sid}/files/0',params={'name':'slice.dcm','offset':0,'size':len(payload)},content=payload).status_code == 200
    response=client.post(f'/api/v1/upload-sessions/{sid}/jobs',data={'models':TASK})
    assert response.status_code == 202
    job=client.get('/api/v1/jobs/'+response.json()['id']).json()
    assert job['status'] == 'failed' and 'CBCT' in job['error']


def batch(*files):
    head = json.dumps([{"index": i, "name": name, "size": len(content)} for i, name, content in files])
    return head.encode() + b"\n" + b"".join(content for *_, content in files)


def test_small_files_travel_together_with_one_record_per_request(portal, synthetic_ct, monkeypatch):
    # Each file used to cost six slow file operations on a network drive: 6 minutes for 179 images.
    client = TestClient(portal.app)
    created = client.post("/api/v1/upload-sessions").json()
    files = [(i, path.name, path.read_bytes()) for i, path in enumerate(sorted(synthetic_ct.iterdir()))]
    assert created["max_batch_files"] >= len(files)
    url = f"/api/v1/upload-sessions/{created['session_id']}"
    opened, saved = [], []
    read_text, save_session = portal.read_text, portal.save_session
    monkeypatch.setattr(portal, "read_text", lambda path: opened.append(path) or read_text(path))
    monkeypatch.setattr(portal, "save_session", lambda *args: saved.append(args) or save_session(*args))
    total = sum(len(content) for *_, content in files)
    for _ in range(2):  # A lost reply: the same request again changes nothing.
        reply = client.put(url + "/files", content=batch(*files))
        assert reply.json() == {"files": len(files), "received_bytes": total}
    assert len(saved) == 4 and not opened  # The second request records also that it replaces files, and that all are in place.
    session = portal.BASE / created["session_id"]
    assert {p.name: p.read_bytes() for p in (session / "files").iterdir()} == {str(i): c for i, _, c in files}
    assert sorted(p.name for p in session.iterdir()) == ["files", "session.json"]
    assert client.post(url + "/assess").status_code == 202
    deadline = time.monotonic() + 5
    while (state := client.get(url).json())["status"] == "assessing" and time.monotonic() < deadline: time.sleep(.01)
    assert state["result"]["series"][0]["slices"] == len(files)


def test_an_interrupted_second_batch_leaves_no_mixture(portal, monkeypatch):
    client = TestClient(portal.app, raise_server_exceptions=False)
    sid = client.post("/api/v1/upload-sessions").json()["session_id"]
    url = f"/api/v1/upload-sessions/{sid}"
    assert client.put(url + "/files", content=batch((0, "a.dcm", b"old"), (1, "b.dcm", b"old"))).status_code == 200
    replace_file, moved = portal.replace_file, []
    def interrupted(source, target):
        if target.parent.name == "files": moved.append(target)
        if len(moved) == 2: raise OSError("Synthetic interruption")
        replace_file(source, target)
    with monkeypatch.context() as patch:
        patch.setattr(portal, "replace_file", interrupted)
        assert client.put(url + "/files", content=batch((0, "a.dcm", b"new"), (1, "b.dcm", b"new"))).status_code == 500
    assert client.post(url + "/assess").status_code == 409
    assert client.put(url + "/files", content=batch((0, "a.dcm", b"new"), (1, "b.dcm", b"new"))).status_code == 200
    assert {p.read_bytes() for p in (portal.BASE / sid / "files").iterdir()} == {b"new"}

    # Interrupted before the new content is on the disk.
    with monkeypatch.context() as patch:
        def full(*args): raise OSError(errno.ENOSPC, "Synthetic full disk")
        patch.setattr(portal, "incoming_files", full)
        assert client.put(url + "/files", content=batch((0, "a.dcm", b"2nd"), (1, "b.dcm", b"2nd"))).status_code == 507
    assert client.post(url + "/assess").status_code == 409
    assert client.put(f"{url}/files/0", params={"name": "a.dcm", "offset": 0, "size": 3}, content=b"2nd").status_code == 200
    assert client.post(url + "/assess").status_code == 409  # The second file is still the earlier one.

    # Interrupted while the earlier files are removed. The client goes on in slices and must not find an earlier file.
    unlink, removed = Path.unlink, []
    def stop_removing(path, **kwargs):
        if path.parent.name == "files": removed.append(path)
        if len(removed) == 2: raise OSError("Synthetic interruption")
        unlink(path, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", stop_removing)
        assert client.put(url + "/files", content=batch((0, "a.dcm", b"3rd"), (1, "b.dcm", b"3rd"))).status_code == 500
    for index, name in enumerate(("a.dcm", "b.dcm")):
        assert client.post(url + "/assess").status_code == 409
        for offset, part in ((0, b"3"), (1, b"rd")):
            sent = client.put(f"{url}/files/{index}", params={"name": name, "offset": offset, "size": 3}, content=part)
            assert sent.status_code == 200, sent.text
    assert {p.read_bytes() for p in (portal.BASE / sid / "files").iterdir()} == {b"3rd"}
    assert client.get(url).json()["received_bytes"] == 6


def test_a_batch_keeps_the_checks_of_single_files(portal, monkeypatch):
    client = TestClient(portal.app)
    sid = client.post("/api/v1/upload-sessions").json()["session_id"]
    url, session = f"/api/v1/upload-sessions/{sid}", portal.BASE / sid
    send = lambda content, url=url: client.put(url + "/files", content=content)
    record = lambda: json.loads((session / "session.json").read_text())
    good = batch((0, "a.dcm", b"abc"), (1, "b.dcm", b""))
    for wrong in (b"", b"[]\n", b"{}\n", good + b"x", good[:-1], batch((0, "a", b"a"), (0, "b", b"b")), b'[{"index":-1,"name":"a","size":0}]\n',
                  b'[{"index":true,"name":"a","size":0}]\n', b'[{"index":1,"name":7,"size":0}]\n', b'[{"index":1,"size":0}]\n'):
        assert send(wrong).status_code == 400, wrong
    assert send(batch(*[(i, "a", b"") for i in range(portal.MAX_BATCH_FILES + 1)])).status_code == 400
    assert send(good, "/api/v1/upload-sessions/session-20990101-000000-00").status_code == 404
    assert record()["files"] == {} and not list((session / "files").iterdir())
    assert send(batch((0, "../../a.dcm", b"abc"), (1, "..", b""))).status_code == 200
    assert [item["name"] for item in record()["files"].values()] == ["a.dcm", "upload"]
    assert send(batch((0, "other.dcm", b"abc"))).status_code == 400
    assert send(batch((0, "a.dcm", b"abcd"))).status_code == 400
    with monkeypatch.context() as patch:
        patch.setattr(portal, "MAX_BYTES", 5)
        assert send(batch((0, "a.dcm", b"abc"), (2, "c.dcm", b"abc"))).status_code == 413
        patch.setattr(portal, "MAX_REQUEST_BYTES", 10)
        assert send(batch((2, "c.dcm", b"abc"))).status_code == 413
    assert record()["received_bytes"] == 3 and len(record()["files"]) == 2
    assert not any("replacing" in item for item in record()["files"].values())
    # A large file in slices and a batch can share a session.
    for offset, part in ((0, b"de"), (2, b"fg")):
        assert client.put(url + "/files/2", params={"name": "c.zip", "offset": offset, "size": 4}, content=part).status_code == 200
    assert record()["received_bytes"] == 7
    client.post(url + "/assess")
    assert send(good).status_code == 409
    assert not list(session.glob("incoming-*"))


def test_an_interrupted_commit_is_repaired_by_sending_the_files_again(portal, monkeypatch):
    client = TestClient(portal.app, raise_server_exceptions=False)
    sid = client.post("/api/v1/upload-sessions").json()["session_id"]
    url, session = f"/api/v1/upload-sessions/{sid}", portal.BASE / sid
    files = batch((0, "a.dcm", b"abc"), (1, "b.dcm", b"de"))
    replace = portal.replace_file
    def stop(source, target):
        if target.name == "1": raise RuntimeError("stopped")
        replace(source, target)
    with monkeypatch.context() as patch:
        patch.setattr(portal, "replace_file", stop)
        assert client.put(url + "/files", content=files).status_code == 500
    assert client.post(url + "/assess").status_code == 409  # b.dcm is missing, and the portal knows it.
    assert client.put(url + "/files", content=files).json()["received_bytes"] == 5
    assert (session / "files/1").read_bytes() == b"de"


def test_a_session_changed_by_another_process_is_read_again(portal):
    client = TestClient(portal.app)
    sid = client.post("/api/v1/upload-sessions").json()["session_id"]
    assert client.get(f"/api/v1/upload-sessions/{sid}").json()["status"] == "receiving"
    session = portal.BASE / sid
    data = json.loads((session / "session.json").read_text())
    (session / "other").write_text(json.dumps({**data, "status": "failed", "error": "elsewhere"}))
    (session / "other").replace(session / "session.json")
    assert client.get(f"/api/v1/upload-sessions/{sid}").json()["error"] == "elsewhere"


def test_a_zip_in_a_batch_is_unpacked_and_damaged_images_are_reported(portal, synthetic_ct):
    import io, zipfile
    paths = sorted(synthetic_ct.iterdir())
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as archive:
        for path in paths[:6]: archive.write(path, path.name)
    client = TestClient(portal.app)
    url = "/api/v1/upload-sessions/" + client.post("/api/v1/upload-sessions").json()["session_id"]
    files = [(0, "study.zip", packed.getvalue()), *((i, p.name, p.read_bytes()) for i, p in enumerate(paths[6:], 1)),
             (20, "notes.txt", b"no image")]
    assert client.put(url + "/files", content=batch(*files)).status_code == 200
    client.post(url + "/assess")
    deadline = time.monotonic() + 5
    while (state := client.get(url).json())["status"] == "assessing" and time.monotonic() < deadline: time.sleep(.01)
    assert state["result"]["series"][0]["slices"] == 12 and state["result"]["ignored"] == 1
