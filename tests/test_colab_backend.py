"""Sign-in, session, transfer and recovery of the Google Colab route, without a network and without Google."""
import json
import os
import stat
import sys
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pydicom
import pytest

pytest.importorskip("requests")
websocket = pytest.importorskip("websocket")

import colab_backend  # noqa: E402
import requests  # noqa: E402
from colab_backend import ColabAccount, ColabError, Machine, Session, release_stale, run_tasks  # noqa: E402
from colab_fakes import CONFIG, KEYS, Google, id_token, offline, reply  # noqa: E402
from test_dicom_deidentify import identified, secrets_of  # noqa: E402

ROOT = Path(__file__).parents[1]
CODE = "4/0Good-Code_x"
plays_linux = pytest.mark.skipif(sys.platform != "linux", reason="plays a Linux machine")


@pytest.fixture
def google(tmp_path, monkeypatch):
    folder = tmp_path / "vm"
    folder.mkdir()
    service = Google(folder)
    monkeypatch.setattr(colab_backend, "http_session", lambda: service)
    monkeypatch.setattr(colab_backend, "client_config", lambda: CONFIG)
    monkeypatch.setattr(websocket, "create_connection", service.connect)
    monkeypatch.setattr(colab_backend, "REMOTE", str(folder))
    monkeypatch.setattr(colab_backend, "POLL_SECONDS", 0.2)
    monkeypatch.setattr(colab_backend, "ASSIGN_WAITS", (0, 0))
    monkeypatch.setattr(colab_backend, "pause", quick_pause)
    monkeypatch.setattr(colab_backend, "active_sessions", set())
    yield service
    service.stop_machine()


def quick_pause(stop, seconds):
    if stop.wait(min(seconds, 0.05)):
        raise colab_backend.cancelled()


@pytest.fixture
def account(google, tmp_path):
    account = ColabAccount(tmp_path / "private")
    account.begin_sign_in()
    account.finish_sign_in(CODE)
    google.requests.clear()
    return account


def failure(function, *args, **options):
    """The error for the user. It must never show a secret, not even in a logged traceback."""
    import traceback
    with pytest.raises(ColabError) as caught:
        function(*args, **options)
    text = "".join(traceback.format_exception(caught.type, caught.value, caught.tb))
    assert not any(key in text for key in KEYS), text
    return caught.value


def records(account):
    return list((account.root / "sessions").glob("*"))


# Sign-in ------------------------------------------------------------------------------

def test_sign_in_keeps_only_a_private_refresh_token(google, tmp_path, caplog):
    caplog.set_level("DEBUG")
    account = ColabAccount(tmp_path / "private")
    assert account.status()["connected"] is False
    query = parse_qs(urlsplit(account.begin_sign_in()["url"]).query)
    assert query["redirect_uri"] == [colab_backend.REDIRECT] and query["token_usage"] == ["remote"]
    assert query["access_type"] == ["offline"] and query["code_challenge_method"] == ["S256"]
    assert query["scope"][0].split() == list(colab_backend.SCOPES)
    assert "cloud-platform" not in query["scope"][0] and "drive" not in query["scope"][0]
    status = account.finish_sign_in(f"  {CODE}\n")
    assert status == {"connected": True, "email": "me@example.org", "detail": "Signed in to Google Colab."}
    if os.name == "posix":
        assert stat.S_IMODE(account.token_file.stat().st_mode) == 0o600
        assert stat.S_IMODE(account.root.stat().st_mode) == 0o700
    assert set(json.loads(account.token_file.read_text())) == {"refresh_token", "email"}
    assert list(account.root.iterdir()) == [account.token_file]
    google.requests.clear()
    assert ColabAccount(account.root).status()["connected"] and not google.requests
    assert ColabAccount(account.root).usage()["balance"] == 12.5
    assert not any(key in caplog.text for key in KEYS)


def test_address_of_the_code_page_is_accepted(google, tmp_path):
    account = ColabAccount(tmp_path / "private")
    account.begin_sign_in()
    assert account.finish_sign_in(f"{colab_backend.REDIRECT}?state=x&code=4%2F0Good-Code_x&scope=a")["connected"]


def test_wrong_code_can_be_corrected(google, tmp_path):
    account = ColabAccount(tmp_path / "private")
    assert failure(account.finish_sign_in, CODE).code == "not_signed_in"
    account.begin_sign_in()
    error = failure(account.finish_sign_in, "4/0Wrong-or-expired")
    assert error.code == "not_signed_in" and "did not accept the code" in str(error)
    assert "4/0Wrong" not in str(error)
    assert failure(account.finish_sign_in, "two words <b>").code == "not_signed_in"
    assert not account.token_file.exists()
    assert account.finish_sign_in(CODE)["connected"]


def test_partial_consent_is_explained_and_revoked(google, tmp_path):
    google.scope = "openid https://www.googleapis.com/auth/userinfo.email"
    account = ColabAccount(tmp_path / "private")
    account.begin_sign_in()
    error = failure(account.finish_sign_in, CODE)
    assert error.code == "consent" and "Colab permission" in str(error)
    assert ("POST", "/revoke") in google.requests and not account.token_file.exists()


def test_sign_in_without_network(google, tmp_path):
    account = ColabAccount(tmp_path / "private")
    account.begin_sign_in()
    google.fail("POST", "/token", offline(), reply(503, "<html>busy"))
    assert failure(account.finish_sign_in, CODE).code == "network"
    assert failure(account.finish_sign_in, CODE).code == "network"
    assert account.finish_sign_in(CODE)["connected"]


def test_revoked_sign_in_asks_for_a_new_one(google, account):
    fresh = ColabAccount(account.root)
    google.fail("POST", "/token", offline(), reply(400, {"error": "invalid_grant", "error_description": "revoked"}))
    assert failure(fresh.token).code == "network" and fresh.status()["connected"]
    assert failure(fresh.token).code == "not_signed_in"
    assert fresh.status() == {"connected": False, "email": "me@example.org",
                              "detail": "Google ended this sign-in. Sign in to Google Colab again."}
    assert fresh.usage() is None


def test_access_token_is_renewed_before_it_ends_and_after_a_refusal(google, account):
    account.token()
    assert ("POST", "/token") not in google.requests
    account.access = (account.access[0], time.time() + 60)
    account.token()
    google.fail("GET", "/tun/m/assignments", reply(401))
    account.assignments()
    assert google.requests.count(("POST", "/token")) == 2
    google.fail("GET", "/tun/m/assignments", reply(401), reply(401))
    assert failure(account.assignments).code == "not_signed_in"


def test_sign_out_ends_sessions_then_revokes(google, account):
    session = Session.create(account, "T4")
    assert failure(account.sign_out).code == "busy" and account.status()["connected"]
    session.assign(threading.Event())
    colab_backend.active_sessions.clear()
    account.sign_out()
    assert not google.machines and ("POST", "/revoke") == google.requests[-1]
    assert not account.token_file.exists() and account.status()["connected"] is False
    account.begin_sign_in()
    account.finish_sign_in(CODE)
    google.fail("POST", "/revoke", offline())
    account.sign_out()
    assert not account.token_file.exists()


def test_unusual_token_files_are_a_missing_sign_in(tmp_path):
    account = ColabAccount(tmp_path / "private")
    for content in ("", "[]", "{", '{"refresh_token": ""}'):
        account.root.mkdir(exist_ok=True)
        account.token_file.write_text(content)
        assert account.status()["connected"] is False
    assert colab_backend.id_token_email(None) is None and colab_backend.id_token_email("a.b.c") is None
    assert colab_backend.id_token_email(id_token("x@y.z")) == "x@y.z"


# Session ------------------------------------------------------------------------------

@pytest.mark.parametrize("answers,code,text", [
    ([reply(200, {"outcome": 1})], "quota", "usage limit"),
    ([reply(200, {"outcome": 2})], "quota", "usage limit"),
    ([reply(200, {"outcome": 5})], "quota", "blocked"),
    ([reply(412)], "quota", "open sessions"),
    ([reply(400)], "no_gpu", "Choose T4"),
    ([reply(403)], "terms", "accept the terms"),
    ([reply(503)] * 3, "no_gpu", "no free T4 GPU"),
    ([offline(requests.ReadTimeout)] * 3, "network", "did not answer"),
])
def test_refused_machines_are_explained(google, account, answers, code, text):
    google.fail("POST", "/tun/m/assign", *answers)
    session = Session.create(account, "T4")
    error = failure(session.assign, threading.Event())
    assert error.code == code and text in str(error)
    session.close()
    assert not google.machines and not records(account)


def test_account_without_terms(google, account):
    google.fail("GET", "/tun/m/ccu-info", reply(403))
    google.fail("POST", "/tun/m/assign", *[reply(503)] * 3)
    error = failure(Session.create(account, "T4").assign, threading.Event())
    assert error.code == "terms" and colab_backend.COLAB in str(error)


def test_gpu_that_the_account_cannot_use(google, account):
    error = failure(Session.create(account, "H100").assign, threading.Event())
    assert error.code == "no_gpu" and "T4, L4" in str(error)
    assert ("POST", "/tun/m/assign") not in google.requests


def test_lost_answer_does_not_open_a_second_machine(google, account):
    session = Session.create(account, "T4")

    def assigned_but_lost():
        google.machines["m-first"] = session.request_id["nbh"]
        raise offline(requests.ReadTimeout)
    google.fail("POST", "/tun/m/assign", assigned_but_lost)
    assert session.assign(threading.Event())["endpoint"] == "m-first"
    assert list(google.machines) == ["m-first"]


def test_stale_sessions_are_released_and_foreign_ones_are_not(google, account):
    google.machines["m-notebook-of-the-user"] = "foreign"
    known, unknown = Session.create(account, "T4"), Session.create(account, "T4")
    known.assign(threading.Event())
    google.machines["m-unanswered"] = unknown.request_id["nbh"]  # The app ended before Google's answer.
    running = Session.create(account, "T4")
    running.assign(threading.Event())
    colab_backend.active_sessions.intersection_update({running.record["id"]})
    google.fail("GET", "/tun/m/assignments", offline())
    assert failure(release_stale, account).code == "network"
    assert release_stale(account) == 1
    assert set(google.machines) == {"m-notebook-of-the-user", running.record["endpoint"]}
    assert records(account) == [running.file]
    assert release_stale(account) == 0
    (account.root / "sessions/broken.json").write_text("{")
    assert release_stale(account) == 0 and records(account) == [running.file]


def test_failed_release_leaves_a_record(google, account, monkeypatch):
    monkeypatch.setattr(colab_backend.time, "sleep", lambda seconds: None)
    session = Session.create(account, "T4")
    session.assign(threading.Event())
    google.fail("POST", "/tun/m/unassign", *[reply(500)] * 3)
    session.close()
    assert len(records(account)) == 1 and google.machines
    assert release_stale(account) == 1 and not google.machines and not records(account)


# Connection ---------------------------------------------------------------------------

@pytest.fixture
def machine(google, account):
    session = Session.create(account, "T4")
    machine = Machine(session, threading.Event())
    machine.connect(session.assign(machine.stop)["runtimeProxyInfo"])
    return machine


def test_connection_is_rebuilt_after_every_kind_of_loss(google, machine):
    folder = Path(colab_backend.REMOTE) / "rtseg-x"
    folder.mkdir()
    (folder / "worker.py").write_text("def echo(root, value): return {'value': value}")
    seen = []
    machine.offline = lambda: seen.append(1)
    google.socket_faults = [None, websocket.WebSocketConnectionClosedException("lost"), ConnectionResetError(), OSError()]
    google.fail("GET", "/api/kernels", None, reply(404), offline())
    assert [machine.persistent(machine.call, str(folder), "echo", index)["value"] for index in range(3)] == [0, 1, 2]
    assert seen and len(google.kernels) == 1, "the same kernel is used again"


def test_expired_proxy_token_is_replaced(google, machine):
    machine.expires = time.time() + 10
    google.requests.clear()
    machine.make_folder(str(google.folder / "new"))
    assert google.requests[0] == ("GET", "/tun/m/assignments") and machine.expires > time.time() + 3000


def test_reclaimed_machine_ends_the_wait(google, machine):
    google.machines.clear()
    google.fail("GET", "/api/kernels", reply(404))
    error = failure(machine.persistent, machine.call, "/x", "status")
    assert error.code == "session_lost" and "Retry the job" in str(error)


def test_waiting_has_a_limit_that_sleep_does_not_use_up(google, machine, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(colab_backend.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(colab_backend, "pause", lambda stop, seconds: None)
    calls = []

    def dead_line():
        calls.append(1)
        clock[0] += 8 * 3600 if len(calls) == 1 else 1  # The first attempt spans a night.
        raise ColabError("network", "no answer")
    assert failure(machine.persistent, dead_line).code == "network"
    assert 50 < len(calls) < 70
    calls.clear()

    def refused():
        calls.append(1)
        raise ColabError("network", "HTTP 500", answered=True)
    failure(machine.persistent, refused)
    assert len(calls) == colab_backend.ATTEMPTS


def test_damaged_download_is_repeated(google, machine):
    import hashlib
    path = google.folder / "file"
    path.write_bytes(b"content")
    google.fail("GET", f"/files{path}", reply(200, content=b"c0ntent"), reply(200, content=b"con"))
    assert machine.get(str(path), 7, hashlib.sha256(b"content").hexdigest()) == b"content"


# Whole jobs ---------------------------------------------------------------------------

@pytest.fixture
def models(tmp_path, google, monkeypatch):
    """A stand-in for the packages that Colab installs: three quick models with known outcomes.

    The installation ends after the app has asked once how it goes, so the app always sees it.
    """
    call = colab_backend.Machine.call

    def noted(machine, folder, function, *args):
        answer = call(machine, folder, function, *args)
        if function == "status":
            (tmp_path / "polled").touch()
        return answer
    monkeypatch.setattr(colab_backend.Machine, "call", noted)
    site, programs = tmp_path / "site", tmp_path / "programs"
    for folder in (site / "torch", site / "torch-9.9.dist-info", site / "totalsegmentator", programs):
        folder.mkdir(parents=True)
    (site / "torch/__init__.py").write_text(
        "__version__ = '9.9'\nclass cuda:\n    is_available = staticmethod(lambda: True)\n")
    (site / "torch-9.9.dist-info/METADATA").write_text("Metadata-Version: 2.1\nName: torch\nVersion: 9.9\n")
    (site / "totalsegmentator/__init__.py").write_text("")
    (site / "totalsegmentator/map_to_binary.py").write_text(
        "class_map = {'total': {1: 'liver', 2: 'spleen', 3: 'absent organ'}, 'teeth': {1: 'tooth'}, 'body': {1: 'body'}}\n")
    (programs / "uv").write_text(f"#!/bin/sh\necho \"$@\" >> {tmp_path}/installed\n"
                                 f"for i in $(seq 300); do [ -e {tmp_path}/polled ] && exit 0; sleep 0.1; done\n")
    (programs / "TotalSegmentator").write_text(f"#!{sys.executable}\n" + """
import json, os, sys
import nibabel as nib, numpy as np
option = lambda name: sys.argv[sys.argv.index(name) + 1]
task, home = option('--task'), os.environ.get('TOTALSEG_HOME_DIR')
if home:
    config = json.load(open(home + '/config.json'))
    assert config['send_usage_stats'] is False and config['statistics_disclaimer_shown'] is True
if task == 'body':
    raise SystemExit('RuntimeError: the model broke')
image = nib.load(option('-i')); data = np.asarray(image.dataobj)
labels = np.zeros(data.shape, np.uint8)
if task == 'total':
    labels[data > 200] = 1
    labels[data < -500] = 2
print('Predicting...', flush=True)
nib.save(nib.Nifti1Image(labels, image.affine), option('-o'))
""")
    for program in programs.iterdir():
        program.chmod(0o755)
    environment = {**os.environ, "PATH": f"{programs}:{os.environ['PATH']}",
                   "PYTHONPATH": str(site), "RTSEG_APP_ROOT": str(ROOT)}
    google.environment = environment
    return environment


@pytest.fixture
def job(synthetic_ct, tmp_path):
    """A body part with two organs, stored under names whose order is not the acquisition order."""
    identified(synthetic_ct)
    y, x = np.mgrid[:32, :32]
    for index, path in enumerate(sorted(synthetic_ct.iterdir())):
        ds = pydicom.dcmread(path)
        plane = np.full((32, 32), 1000, np.int16)
        plane[(x - 10) ** 2 + (y - 12) ** 2 < 30 + index] = 1400
        plane[(x - 23) ** 2 + (y - 20) ** 2 < 12] = 100
        ds.PixelData = plane.tobytes()
        ds.save_as(synthetic_ct / f"IMG{(index * 7) % 12:02d}")
        path.unlink()
    job = tmp_path / "20261224-KOWALSKI"
    job.mkdir()
    synthetic_ct.rename(job / "input")
    (job / "job.json").write_text(json.dumps({"models": ["total"], "patient": "KOWALSKI", "note": "PRIVATE-NOTE"}))
    return job


def comparable(path):
    """Everything in a structure set except what differs between two runs on one computer."""
    ds = pydicom.dcmread(path)
    for name in ("SOPInstanceUID", "SeriesInstanceUID", "InstanceCreationDate", "InstanceCreationTime",
                 "StructureSetDate", "StructureSetTime"):
        assert ds[name].value
        del ds[name]
    del ds.file_meta.MediaStorageSOPInstanceUID, ds.file_meta.FileMetaInformationGroupLength  # The length of the UID varies.
    return ds.to_json_dict(), ds.file_meta.to_json_dict()


@pytest.fixture
def portal_module(portal, monkeypatch):
    monkeypatch.setitem(sys.modules, "app", portal)
    return portal


@plays_linux
def test_colab_result_equals_a_local_run(google, account, models, job, tmp_path, portal_module, monkeypatch, caplog):
    import subprocess
    caplog.set_level("DEBUG")
    monkeypatch.setattr(colab_backend, "PART_BYTES", 4096)
    local = tmp_path / "local"
    (local / "output").mkdir(parents=True)
    (local / "input").symlink_to(job / "input")
    subprocess.run([sys.executable, str(ROOT / "run_task.py"), str(local), "total"], env=models, check=True, capture_output=True)

    # One upload part is damaged, one gets lost, the connection drops twice, and Google's proxy stumbles.
    original = google.machine
    damaged = []

    def machine(method, path, value):
        answer = original(method, path, value)
        if method == "PUT" and path.endswith(("part-00001", "part-00002")) and path not in damaged:
            damaged.append(path)
            target = Path(path.removeprefix("/api/contents"))
            target.write_bytes(b"\0" + target.read_bytes()[1:]) if path.endswith("1") else target.unlink()
        return answer
    monkeypatch.setattr(google, "machine", machine)
    lost = websocket.WebSocketConnectionClosedException("lost")
    google.socket_faults = [None, None, None, lost, None, lost, lost, lost]
    reports, results = [], []
    run_tasks(job, ["total", "teeth", "body"], account=account, app_root=ROOT, gpu="T4", stop=threading.Event(),
              report=lambda detail, progress=None, **fields: reports.append((detail, progress, fields)),
              on_result=lambda *result: results.append(result))

    assert len(damaged) == 2
    assert [result[:2] for result in results] == [("total", "done"), ("teeth", "empty"), ("body", "failed")]
    assert "the model broke" in results[2][2]
    assert sorted(path.name for path in (job / "output").iterdir()) == ["total_RTSTRUCT.dcm", "total_RTSTRUCT.dcm.orientation.json"]
    for name in ("total_RTSTRUCT.dcm.orientation.json",):
        assert (job / "output" / name).read_text() == (local / "output" / name).read_text()
    assert comparable(job / "output/total_RTSTRUCT.dcm") == comparable(local / "output/total_RTSTRUCT.dcm")
    restored = pydicom.dcmread(job / "output/total_RTSTRUCT.dcm")
    assert restored.PatientID == "MRN-4711" and restored.StructureSetName == "RTSEG: total"

    # Nothing that identifies the patient, the job or this computer was sent, in any request body.
    import io
    sent = b"\n".join(name.encode() + content for name, content in google.uploaded)
    archive = b"".join(content for _, content in sorted(dict(google.uploaded).items()) if _.startswith("part-"))
    with zipfile.ZipFile(io.BytesIO(archive)) as contents:
        assert json.loads(contents.read("job/job.json")) == {"models": ["total", "teeth", "body"]}
        assert all(info.date_time == (1980, 1, 1, 0, 0, 0) and not info.comment and not info.extra for info in contents.infolist())
        images = [name for name in contents.namelist() if name.startswith("job/")]
        assert len(images) == 13
        opened = b"\n".join(contents.read(name) for name in images) + "\n".join(contents.namelist()).encode()
    for secret in (*secrets_of(job / "input"), b"IMG0", job.name.encode(), str(tmp_path).encode(), b"me@example.org",
                   *(key.encode() for key in KEYS)):
        assert secret not in sent and secret not in archive and secret not in opened, secret

    # The logs are complete, the machine is gone and nothing private stays behind.
    omitted, absent = portal_module.conversion_notes(job)
    assert absent == ["teeth: not present in the prediction: tooth.", "total: not present in the prediction: absent organ."]
    assert not google.machines and not records(account) and not list(job.glob(".colab-*"))
    installed = (tmp_path / "installed").read_text()
    assert "requirements-worker.txt" in installed and "colab-torch.txt" in installed
    details = [detail for detail, _, _ in reports]
    assert details[0] == "Removing the patient identity from the images"
    assert "Starting a T4 GPU on Google Colab" in details and "Installing TotalSegmentator on the Colab machine" in details
    assert {fields.get("status") for _, _, fields in reports} <= {"transferring", "processing", "retrieving", None}
    transfers = [fields for _, _, fields in reports if fields.get("transferred_bytes")]
    assert max(item["transferred_bytes"] for item in transfers) == len(archive)
    assert any(fields.get("current_task") == "total" and fields.get("stage_key") for _, _, fields in reports)
    assert not any(key in caplog.text for key in KEYS)


def run(account, job, stop=None, report=lambda *a, **k: None, results=None, tasks=("total",), **options):
    run_tasks(job, list(tasks), account=account, app_root=ROOT, report=report, stop=stop or threading.Event(),
              on_result=lambda *result: (results if results is not None else []).append(result), **options)


@plays_linux
def test_cancelling_during_the_work_releases_the_machine(google, account, models, job):
    stop, moment = threading.Event(), []

    def report(detail, progress=None, **fields):
        if "Installing" in detail and not moment:
            moment.append(time.monotonic())
            stop.set()
    assert failure(run, account, job, stop, report).code == "cancelled"
    assert time.monotonic() - moment[0] < 5
    assert not google.machines and not records(account) and not list(job.glob(".colab-*"))


def test_a_model_shows_as_running_only_when_the_results_before_it_are_here(job, tmp_path, monkeypatch):
    running = {"status": "running", "progress": {"stage": "running model inference", "stage_key": "inference", "stage_started": 0}}
    done, rest = {"status": "done", "files": []}, {"text": "last lines", "offset": 10}
    answers = [{"state": {"phase": "running", "tasks": {"total": done, "body": running}}, "logs": {"total": rest}},
               {"state": {"phase": "running", "tasks": {"total": done, "body": running}}},
               {"state": {"phase": "finished", "tasks": {"total": done, "body": done}}}]
    machine = Machine(None, threading.Event())
    machine.keep_alive, machine.persistent = lambda: None, lambda function, *args: function(*args)
    machine.call = lambda *_: {"now": 0, "alive": True, **answers.pop(0)}
    monkeypatch.setattr(colab_backend, "fetch_results", lambda *_: None)
    seen = []
    colab_backend.follow(machine, "", job, ["total", "body"], SimpleNamespace(restore_text=str), tmp_path,
                         lambda detail, progress=None, **fields: seen.append((fields.get("current_task"), fields["status"])),
                         lambda task, outcome, message: seen.append((task, outcome)))
    assert seen == [("total", "retrieving"), ("total", "done"), ("body", "processing"), ("body", "retrieving"), ("body", "done")]


def test_cancelling_does_not_wait_for_google_to_find_a_machine(google, account, job):
    stop, answer, asked = threading.Event(), threading.Event(), threading.Event()

    def slow():
        asked.set()
        answer.wait(20)
    google.fail("POST", "/tun/m/assign", slow)
    threading.Thread(target=lambda: (asked.wait(20), stop.set()), daemon=True).start()
    started = time.monotonic()
    assert failure(run, account, job, stop).code == "cancelled"
    assert time.monotonic() - started < 5
    assert len(records(account)) == 1 and release_stale(account) == 0, "the open request still owns the record"
    answer.set()
    deadline = time.monotonic() + 10
    while colab_backend.active_sessions and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not google.machines and not records(account) and not colab_backend.active_sessions
    assert ("POST", "/tun/m/assign") in google.requests


def test_cancelling_during_the_upload(google, account, job):
    stop, hold = threading.Event(), threading.Event()
    google.fail("PUT", "*", None, None, None, stop.set, lambda: hold.wait(20) and None)
    try:
        assert failure(run, account, job, stop).code == "cancelled"
        assert not google.machines
    finally:
        hold.set()


@pytest.mark.parametrize("name,wrong", [
    ("../../job.json", {}), ("total_RTSTRUCT.dcm.exe", {}), ("body_RTSTRUCT.dcm", {}),
    ("total_RTSTRUCT.dcm", {"sha256": "0" * 64}), ("total_RTSTRUCT.dcm", {"size": 3}),
    ("total_RTSTRUCT.dcm", {"size": 10 ** 15}), ("total_RTSTRUCT.dcm", {"size": 0}), ("total_RTSTRUCT.dcm", {})])
def test_unexpected_result_files_are_not_published(google, machine, tmp_path, name, wrong):
    """Even a well-formed file is refused when it is no structure set of the images that were sent."""
    import gzip
    import hashlib
    from dicom_deidentify import SeriesIdentity
    job, workspace = tmp_path / "job", tmp_path / "workspace"
    job.mkdir(), workspace.mkdir()
    content, packed = b"content", gzip.compress(b"content")
    folder = google.folder / "rtseg-x"
    (folder / "out").mkdir(parents=True)
    (folder / "out/total-0-00000").write_bytes(packed)
    entry = {"name": name, "size": len(content), "sha256": hashlib.sha256(content).hexdigest(),
             "parts": [{"size": len(packed), "sha256": hashlib.sha256(packed).hexdigest()}], **wrong}
    with pytest.raises((ColabError, pydicom.errors.InvalidDicomError)):
        colab_backend.fetch_results(machine, str(folder), job, "total", [entry], SeriesIdentity(), workspace)
    assert not list(job.rglob("*"))


@plays_linux
def test_one_unusable_result_does_not_stop_the_other_tasks(google, account, models, job, portal_module, monkeypatch):
    from dicom_deidentify import DeidentificationError, SeriesIdentity
    original, seen = SeriesIdentity.restore_rtstruct, []

    def restore(self, source, target):
        seen.append(1)
        if len(seen) == 1:
            raise DeidentificationError("The structure set refers to no image.")
        return original(self, source, target)
    monkeypatch.setattr(SeriesIdentity, "restore_rtstruct", restore)
    results = []
    run(account, job, results=results, tasks=("total", "teeth"))
    assert [result[:2] for result in results] == [("total", "failed"), ("teeth", "empty")]
    assert "refers to no image" in results[0][2] and not list(job.rglob("*RTSTRUCT.dcm*"))


@plays_linux
@pytest.mark.parametrize("version,available", [("9.9", False), ("1.0", True)])
def test_a_machine_without_its_gpu_or_its_torch_ends_the_session(google, account, models, job, version, available):
    Path(models["PYTHONPATH"], "torch/__init__.py").write_text(
        f"__version__ = '{version}'\nclass cuda:\n    is_available = staticmethod(lambda: {available})\n")
    error = failure(run, account, job)
    assert error.code == "no_gpu" and f"cannot use a GPU on this machine. {version} {available}" in str(error)
    assert not google.machines and not records(account)


@plays_linux
def test_a_vanished_worker_is_reported(google, account, models, job):
    def report(detail, progress=None, **fields):
        if "Installing" in detail:
            google.stop_machine()
    error = failure(run, account, job, None, report)
    assert error.code == "worker" and "stopped unexpectedly" in str(error)


def test_images_that_cannot_be_sent_cost_nothing(google, account, job):
    path = next((job / "input").iterdir())
    ds = pydicom.dcmread(path)
    ds.BurnedInAnnotation = "YES"
    ds.save_as(path)
    error = failure(run, account, job)
    assert error.code == "input" and "No image was sent" in str(error)
    assert not google.requests
    assert failure(run, account, job, tasks=("total", "face")).code == "input"
    assert failure(run, account, job, gpu="V100").code == "no_gpu"


def test_offered_tasks_are_known_and_need_no_licence():
    """The names come from TotalSegmentator's class_map, commercial_models and map_tasks_config."""
    licensed = {"heartchambers_highres", "appendicular_bones", "appendicular_bones_mr", "tissue_types", "tissue_types_mr",
                "tissue_4_types", "face", "face_mr", "brain_structures", "thigh_shoulder_muscles",
                "thigh_shoulder_muscles_mr", "coronary_arteries", "coronary_arteries_LEGACY", "aortic_sinuses",
                "renal_arteries", "aorta_annulus", "aortic_dissection", "pulmonary_artery_landmarks"}
    assert not colab_backend.supported_tasks() & licensed
    assert {"total", "total_mr", "body"} <= colab_backend.supported_tasks()
