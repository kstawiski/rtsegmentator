"""The desktop app with the real Google Colab route. Google and its virtual machine are played by this computer."""
import importlib.util
import json
import sys
import threading
import time
import zipfile
from pathlib import Path

import pydicom
import pytest

for name in ("requests", "websocket", "local_runtime", "colab_backend"):
    pytest.importorskip(name)

from fastapi.testclient import TestClient  # noqa: E402

from test_colab_backend import CODE, google, job, models  # noqa: E402,F401

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="plays a Linux machine")


@pytest.fixture
def portal(tmp_path, monkeypatch, google, models):  # noqa: F811
    for name, value in {"WORKER_MODE": "desktop", "PORTAL_DATA": tmp_path / "jobs", "PORTAL_CONFIG_DIR": tmp_path / "config",
                        "RTSEG_APP_ROOT": ROOT}.items():
        monkeypatch.setenv(name, str(value))
    spec = importlib.util.spec_from_file_location("app", ROOT / "app.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "app", module)
    spec.loader.exec_module(module)
    return module


def post(client, path, **body):
    response = client.post("/api/v1" + path, json=body)
    assert response.status_code < 300, response.text
    return response.json()


def connect(client):
    post(client, "/compute/colab/consent", accepted=True, version=1)
    assert post(client, "/compute/colab/sign-in")["url"].startswith("https://accounts.google.com/")
    assert client.post("/api/v1/compute/colab/sign-in/complete", json={"code": "4/0Wrong-or-expired"}).status_code == 400
    post(client, "/compute/colab/sign-in")
    state = post(client, "/compute/colab/sign-in/complete", code=CODE)
    assert state["account"]["email"] == "me@example.org" and "token" not in json.dumps(state)
    assert state["effective"]["backend"] == "colab"


def submit(client, folder, *names):
    files = [("files", (path.name, path.read_bytes())) for path in sorted(folder.iterdir())]
    response = client.post("/api/v1/jobs", data={"models": names}, files=files)
    assert response.status_code == 202, response.text
    return response.json()["id"]


def wait(client, jid, done, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        record = client.get("/api/v1/jobs/" + jid).json()
        if done(record): return record
        time.sleep(.02)
    raise AssertionError(record)


def ended(record):
    return record["status"] in {"complete", "failed", "cancelled"}


def test_job_runs_on_colab_and_a_retry_runs_only_what_failed(portal, google, job, tmp_path):  # noqa: F811
    client = TestClient(portal.app)
    connect(client)
    jid = submit(client, job / "input", "total", "teeth", "body")
    failed = wait(client, jid, ended)
    assert failed["status"] == "failed" and "body failed on Google Colab" in failed["error"] and "the model broke" in failed["error"]
    assert failed["completed_models"] == ["total", "teeth"] and failed["empty_models"] == ["teeth"]
    assert failed["task_timings"]["total"]["status"] == "done" and failed["task_timings"]["body"]["status"] == "failed"
    assert not google.machines and "KOWALSKI" not in repr(google.uploaded)

    program = tmp_path / "programs/TotalSegmentator"
    program.write_text(program.read_text().replace("raise SystemExit('RuntimeError: the model broke')", "pass")
                       .replace("task == 'total'", "task in ('total', 'body')"))
    google.uploaded.clear()
    assert client.post(f"/api/v1/jobs/{jid}/retry").status_code == 202
    complete = wait(client, jid, ended)
    assert complete["status"] == "complete", complete["error"]
    manifests = [json.loads(content) for name, content in google.uploaded if name == "manifest.json"]
    assert [manifest["tasks"] for manifest in manifests] == [["body"]]
    assert complete["task_backends"] == {"total": "colab", "teeth": "colab", "body": "colab"}
    places = client.get(f"/api/v1/jobs/{jid}/manifest").json()["models"]
    assert [(model["name"], model["outcome"], model["execution_backend"]) for model in places] == [
        ("total", "rtstruct", "colab"), ("teeth", "no_structures_found", "colab"), ("body", "rtstruct", "colab")]
    with zipfile.ZipFile(portal.BASE / jid / "rtstruct-results.zip") as archive, archive.open("total_RTSTRUCT.dcm") as source:
        assert pydicom.dcmread(source).PatientID == "MRN-4711"
    log = client.get(f"/api/v1/jobs/{jid}/log", params={"task": "body"}).json()["lines"]
    assert any("Predicting" in line for line in log)


def test_cancelling_ends_the_machine_and_keeps_finished_models(portal, google, job, tmp_path):  # noqa: F811
    client = TestClient(portal.app)
    connect(client)
    program = tmp_path / "programs/TotalSegmentator"
    program.write_text(program.read_text().replace("raise SystemExit('RuntimeError: the model broke')", "import time; time.sleep(60)"))
    jid = submit(client, job / "input", "total", "body")
    wait(client, jid, lambda record: record.get("current_task") == "body" and record["status"] == "processing")
    assert google.machines
    assert client.post("/api/v1/compute/colab/sign-out").status_code == 409
    assert post(client, f"/jobs/{jid}/cancel")["status"] == "cancelling"
    cancelled = wait(client, jid, ended)
    assert (cancelled["status"], cancelled["completed_models"], cancelled["partial_results"]) == ("cancelled", ["total"], True)
    assert not google.machines and not list((tmp_path / "config/colab/sessions").glob("*"))
    assert client.get(f"/api/v1/jobs/{jid}/result").status_code == 200
    post(client, "/compute/colab/sign-out")
    assert client.get("/api/v1/compute").json()["effective"]["backend"] is None


def test_session_of_a_killed_app_is_released_at_the_next_start(portal, google, job, tmp_path):  # noqa: F811
    connect(TestClient(portal.app))
    import colab_backend
    session = colab_backend.Session.create(portal.compute.account, "T4")
    session.assign(threading.Event())
    colab_backend.active_sessions.clear()
    assert google.machines
    portal.compute.stale_checked = False
    portal.compute.startup()
    deadline = time.monotonic() + 10
    while google.machines and time.monotonic() < deadline: time.sleep(.02)
    assert not google.machines
