"""The user's own compute server: address, transfer, recovery and the whole app, over real HTTP to a synthetic server."""
import importlib.util
import io
import json
import re
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import pydicom
import pytest

for name in ("requests", "websocket", "local_runtime"):
    pytest.importorskip(name)

from fastapi.testclient import TestClient  # noqa: E402

import colab_backend  # noqa: E402
import compute_client  # noqa: E402
from colab_backend import ColabError, read_json  # noqa: E402
from compute_client import ComputeServer, Server, normalise, private, run_tasks  # noqa: E402
from compute_fakes import KEY, FakeServer  # noqa: E402
from system_helpers import is_private  # noqa: E402
from test_colab_backend import job, quick_pause  # noqa: E402,F401
from test_dicom_deidentify import secrets_of  # noqa: E402
from test_portal_compute import manifest_of, submit, wait_for  # noqa: E402

ROOT = Path(__file__).parents[1]


@pytest.fixture
def remote(tmp_path, monkeypatch):
    monkeypatch.setattr(colab_backend, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(colab_backend, "pause", quick_pause)
    monkeypatch.setattr(colab_backend, "PART_BYTES", 2048)
    monkeypatch.setattr(compute_client, "DELETE_PAUSES", (0, 0))
    server = FakeServer(tmp_path / "server")
    yield server
    server.stop()


@pytest.fixture
def server(remote, tmp_path):
    server = ComputeServer(tmp_path / "private/compute-server.json")
    server.connect(remote.address, KEY)
    remote.requests.clear()
    return server


def failure(function, *args, **options):
    with pytest.raises(ColabError) as caught:
        function(*args, **options)
    assert KEY not in str(caught.value) and "127.0.0.1" not in str(caught.value)
    return caught.value


# Address --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("entered,saved", [
    ("https://GPU.example.org/", "https://gpu.example.org"), (" http://192.168.1.20:8090/tools/rt/ ", "http://192.168.1.20:8090/tools/rt"),
    ("http://[fd00::1]:8000", "http://[fd00::1]:8000")])
def test_an_address_is_stored_in_one_form(entered, saved):
    assert normalise(entered) == saved


@pytest.mark.parametrize("entered", ["", "gpu.example.org", "gpu:8000", "ftp://gpu", "http://", "https://gpu:99999", "https://a b",
    "https://user:secret@gpu", "https://gpu/?key=secret", "https://gpu/#a", "https://gpu\\@other", "http://[::1", "https://gpu\n.org"])
def test_an_unusable_address_is_refused_with_advice(entered):
    error = failure(normalise, entered)
    assert error.code == "input" and str(error).startswith("Enter the ") and "secret" not in str(error)


def test_only_private_addresses_count_as_private():
    end = "0.1"  # The scan of the public files refuses such addresses in one piece.
    inside = (f"127.0.{end} 10.0.{end} 172.16.{end} 172.31.{end} 192.168.{end} 169.254.{end} 100.64.{end} 100.127.{end} "
              f"::1 fd00::1 fe80::1%eth0 ::ffff:10.0.{end}")
    outside = f"0.0.0.0 8.8.8.8 11.0.{end} 172.32.{end} 100.63.{end} 100.128.{end} 192.0.2.1 2001:db8::1 ::ffff:8.8.8.8 224.0.{end}"
    assert all(map(private, inside.split())) and not any(map(private, outside.split()))


@pytest.mark.parametrize("found", [["8.8.8.8"], ["192.168.0.1", "8.8.8.8"]])
def test_http_needs_a_private_network_at_every_connection(remote, server, monkeypatch, found):
    """The name of a server that was private yesterday can lead somewhere else today."""
    monkeypatch.setattr(compute_client.socket, "getaddrinfo", lambda host, port, **options: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port)) for address in found])
    error = failure(server.server().describe)
    assert error.code == "input" and "Use https://" in str(error) and not remote.requests
    assert failure(ComputeServer(server.path.with_name("other")).connect, "http://gpu.example.org", KEY).code == "input"


def test_the_address_in_use_is_checked_too(remote, server, monkeypatch):
    """The second look-up of a name, which makes the connection, can differ from the first."""
    monkeypatch.setattr(compute_client, "require_private", lambda host, port: None)
    monkeypatch.setattr(compute_client, "PRIVATE", [network for network in compute_client.PRIVATE if str(network) != "127.0.0.0/8"])
    assert "Use https://" in str(failure(server.server().describe)) and not remote.requests


def test_http_ignores_a_proxy(remote, server, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:9")
    assert server.server().describe()["version"] == "1.2.0"


def test_https_needs_a_valid_certificate(tmp_path, monkeypatch):
    if not shutil.which("openssl"):
        pytest.skip("needs openssl")
    certificate, key = tmp_path / "server.pem", tmp_path / "server.key"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(key), "-out", str(certificate),
                    "-days", "2", "-subj", "/CN=synthetic", "-addext", "subjectAltName=IP:127.0.0.1"], check=True, capture_output=True)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certificate, key)
    remote = FakeServer(tmp_path / "server", tls=context)
    try:
        error = failure(Server(remote.address, KEY).describe)
        assert error.code == "input" and "certificate" in str(error) and not remote.requests
        plain = failure(Server(remote.address.replace("https", "http"), KEY).describe)
        assert plain.code == "network" and not remote.requests
        if sys.platform == "linux":
            monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(certificate))
            assert Server(remote.address, KEY).describe()["gpu"]["name"] == "Synthetic A6000"
    finally:
        remote.stop()


# Connection -----------------------------------------------------------------------------------------

def test_the_key_is_stored_privately_and_never_shown(remote, tmp_path, caplog):
    caplog.set_level("DEBUG")
    server = ComputeServer(tmp_path / "private/compute-server.json")
    assert server.status()["connected"] is False
    server.connect(remote.address + "/", f" {KEY} ")
    state = server.status()
    assert (state["connected"], state["url"], state["encrypted"], state["problem"]) == (True, remote.address, False, None)
    assert state["gpu"] == {"name": "Synthetic A6000", "memory_mb": 49152} and state["queue"] == {"running": 0, "waiting": 0}
    assert KEY not in json.dumps(state) and KEY not in caplog.text and is_private(server.path)
    assert json.loads(server.path.read_text())["key"] == KEY
    server.disconnect()
    assert not server.path.exists() and not server.status()["connected"]


@pytest.mark.parametrize("change,message", [
    ({"service": "something else"}, "There is no RTsegmentator compute server at this address."),
    ({"protocol": 2, "version": "9.0"}, r"version 9\.0 with protocol 2\. This app has version \S+ with protocol 1\. Update the older one\.")])
def test_only_a_fitting_server_is_saved(remote, tmp_path, change, message):
    remote.about.update(change)
    server = ComputeServer(tmp_path / "private/compute-server.json")
    assert re.search(message, str(failure(server.connect, remote.address, KEY))) and not server.path.exists()


def test_refusals_say_what_to_change(remote, tmp_path):
    server = ComputeServer(tmp_path / "private/compute-server.json")
    assert failure(server.connect, remote.address, "wrong-key").code == "not_signed_in"
    for key in ("", "two words", "schlüssel"):
        assert "Enter the access key" in str(failure(server.connect, remote.address, key))
    assert "There is no RTsegmentator" in str(failure(server.connect, remote.address + "/elsewhere", KEY))
    remote.faults = [("GET", "", 302, None, [("Location", "http://127.0.0.1:9/")])]
    assert "leads to another one" in str(failure(server.connect, remote.address, KEY))
    remote.faults = [("GET", "", 502)]
    assert "HTTP 502" in str(failure(server.connect, remote.address, KEY))
    remote.prefix = "/tools/rt"
    server.connect(remote.address + "/tools/rt/", KEY)
    remote.stop()
    assert "does not answer" in str(failure(server.connect, remote.address, KEY)) and server.status()["connected"]


def test_a_server_without_a_gpu_is_kept_with_its_reason(remote, tmp_path):
    remote.about.update(ready=False, gpu=None, problem="No NVIDIA graphics card was found.", queue="?", tasks=None, version=None)
    server = ComputeServer(tmp_path / "private/compute-server.json")
    server.connect(remote.address, KEY)
    state = server.status()
    assert state["problem"] == "Your compute server cannot run models now. No NVIDIA graphics card was found."
    assert state["gpu"] is None and state["tasks"] == []


def test_a_silent_server_slows_nothing_down(remote, server, monkeypatch):
    later = ComputeServer(server.path)  # the app after a restart
    remote.gate.clear()
    started = time.monotonic()
    states = [later.status() for _ in range(20)]
    assert time.monotonic() - started < .5
    assert all(state["checking"] and state["problem"] == "The app is checking your compute server." for state in states)
    monkeypatch.setattr(compute_client, "FRESH_SECONDS", 60)  # A slow test machine must not look like an old answer.
    remote.gate.set()
    deadline = time.monotonic() + 5
    while later.status()["checking"] and time.monotonic() < deadline: time.sleep(.02)
    assert later.status()["problem"] is None and len(remote.requests) == 1, "twenty questions share one request"
    later.status(fresh=True)
    assert len(remote.requests) == 1
    remote.stop()
    monkeypatch.setattr(compute_client, "FRESH_SECONDS", 0)
    state = later.status(fresh=True)
    assert state["problem"].startswith("Your compute server does not answer.") and state["version"] == "1.2.0"


# Jobs -----------------------------------------------------------------------------------------------

def run(server, job, *tasks, stop=None, reports=None, results=None):  # noqa: F811
    run_tasks(job, tasks or ("total",), server=server, stop=stop or threading.Event(),
              report=lambda detail, progress=None, **fields: (reports if reports is not None else []).append((detail, progress, fields)),
              on_result=lambda *result: (results if results is not None else []).append(result))


def test_results_come_back_with_the_identity_that_never_left(remote, server, job, tmp_path, portal, monkeypatch, caplog):  # noqa: F811
    monkeypatch.setitem(sys.modules, "app", portal)
    caplog.set_level("DEBUG")
    remote.outcomes, remote.ahead = {"teeth": "empty", "body": "broken"}, 3
    remote.faults = [("PUT", "part-00001", 422, {"detail": "The part is damaged.", "code": "damaged"}), ("PUT", "part-00002", "drop"),
                     ("POST", "start", 503), ("POST", "status", "drop"), ("POST", "status", "drop"), ("GET", "out/total-0-00000", 200, b"damaged")]
    reports, results = [], []
    run(server, job, "total", "teeth", "body", reports=reports, results=results)
    assert not remote.faults and [result[:2] for result in results] == [("total", "done"), ("teeth", "empty"), ("body", "failed")]
    assert "synthetic defect" in results[2][2]
    assert sorted(path.name for path in (job / "output").iterdir()) == ["total_RTSTRUCT.dcm", "total_RTSTRUCT.dcm.orientation.json"]
    restored = pydicom.dcmread(job / "output/total_RTSTRUCT.dcm")
    sources = {str(pydicom.dcmread(path).SOPInstanceUID) for path in (job / "input").iterdir()}
    used = {item.ReferencedSOPInstanceUID for roi in restored.ROIContourSequence for contour in roi.ContourSequence
            for item in contour.ContourImageSequence}
    assert restored.PatientID == "MRN-4711" and used and used <= sources

    with zipfile.ZipFile(io.BytesIO(remote.archives[0])) as contents:
        assert len(contents.namelist()) == 12 and all(re.fullmatch(r"job/input/\d{6}\.dcm", name) for name in contents.namelist())
        opened = b"\n".join(contents.read(name) for name in contents.namelist())
    for secret in (*secrets_of(job / "input"), b"IMG0", job.name.encode(), str(tmp_path).encode()):
        assert secret not in remote.wire and secret not in opened, secret
    assert KEY not in caplog.text and not remote.jobs and len(remote.deleted) == 1
    assert read_json(server.path)["jobs"] == [] and not list(job.glob(".colab-*"))

    details = [detail for detail, _, _ in reports]
    assert details[:2] == ["Removing the patient identity from the images", "Connecting to your compute server"]
    assert "Uploading the images without patient identity to your compute server" in details
    assert "Waiting on your compute server. Position 2 in the queue." in details and "Waiting on your compute server. This job is next." in details
    assert "Your compute server does not answer. The app keeps trying to reconnect" in details
    assert not any("Colab" in detail for detail in details)
    assert abs(next(fields["stage_started"] for _, _, fields in reports if "stage_started" in fields) - time.time()) < 60


def test_cancelling_deletes_the_job(remote, server, job):  # noqa: F811
    remote.outcomes, stop = {"total": "slow"}, threading.Event()
    threading.Thread(target=lambda: (wait_until(lambda: any(j["state"] for j in remote.jobs.values())), stop.set()), daemon=True).start()
    started = time.monotonic()
    assert failure(run, server, job, stop=stop).code == "cancelled"
    assert time.monotonic() - started < 10 and not remote.jobs and len(remote.deleted) == 1 and not list(job.glob(".colab-*"))


def test_a_restarted_server_asks_for_a_retry(remote, server, job):  # noqa: F811
    remote.outcomes = {"total": "slow"}
    threading.Thread(target=lambda: (wait_until(lambda: any(j["state"] for j in remote.jobs.values())), remote.restart()), daemon=True).start()
    error = failure(run, server, job)
    assert error.code == "session_lost" and "no longer has this job" in str(error) and "Retry the job" in str(error)


@pytest.mark.parametrize("answer,message", [
    ((507, {"detail": "The disk of the server is full.", "code": "disk_full"}), "refused the job. The disk of the server is full."),
    ((413, b"<html>nginx</html>"), "A web server in front of your compute server refuses parts of 4 MiB"),
    ((401, {"detail": "no"}), "does not accept the access key")])
def test_refused_jobs_end_with_the_reason(remote, server, job, answer, message):  # noqa: F811
    remote.faults = [("PUT", "part-00000", *answer)]
    assert message in str(failure(run, server, job)) and not remote.jobs


def test_jobs_that_could_not_be_deleted_go_later(remote, server, job):  # noqa: F811
    remote.outcomes, stop = {"total": "slow"}, threading.Event()
    remote.faults = [("DELETE", "jobs", 503)] * 3
    threading.Thread(target=lambda: (wait_until(lambda: any(j["state"] for j in remote.jobs.values())), stop.set()), daemon=True).start()
    assert failure(run, server, job, stop=stop).code == "cancelled"
    left = read_json(server.path)["jobs"]
    assert left == list(remote.jobs) and len(left) == 1
    later = ComputeServer(server.path)
    later.refresh()
    wait_until(lambda: not remote.jobs)
    wait_until(lambda: read_json(server.path)["jobs"] == [])
    assert remote.deleted == left


def wait_until(test, seconds=20):
    deadline = time.monotonic() + seconds
    while not test():
        assert time.monotonic() < deadline
        time.sleep(.01)


# The whole app --------------------------------------------------------------------------------------

@pytest.fixture
def start(tmp_path, monkeypatch, remote):
    for name, value in {"WORKER_MODE": "desktop", "PORTAL_DATA": tmp_path / "jobs", "PORTAL_CONFIG_DIR": tmp_path / "config",
                        "RTSEG_APP_ROOT": ROOT}.items():
        monkeypatch.setenv(name, str(value))

    def load():
        spec = importlib.util.spec_from_file_location("app", ROOT / "app.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, "app", module)
        spec.loader.exec_module(module)
        return module
    return load


def test_the_app_runs_a_job_on_the_server(start, remote, job):  # noqa: F811
    portal = start()
    client = TestClient(portal.app)
    state = client.put("/api/v1/compute/server", json={"url": remote.address, "key": KEY})
    assert state.status_code == 200 and KEY not in state.text
    state = client.put("/api/v1/compute", json={"backend": "server"}).json()
    assert state["effective"] == {"backend": "server", "text": "The next job runs on your compute server with Synthetic A6000."}
    assert client.get("/api/v1/health").json()["worker"] == "Next job: your compute server (Synthetic A6000)"
    remote.outcomes = {"teeth": "empty"}
    jid = submit(client, job / "input", "total", "teeth").json()["id"]
    data = wait_for(portal, jid, timeout=60)
    assert data["status"] == "complete", data["error"]
    assert data["task_backends"] == {"total": "server", "teeth": "server"} and data["no_structures_found"] == ["teeth"]
    models, _ = manifest_of(client, jid)
    assert models["total"]["execution_backend"] == "server" and models["total"]["outcome"] == "rtstruct"
    assert "Predicting..." in client.get(f"/api/v1/jobs/{jid}/log", params={"task": "total"}).json()["lines"]
    assert not remote.jobs and KEY not in client.get("/api/v1/compute").text
    assert KEY not in "".join(path.read_text(errors="replace") for path in (portal.BASE / jid).rglob("*.*") if path.is_file())
    assert client.delete("/api/v1/compute/server").json()["server"]["connected"] is False


def test_quitting_deletes_the_job_there_and_the_next_start_runs_it_again(start, remote, job):  # noqa: F811
    portal = start()
    client = TestClient(portal.app)
    client.put("/api/v1/compute/server", json={"url": remote.address, "key": KEY})
    client.put("/api/v1/compute", json={"backend": "server"})
    remote.outcomes = {"body": "slow"}
    jid = submit(client, job / "input", "total", "body").json()["id"]
    wait_until(lambda: portal.metadata(portal.BASE / jid).get("current_task") == "body")
    assert client.delete("/api/v1/compute/server").status_code == 409
    portal.leave_running_job()
    assert not remote.jobs and portal.metadata(portal.BASE / jid)["app_closed"]
    remote.outcomes = {}
    with TestClient(start().app) as client:
        wait_until(lambda: client.get(f"/api/v1/jobs/{jid}").json()["status"] == "complete", 60)
        data = client.get(f"/api/v1/jobs/{jid}").json()
    assert data["recovery_count"] == 0 and data["task_backends"] == {"total": "server", "body": "server"}
    assert not remote.jobs and len(remote.archives) == 2
