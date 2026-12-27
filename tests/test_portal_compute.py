"""The desktop app chooses between this computer, the user's server and Google Colab. All three are fakes of their contract."""
import io
import importlib.util
import json
import sys
import threading
import time
import types
import zipfile
from pathlib import Path

import jsonschema
import pytest
from fastapi.testclient import TestClient

from portal_llm import hash_password
from system_helpers import is_private

ROOT = Path(__file__).parents[1]
REPORT = {"schema": "rtsegmentator.report-findings", "schema_version": "1.0", "examination": {"modality": "CT", "body_region": "pelvis", "technique": "Axial CT"},
          "findings": [{"id": "F1", "text": "Synthetic finding."}]}
RUNNER = '''
import pathlib, sys, time
job, task = pathlib.Path(sys.argv[1]), sys.argv[2]
script = (job.parent.parent / "script.txt")
action = dict(line.split("=", 1) for line in script.read_text().splitlines()).get(task, "done") if script.exists() else "done"
print("running", task, flush=True)
if action == "slow":
    (job / "output" / f"{task}_RTSTRUCT.dcm").write_bytes(b"partial")
    time.sleep(60)
if action == "empty": sys.exit("empty prediction: no RTSTRUCT created")
if action == "oom": sys.exit("torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB")
if action == "broken": sys.exit("ValueError: synthetic defect")
(job / "output" / f"{task}_RTSTRUCT.dcm").write_bytes(task.encode())
'''


class Runtime:
    def __init__(self, root, app_root, uv=None):
        self.root, self.app_root = root, app_root
        self.state, self.capable, self.reason, self.calls = "ready", True, "", []

    def hardware(self):
        return {"os": "Linux", "arch": "x86_64", "ram_gb": 32, "disk_free_gb": 200, "device": "gpu",
                "gpu": {"kind": "cuda", "name": "Synthetic GPU", "memory_mb": 12288},
                "capable": self.capable, "reason": self.reason}

    def status(self):
        return {"state": self.state, "detail": "", "progress": None, "device": "gpu", "size_bytes": None, "error": None}

    def install(self, device=None):
        if self.state == "installing":
            raise sys.modules["local_runtime"].RuntimeBusy("The setup is already running.")
        self.calls.append(("install", device))
        self.state = "installing"

    def cancel(self): self.state = "absent"
    def remove(self): self.state = "absent"
    def python(self): return Path(sys.executable) if self.state == "ready" else None
    def environment(self): return {"RTSEG_DEVICE": "gpu"}


class ColabError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class Account:
    def __init__(self, root):
        self.root, self.connected = root, False

    def status(self):
        return {"connected": self.connected, "email": "user@example.org" if self.connected else None, "detail": ""}

    def begin_sign_in(self): return {"url": "https://accounts.google.com/o/oauth2/auth?synthetic"}

    def finish_sign_in(self, code):
        if code != "good": raise ColabError("not_signed_in", "This code is wrong or has expired. Start the sign-in again.")
        self.connected = True
        return self.status()

    def sign_out(self): self.connected = False
    def usage(self): return {"balance": 12.5}


class Server:
    """The user's own compute server, as compute_client.ComputeServer describes it."""
    def __init__(self, path):
        self.connected, self.checking, self.problem, self.tasks, self.fresh = False, False, None, [], 0

    def status(self, fresh=False):
        self.fresh += fresh
        problem = "The app is checking your compute server." if self.checking else self.problem
        return {"connected": self.connected, "checking": self.checking, "url": "http://192.168.1.20:8090" if self.connected else None,
                "encrypted": False, "version": "1.2.0", "gpu": {"name": "Synthetic A6000", "memory_mb": 49152} if self.connected else None,
                "queue": {"running": 0, "waiting": 0}, "tasks": self.tasks, "problem": problem if self.connected else None}

    def connect(self, url, key):
        if key != "right": raise ColabError("not_signed_in", "Your compute server does not accept the access key.")
        self.connected = True

    def disconnect(self): self.connected = False
    def refresh(self): pass


class Colab:
    """Runs a script of outcomes and records what the portal asked for. The compute server plays the same script."""
    def __init__(self):
        self.runs, self.released, self.outcomes, self.before = [], [], {}, None
        self.supported = lambda task: task in {"total", "total_v3", "body", "lung_vessels"}

    def run_on_server(self, job, tasks, *, server, report, on_result, stop):
        self.run_tasks(job, tasks, account=None, app_root=None, gpu="server", report=report, on_result=on_result, stop=stop)

    def run_tasks(self, job, tasks, *, account, app_root, gpu, report, on_result, stop):
        self.runs.append((job.name, list(tasks), gpu))
        report("Uploading the images", 10, status="transferring", total_bytes=100, transferred_bytes=10)
        if self.before: self.before(job, stop)
        if stop.is_set(): raise ColabError("cancelled", "The session was stopped.")
        for task in tasks:
            report(f"Running {task}", None, current_task=task, models=["never"], status="complete")
            outcome = self.outcomes.get(task, "done")
            if isinstance(outcome, BaseException): raise outcome
            if outcome == "silent": continue
            if outcome == "done": (job / "output" / f"{task}_RTSTRUCT.dcm").write_bytes(b"colab " + task.encode())
            if outcome == "oom": on_result(task, "failed", "torch.OutOfMemoryError: CUDA out of memory.")
            else: on_result(task, outcome, "synthetic message" if outcome == "failed" else "")


@pytest.fixture
def colab(monkeypatch):
    fake = Colab()
    module = types.ModuleType("colab_backend")
    module.ColabError, module.ColabAccount = ColabError, Account
    module.run_tasks = fake.run_tasks
    module.release_stale = lambda account: fake.released.append(account) or 0
    module.supported_tasks = lambda: fake.supported
    runtime = types.ModuleType("local_runtime")
    runtime.LocalRuntime, runtime.RuntimeBusy = Runtime, type("RuntimeBusy", (RuntimeError,), {})
    client = types.ModuleType("compute_client")
    client.ComputeServer, client.run_tasks = Server, fake.run_on_server
    monkeypatch.setitem(sys.modules, "colab_backend", module)
    monkeypatch.setitem(sys.modules, "compute_client", client)
    monkeypatch.setitem(sys.modules, "local_runtime", runtime)
    return fake


@pytest.fixture
def start(tmp_path, monkeypatch, colab):
    """Load the portal as the desktop app does. A second call is a restart with the same data."""
    app_root = tmp_path / "app"
    app_root.mkdir()
    (app_root / "run_task.py").write_text(RUNNER)
    monkeypatch.setenv("PORTAL_DATA", str(tmp_path / "jobs"))
    monkeypatch.setenv("PORTAL_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("RTSEG_APP_ROOT", str(app_root))
    monkeypatch.setenv("WORKER_MODE", "desktop")
    def load():
        spec = importlib.util.spec_from_file_location("desktop_portal", ROOT / "app.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.TASK_MONITOR_SECONDS = .02
        return module
    return load


@pytest.fixture
def desktop(start):
    return start()


@pytest.fixture
def client(desktop):
    return TestClient(desktop.app)


def connect(portal):
    portal.compute.account.connected = True
    portal.compute.save(colab_consent={"version": 1, "accepted_at": "2000-01-01T00:00:00+00:00"})


def script(portal, **actions):
    (portal.BASE.parent / "script.txt").write_text("\n".join(f"{k}={v}" for k, v in actions.items()))


def submit(client, synthetic_ct, *models, **extra):
    return client.post("/api/v1/jobs", data={"models": models, **extra},
                       files=[("files", (p.name, p.read_bytes())) for p in sorted(synthetic_ct.iterdir())])


def wait_for(portal, jid, *states, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        data = portal.metadata(portal.BASE / jid)
        if data["status"] in (states or ("complete", "failed", "cancelled")): return data
        time.sleep(.02)
    raise AssertionError(data)


def run(portal, client, synthetic_ct, *models, **extra):
    response = submit(client, synthetic_ct, *models, **extra)
    assert response.status_code == 202, response.text
    return wait_for(portal, response.json()["id"])


def manifest_of(client, jid):
    manifest = client.get(f"/api/v1/jobs/{jid}/manifest").json()
    jsonschema.validate(manifest, json.loads((ROOT / "schemas/result-manifest-1.0.schema.json").read_text()))
    return {model["name"]: model for model in manifest["models"]}, manifest


# Choice ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("backend,state,capable,connected,expected", [
    ("auto", "ready", True, True, "local"), ("auto", "ready", True, False, "local"),
    ("auto", "ready", False, True, "colab"), ("auto", "absent", True, True, "colab"),
    ("auto", "installing", True, True, "colab"), ("auto", "outdated", True, True, "colab"),
    ("auto", "absent", True, False, None), ("auto", "ready", False, False, None),
    ("local", "ready", True, True, "local"), ("local", "ready", False, True, "local"),
    ("local", "failed", True, True, None), ("colab", "ready", True, True, "colab"), ("colab", "ready", True, False, None),
])
def test_effective_backend(desktop, backend, state, capable, connected, expected):
    desktop.compute.save(backend=backend)
    desktop.compute.runtime.state, desktop.compute.runtime.capable = state, capable
    desktop.compute.runtime.reason = "" if capable else "This computer has no suitable graphics card."
    if connected: connect(desktop)
    effective = desktop.compute.effective()
    assert effective["backend"] == expected
    assert expected or effective["text"].endswith(("Google Colab.", "another place.", "try it anyway."))
    if not capable and expected != "local": assert "no suitable graphics card" in effective["text"]
    if (backend, state, expected) == ("auto", "ready", None): assert "choose this computer to try it anyway" in effective["text"]


@pytest.mark.parametrize("backend,local,server,google,expected,text", [
    ("auto", True, True, True, "local", "The next job runs on this computer with Synthetic GPU."),
    ("auto", False, True, True, "server", "The next job runs on your compute server with Synthetic A6000. The local models are not "
     "set up. If the server does not answer, the job runs on Google Colab."),
    ("auto", False, True, False, "server", "The next job runs on your compute server with Synthetic A6000. The local models are not set up."),
    ("auto", False, "silent", True, "colab", "The next job runs on Google Colab with a T4 GPU. The local models are not set up. It does not answer."),
    ("auto", False, "silent", False, None, "The local models are not set up. It does not answer. Google Colab is not connected. "
     "Set up the local models, or connect Google Colab."),
    ("auto", False, False, False, None, "The local models are not set up. Google Colab is not connected. Set up the local models, "
     "or connect a compute server or Google Colab."),
    ("server", True, True, True, "server", "The next job runs on your compute server with Synthetic A6000."),
    ("server", True, "silent", True, None, "It does not answer. Try again later, or choose another place."),
    ("server", True, False, True, None, "No compute server is connected. Connect a server, or choose another place."),
    ("local", False, True, True, None, "The local models are not set up. Finish the setup, or choose another place."),
    ("colab", True, True, False, None, "Google Colab is not connected. Finish the setup, or choose another place."),
])
def test_the_sentence_about_the_next_job_is_true_with_three_places(desktop, backend, local, server, google, expected, text):
    compute = desktop.compute
    compute.save(backend=backend)
    compute.runtime.state = "ready" if local else "absent"
    compute.server.connected, compute.server.problem = bool(server), "It does not answer." if server == "silent" else None
    if google: connect(desktop)
    assert compute.effective() == {"backend": expected, "text": text}


def test_a_changed_key_is_not_a_reason_to_wait(desktop):
    desktop.compute.save(backend="server")
    server = desktop.compute.server
    server.connected, server.problem = True, "Your compute server does not accept the access key."
    assert desktop.compute.effective()["text"] == f"{server.problem} Connect it again with its new key, or choose another place."


def test_a_weak_computer_does_not_make_the_server_look_weak(desktop):
    compute = desktop.compute
    compute.server.connected, compute.runtime.capable, compute.runtime.reason = True, False, "No NVIDIA graphics card was found."
    assert compute.effective()["text"] == ("The next job runs on your compute server with Synthetic A6000. "
                                           "This computer cannot run the models.")
    assert compute.health() == (True, "Next job: your compute server (Synthetic A6000)")


def test_nothing_is_claimed_before_the_server_answered(desktop, client):
    connect(desktop)
    desktop.compute.runtime.state = "absent"
    desktop.compute.server.connected = desktop.compute.server.checking = True
    assert desktop.compute.effective() == {"backend": None, "text": "The app is checking your compute server."}
    assert client.get("/api/v1/health").json()["worker"] == "Checking your compute server…"
    desktop.compute.save(backend="colab")
    assert desktop.compute.effective()["backend"] == "colab"


def test_only_the_start_of_a_job_waits_for_the_server(desktop, client, synthetic_ct):
    server = desktop.compute.server
    desktop.compute.save(backend="server")
    server.connected = True
    for path in ("compute", "health", "models", "config"): assert client.get("/api/v1/" + path).status_code == 200
    assert server.fresh == 0
    data = run(desktop, client, synthetic_ct, "total")
    assert data["status"] == "complete" and data["task_backends"] == {"total": "server"} and server.fresh >= 2
    assert manifest_of(client, data["id"])[0]["total"]["execution_backend"] == "server"


def test_consent_is_required_besides_the_account(desktop):
    desktop.compute.save(backend="colab")
    desktop.compute.account.connected = True
    assert "not accepted the conditions" in desktop.compute.effective()["text"]
    desktop.compute.save(colab_consent={"version": 0, "accepted_at": "2000-01-01T00:00:00+00:00"})
    assert desktop.compute.effective()["backend"] is None  # an older text was accepted


def test_a_job_is_refused_before_its_files_are_stored(desktop, client, synthetic_ct):
    desktop.compute.runtime.state = "absent"
    response = submit(client, synthetic_ct, "total")
    assert response.status_code == 409
    assert response.json()["code"] == "compute" and response.json()["link"] == "/#compute"
    assert "not set up" in response.json()["detail"] and "Compute page" in response.json()["detail"]
    assert not [p for p in desktop.BASE.iterdir() if (p / "job.json").exists()]


def test_an_assessed_upload_survives_a_refusal(desktop, client, synthetic_ct):
    upload = client.post("/api/uploads", files=[("files", (p.name, p.read_bytes())) for p in synthetic_ct.iterdir()]).json()
    form = {"series_keys": upload["series"][0]["key"], "models": "total"}
    desktop.compute.runtime.state = "absent"
    assert client.post(f"/api/v1/uploads/{upload['upload_id']}/jobs", data=form).status_code == 409
    desktop.compute.runtime.state = "ready"
    response = client.post(f"/api/v1/uploads/{upload['upload_id']}/jobs", data=form)
    assert response.status_code == 202
    assert wait_for(desktop, response.json()["ids"][0])["status"] == "complete"


# Jobs -----------------------------------------------------------------------------------------------

def test_local_job_records_where_each_model_ran(desktop, client, synthetic_ct, colab):
    script(desktop, body="empty")
    data = run(desktop, client, synthetic_ct, "total", "body")
    assert data["status"] == "complete" and data["execution_backend"] == "local"
    assert data["task_backends"] == {"total": "local", "body": "local"} and data["no_structures_found"] == ["body"]
    models, _ = manifest_of(client, data["id"])
    assert {name: model["execution_backend"] for name, model in models.items()} == {"total": "local", "body": "local"}
    assert models["body"]["outcome"] == "no_structures_found" and not colab.runs


def test_colab_runs_all_models_in_one_session(desktop, client, synthetic_ct, colab):
    desktop.compute.runtime.state = "absent"
    connect(desktop)
    desktop.compute.save(gpu="L4")
    colab.outcomes = {"body": "empty"}
    data = run(desktop, client, synthetic_ct, "total", "body", "lung_vessels")
    assert colab.runs == [(data["id"], ["total", "body", "lung_vessels"], "L4")]
    assert data["status"] == "complete" and data["execution_backend"] == "colab"
    assert data["models"] == ["total", "body", "lung_vessels"]  # a progress report cannot change the job
    assert data["no_structures_found"] == ["body"] and data["task_timings"]["total"]["status"] == "done"
    models, _ = manifest_of(client, data["id"])
    assert {model["execution_backend"] for model in models.values()} == {"colab"}


def test_one_failed_colab_model_keeps_the_others_for_the_retry(desktop, client, synthetic_ct, colab):
    desktop.compute.save(backend="colab")
    connect(desktop)
    colab.outcomes = {"body": "failed", "lung_vessels": "silent"}
    data = run(desktop, client, synthetic_ct, "total", "body", "lung_vessels")
    assert data["status"] == "failed" and data["completed_models"] == ["total"]
    assert "body failed on Google Colab. synthetic message" in data["error"]
    assert "lung_vessels failed on Google Colab. Google Colab returned no result." in data["error"]
    models, _ = manifest_of(client, data["id"])
    assert [name for name, model in models.items() if model.get("finished") is not False] == ["total"]
    colab.outcomes = {"body": "empty"}
    assert client.post(f"/api/v1/jobs/{data['id']}/retry").status_code == 202
    data = wait_for(desktop, data["id"])
    assert data["status"] == "complete" and data["no_structures_found"] == ["body"]
    assert colab.runs[1][1] == ["body", "lung_vessels"]


def test_out_of_memory_moves_the_remaining_models_to_colab(desktop, client, synthetic_ct, colab):
    connect(desktop)
    script(desktop, body="oom")
    data = run(desktop, client, synthetic_ct, "total", "body", "lung_vessels")
    assert data["status"] == "complete" and colab.runs[0][1] == ["body", "lung_vessels"]
    assert data["task_backends"] == {"total": "local", "body": "colab", "lung_vessels": "colab"}
    assert "ran out of memory during body" in data["compute_note"] and data["compute_note"] in data["detail"]
    assert data["compute_note"] in manifest_of(client, data["id"])[1]["notes"]


@pytest.mark.parametrize("setting,connected,expected", [
    ("auto", False, "Google Colab is not connected"), ("local", True, "this computer only")])
def test_out_of_memory_stays_local_without_permission_for_colab(desktop, client, synthetic_ct, colab, setting, connected, expected):
    if connected: connect(desktop)
    desktop.compute.save(backend=setting)
    script(desktop, body="oom")
    data = run(desktop, client, synthetic_ct, "total", "body")
    assert data["status"] == "failed" and not colab.runs
    assert "ran out of memory during body" in data["error"] and expected in data["error"]
    assert data["completed_models"] == ["total"]


@pytest.mark.parametrize("problem,place,name", [(None, "server", "your compute server"), ("It does not answer.", "colab", "Google Colab")])
def test_out_of_memory_moves_to_the_next_place_that_answers(desktop, client, synthetic_ct, colab, problem, place, name):
    connect(desktop)
    desktop.compute.server.connected, desktop.compute.server.problem = True, problem
    script(desktop, body="oom")
    data = run(desktop, client, synthetic_ct, "total", "body")
    assert data["status"] == "complete" and data["task_backends"] == {"total": "local", "body": place}
    assert data["compute_note"] == f"This computer ran out of memory during body. body moved to {name}."


@pytest.mark.parametrize("place,advice", [("server", "Close other programs there"), ("colab", "Choose a larger GPU")])
def test_a_full_graphics_card_elsewhere_is_named_first(desktop, client, synthetic_ct, colab, place, advice):
    connect(desktop)
    desktop.compute.server.connected = True
    desktop.compute.save(backend=place)
    colab.outcomes = {"total": "oom"}
    first, _, rest = run(desktop, client, synthetic_ct, "total")["error"].partition("\n")
    assert f"ran out of memory. {advice}" in first and "CUDA out of memory" in rest


def test_a_user_of_the_server_never_gets_colab(desktop, client, synthetic_ct, colab):
    connect(desktop)
    desktop.compute.save(backend="server")
    server = desktop.compute.server
    assert submit(client, synthetic_ct, "total").status_code == 409
    server.connected = True
    fresh = server.status
    def lost_in_the_queue(fresh_check=False, **options):
        if threading.current_thread() is desktop.queue_thread: server.problem = "It does not answer."
        return fresh(**options)
    server.status = lost_in_the_queue
    data = run(desktop, client, synthetic_ct, "total")
    assert data["status"] == "failed" and "It does not answer. Try again later" in data["error"] and not colab.runs
    server.status, server.problem = fresh, None
    colab.outcomes = {"total": ColabError("session_lost", "The job is gone.")}
    assert client.post(f"/api/v1/jobs/{data['id']}/retry").status_code == 202
    data = wait_for(desktop, data["id"])
    assert data["status"] == "failed" and data["error"].count("Your compute server: The job is gone.")
    colab.outcomes = {"total": ColabError("session_lost", "Your compute server no longer has this job.")}
    client.post(f"/api/v1/jobs/{data['id']}/retry")
    assert wait_for(desktop, data["id"])["error"].startswith("Your compute server no longer has this job.")
    assert [run[2] for run in colab.runs] == ["server", "server"]


def test_other_local_errors_do_not_reach_colab(desktop, client, synthetic_ct, colab):
    connect(desktop)
    script(desktop, total="broken")
    data = run(desktop, client, synthetic_ct, "total")
    assert data["status"] == "failed" and "synthetic defect" in data["error"] and not colab.runs


@pytest.mark.parametrize("message", ["RuntimeError: MPS backend out of memory (MPS allocated: 18 GB)",
    "RuntimeError: [enforce fail] DefaultCPUAllocator: can't allocate memory: you tried to allocate 9 bytes",
    "RuntimeError: DefaultCPUAllocator: not enough memory: you tried to allocate 9 bytes.", "Traceback\nMemoryError"])
def test_memory_errors_of_other_devices(desktop, message):
    assert desktop.compute.out_of_memory(RuntimeError(message))
    assert not desktop.compute.out_of_memory(RuntimeError("the memory layout is not supported"))


def test_retry_runs_only_missing_local_models(desktop, client, synthetic_ct):
    script(desktop, total="empty", body="broken")
    data = run(desktop, client, synthetic_ct, "total", "lung_vessels", "body")
    assert data["status"] == "failed" and data["completed_models"] == ["total", "lung_vessels"]
    logs = {name: (desktop.BASE / data["id"] / f"{name}.log").stat().st_mtime_ns for name in ("total", "lung_vessels")}
    script(desktop)
    assert client.post(f"/api/v1/jobs/{data['id']}/retry").status_code == 202
    data = wait_for(desktop, data["id"])
    assert data["status"] == "complete" and data["no_structures_found"] == ["total"]
    assert logs == {name: (desktop.BASE / data["id"] / f"{name}.log").stat().st_mtime_ns for name in logs}


@pytest.mark.parametrize("task", ["total", "total_v3"])
def test_prostate_crop_option_works_for_both_backends(desktop, client, synthetic_ct, colab, monkeypatch, task):
    cropped = []
    monkeypatch.setattr(desktop, "postprocess_prostate_crop", lambda job: cropped.append(job.name))
    data = run(desktop, client, synthetic_ct, task, postprocess="prostate_sbrt_crop")
    connect(desktop)
    desktop.compute.save(backend="colab")
    other = run(desktop, client, synthetic_ct, task, postprocess="prostate_sbrt_crop")
    assert cropped == [data["id"], other["id"]] and other["status"] == "complete"


# Cancel ---------------------------------------------------------------------------------------------

def test_cancel_stops_a_local_model_and_keeps_finished_results(desktop, client, synthetic_ct):
    script(desktop, body="slow")
    jid = submit(client, synthetic_ct, "total", "body").json()["id"]
    deadline = time.monotonic() + 20
    while not (desktop.BASE / jid / "output/body_RTSTRUCT.dcm").exists():
        assert time.monotonic() < deadline
        time.sleep(.02)
    pid = desktop.metadata(desktop.BASE / jid)["task_pid"]
    assert client.post(f"/api/v1/jobs/{jid}/cancel").json() == {"id": jid, "status": "cancelling"}
    data = wait_for(desktop, jid)
    assert data["status"] == "cancelled" and data["error"] is None and not desktop.process_tree(pid)
    assert "Cancelled before body finished" in data["detail"]
    models, manifest = manifest_of(client, jid)
    assert models["total"]["outcome"] == "rtstruct" and models["body"]["outcome"] == "no_rtstruct"
    assert models["body"]["finished"] is False and "finished" not in models["total"]
    assert any("cancelled before these models finished: body" in note for note in manifest["notes"])
    result = desktop.BASE / jid / "rtstruct-results.zip"
    assert client.get(f"/api/v1/jobs/{jid}/result").status_code == 200
    assert not [name for name in zipfile.ZipFile(result).namelist() if name.startswith("body")]
    assert client.post(f"/api/v1/jobs/{jid}/cancel").json()["status"] == "cancelled"
    script(desktop)
    assert client.post(f"/api/v1/jobs/{jid}/retry").status_code == 202
    data = wait_for(desktop, jid)
    assert data["status"] == "complete" and not data["partial_results"] and not data["cancel_requested"]
    assert (desktop.BASE / jid / "body.log").read_text().count("running") == 1


def test_cancel_releases_colab_and_the_next_job_runs(desktop, client, synthetic_ct, colab):
    connect(desktop)
    desktop.compute.save(backend="colab")
    uploading = threading.Event()
    def before(job, stop):
        uploading.set()
        assert stop.wait(20)
    colab.before = before
    jid, second = (submit(client, synthetic_ct, "total").json()["id"] for _ in range(2))
    assert uploading.wait(20)
    colab.before = None
    assert client.post(f"/api/v1/jobs/{jid}/cancel").status_code == 202
    data = wait_for(desktop, jid)
    assert data["status"] == "cancelled" and not data.get("partial_results")
    assert client.get(f"/api/v1/jobs/{jid}/result").status_code == 409
    assert wait_for(desktop, second)["status"] == "complete"


def test_cancelled_queued_job_never_starts(desktop, client, synthetic_ct, colab):
    script(desktop, total="slow")
    running = submit(client, synthetic_ct, "total").json()["id"]
    waiting, last = (submit(client, synthetic_ct, "body").json()["id"] for _ in range(2))
    wait_for(desktop, running, "processing")
    assert desktop.metadata(desktop.BASE / last)["detail"] == "Queued behind 2 earlier jobs"
    assert client.post(f"/api/v1/jobs/{waiting}/cancel").json() == {"id": waiting, "status": "cancelled"}
    assert desktop.metadata(desktop.BASE / last)["detail"] == "Queued behind 1 earlier job"
    assert client.post(f"/api/v1/jobs/{running}/cancel").json()["status"] == "cancelling"
    assert wait_for(desktop, last)["status"] == "complete"
    desktop.watchdog_once(now=time.time() + 10 * desktop.RTSEG_STALL_SECONDS)
    desktop.recover_interrupted_jobs()
    assert desktop.metadata(desktop.BASE / waiting)["status"] == "cancelled"
    assert desktop.metadata(desktop.BASE / running)["status"] == "cancelled"
    assert not (desktop.BASE / waiting / "body.log").exists()
    assert client.post(f"/api/v1/jobs/{last}/cancel").status_code == 409


def test_withdrawn_consent_stops_the_upload(desktop, client, synthetic_ct, colab):
    connect(desktop)
    desktop.compute.save(backend="colab")
    uploading = threading.Event()
    colab.before = lambda job, stop: (uploading.set(), stop.wait(20))
    jid = submit(client, synthetic_ct, "total").json()["id"]
    assert uploading.wait(20)
    assert client.post("/api/v1/compute/colab/sign-out").status_code == 409
    assert client.post("/api/v1/compute/colab/consent", json={"accepted": False}).json()["consent"]["accepted"] is False
    data = wait_for(desktop, jid)
    assert data["status"] == "cancelled" and "withdrew the consent" in data["detail"]


def test_nothing_is_uploaded_after_the_consent_ended_in_the_queue(desktop, client, synthetic_ct, colab):
    connect(desktop)
    desktop.compute.save(backend="colab")
    choose = desktop.compute.choose
    def withdraw_after_the_choice(tasks=(), **options):
        result = choose(tasks, **options)
        if threading.current_thread() is desktop.queue_thread: desktop.compute.save(colab_consent=None)
        return result
    desktop.compute.choose = withdraw_after_the_choice
    data = run(desktop, client, synthetic_ct, "total")
    assert data["status"] == "failed" and "not accepted the conditions" in data["error"] and not colab.runs


# Restart --------------------------------------------------------------------------------------------

def interrupted(portal, client, synthetic_ct, colab):
    """A job that died on Colab after its first two models."""
    connect(portal)
    portal.compute.save(backend="colab")
    colab.outcomes = {"body": "empty", "lung_vessels": SystemExit()}
    jid = submit(client, synthetic_ct, "total", "body", "lung_vessels").json()["id"]
    deadline = time.monotonic() + 20
    while portal.queue_thread.is_alive() and time.monotonic() < deadline: time.sleep(.02)
    assert portal.metadata(portal.BASE / jid)["status"] == "processing"
    colab.outcomes = {}
    return jid


def test_restart_releases_old_sessions_and_runs_only_missing_models(start, synthetic_ct, colab):
    first = start()
    jid = interrupted(first, TestClient(first.app), synthetic_ct, colab)
    second = start()
    second.compute.account.connected = True
    with TestClient(second.app) as client:
        data = wait_for(second, jid)
        assert data["status"] == "complete" and data["recovery_count"] == 1
        assert colab.runs[-1][1] == ["lung_vessels"] and len(colab.released) >= 1
        assert data["no_structures_found"] == ["body"]
        assert manifest_of(client, jid)[0]["total"]["outcome"] == "rtstruct"


def test_restart_does_not_revive_a_cancelled_job(start, synthetic_ct, colab):
    first = start()
    jid = interrupted(first, TestClient(first.app), synthetic_ct, colab)
    first.save_metadata(first.BASE / jid, cancel_requested=time.time())
    second = start()
    second.recover_interrupted_jobs()
    data = second.metadata(second.BASE / jid)
    assert data["status"] == "cancelled" and data["partial_results"] and len(colab.runs) == 1


def test_after_out_of_memory_a_restart_stays_on_colab(start, synthetic_ct, colab):
    first = start()
    jid = interrupted(first, TestClient(first.app), synthetic_ct, colab)
    first.compute.save(backend="auto")
    first.save_metadata(first.BASE / jid, fallback_reason="gpu_oom", compute_note="Moved to Google Colab.")
    second = start()
    second.compute.account.connected = True
    second.recover_interrupted_jobs()
    data = wait_for(second, jid)
    assert data["task_backends"]["lung_vessels"] == "colab" and "Moved to Google Colab." in data["detail"]


@pytest.mark.parametrize("setting,connected,place,note", [
    ("auto", True, "server", "Moved to Google Colab. lung_vessels moved to your compute server."),
    ("auto", False, "local", ""), ("local", True, "local", "")])
def test_after_out_of_memory_a_restart_respects_the_present_choice(start, synthetic_ct, colab, setting, connected, place, note):
    """The job moved to Colab earlier. Meanwhile the account is gone, or the user wants this computer only."""
    first = start()
    jid = interrupted(first, TestClient(first.app), synthetic_ct, colab)
    first.compute.save(backend=setting, colab_consent=None if setting == "auto" else first.compute.settings()["colab_consent"])
    first.save_metadata(first.BASE / jid, fallback_reason="gpu_oom", compute_note="Moved to Google Colab.")
    second = start()
    second.compute.account.connected, second.compute.server.connected = True, connected
    second.recover_interrupted_jobs()
    data = wait_for(second, jid)
    assert data["status"] == "complete" and data["task_backends"]["lung_vessels"] == place and data["compute_note"] == note


@pytest.mark.parametrize("backend", ["local", "colab"])
def test_closing_the_app_pauses_the_job(start, synthetic_ct, colab, backend):
    first = start()
    client = TestClient(first.app)
    connect(first)
    first.compute.save(backend=backend)
    script(first, body="slow")
    reached = threading.Event()
    def upload(job, stop):
        reached.set()
        stop.wait(20)
    colab.before = upload
    jid, waiting = (submit(client, synthetic_ct, *models).json()["id"] for models in (("total", "body"), ("total",)))
    if backend == "colab": assert reached.wait(20)
    else: wait_for(first, jid, "processing"); time.sleep(.3)
    first.leave_running_job()
    assert not first.queue_thread.is_alive()
    data = first.metadata(first.BASE / jid)
    assert data["status"] in first.ACTIVE_JOB_STATUSES and data["app_closed"]
    assert first.metadata(first.BASE / waiting)["status"] == "queued"
    colab.before = None
    script(first)
    second = start()
    second.compute.account.connected = True
    second.recover_interrupted_jobs()
    assert wait_for(second, waiting)["status"] == "complete"
    data = second.metadata(second.BASE / jid)
    assert data["status"] == "complete" and data["recovery_count"] == 0


def test_quitting_often_never_uses_up_the_automatic_restarts(start, synthetic_ct):
    """Neither for the job that runs nor for the one behind it, which never began."""
    portal = start()
    client = TestClient(portal.app)
    script(portal, total="slow")
    running, waiting = (submit(client, synthetic_ct, "total").json()["id"] for _ in range(2))
    for _ in range(5):
        wait_for(portal, running, "processing")
        portal.leave_running_job()
        for jid in (running, waiting):
            data = portal.metadata(portal.BASE / jid)
            assert data["status"] in portal.ACTIVE_JOB_STATUSES and data["app_closed"], data
        portal = start()
        portal.recover_interrupted_jobs()
    script(portal)
    portal.job_stop(portal.BASE / running).set()  # Ends the slow model; the job then counts as cancelled.
    assert wait_for(portal, waiting)["status"] == "complete"
    assert [portal.metadata(portal.BASE / jid)["recovery_count"] for jid in (running, waiting)] == [0, 0]


def test_a_crash_after_a_quit_counts_again(start, synthetic_ct, colab):
    first = start()
    jid = interrupted(first, TestClient(first.app), synthetic_ct, colab)
    first.save_metadata(first.BASE / jid, app_closed=True)
    for count, closed in ((0, False), (1, False)):
        portal = start()
        portal.enqueue_jobs = lambda jobs, **kw: None
        portal.recover_interrupted_jobs()
        data = portal.metadata(portal.BASE / jid)
        assert (data["recovery_count"], data["app_closed"]) == (count, closed)


# Catalogue and routes -------------------------------------------------------------------------------

def test_catalogue_follows_the_backend(desktop, client):
    def models(): return {item["name"]: item for item in client.get("/api/v1/models").json()["tasks"]}
    desktop.compute.runtime.state = "absent"
    catalog = models()  # nothing is set up: the built-in list
    assert catalog["total"]["enabled"] and catalog["vertebrae_body"]["enabled"]
    assert catalog["face"]["status"] == "license_key_required" and not catalog["face"]["enabled"]
    assert catalog["teeth"]["enabled"] and catalog["teeth"]["structure_kind"] == "fixed"
    assert {name for name, item in catalog.items() if item["status"] == "license_key_required"} >= {"face_mr", "renal_arteries"}
    assert catalog["nv_reason_ct_report"]["status"] == "server_installation_required"
    assert "RTsegmentator server" in catalog["nv_reason_ct_report"]["status_note"]
    assert catalog["segrap2023_gtv"]["status"] == "requires_paired_ct"
    assert all("blocked_status" not in item and "requires_preflight" not in item for item in catalog.values())
    connect(desktop)
    catalog = models()
    assert catalog["total"]["enabled"] and catalog["vertebrae_body"]["status"] == "local_models_required"
    desktop.compute.save(backend="local")
    desktop.compute.runtime.state = "ready"
    assert models()["vertebrae_body"]["enabled"]


def test_installed_runtime_supplies_the_tasks(desktop, client, monkeypatch):
    listed = {"tasks": ["total", "body", "test", "face"], "licensed": ["face", "body"]}
    monkeypatch.setattr(desktop.compute, "run_python", lambda code: types.SimpleNamespace(stdout=json.dumps(listed)))
    catalog = {item["name"]: item for item in client.get("/api/v1/models").json()["tasks"]
               if desktop.compute.totalsegmentator(item["name"])}
    assert set(catalog) == {"total", "body", "face"}
    assert catalog["total"]["enabled"] and catalog["body"]["status"] == "license_key_required"


def test_a_colab_only_model_needs_colab(desktop, client, colab, synthetic_ct):
    colab.supported = {"total", "lungmask_r231"}
    def model(): return next(i for i in client.get("/api/v1/models").json()["tasks"] if i["name"] == "lungmask_r231")
    assert model()["status"] == "google_colab_required"
    connect(desktop)
    assert model()["enabled"]
    data = run(desktop, client, synthetic_ct, "total", "lungmask_r231")
    assert data["status"] == "complete" and colab.runs[0][1] == ["total", "lungmask_r231"]


def test_the_catalogue_names_the_places_that_have_a_model(desktop, client):
    def model(): return next(i for i in client.get("/api/v1/models").json()["tasks"] if i["name"] == "body")
    desktop.compute.save(backend="server")
    desktop.compute.server.connected = True
    assert model()["enabled"]
    desktop.compute.server.tasks = ["total"]
    assert model()["status_note"] == "Runs on this computer or Google Colab only. Set it up on the Compute page."
    refused = desktop.compute.effective
    with pytest.raises(desktop.ComputeRefused, match="body cannot run on your compute server. Choose another place on the Compute page"):
        desktop.compute.require(["body"])
    assert refused()["backend"] == "server"


def test_the_server_is_connected_and_disconnected(desktop, client, synthetic_ct, colab):
    state = client.get("/api/v1/compute").json()["server"]
    assert state["connected"] is False and "tasks" not in state and state["guide"].endswith("/compute-server/")
    wrong = client.put("/api/v1/compute/server", json={"url": "http://192.168.1.20:8090", "key": "wrong-key"})
    assert wrong.status_code == 400 and "does not accept the access key" in wrong.json()["detail"] and "wrong-key" not in wrong.text
    missing = client.put("/api/v1/compute/server", json={"key": "a-secret-key"})
    assert missing.status_code == 400 and "a-secret-key" not in missing.text
    assert client.put("/api/v1/compute/server", json={"url": "http://192.168.1.20:8090", "key": "right"}).json()["server"]["connected"]
    assert client.put("/api/v1/compute", json={"backend": "server"}).json()["effective"]["backend"] == "server"
    reached = threading.Event()
    colab.before = lambda job, stop: (reached.set(), stop.wait(20))
    jid = submit(client, synthetic_ct, "total").json()["id"]
    assert reached.wait(20)
    refused = client.delete("/api/v1/compute/server")
    assert refused.status_code == 409 and "A job is running on your compute server." in refused.json()["detail"]
    assert client.put("/api/v1/compute/server", json={"url": "http://192.168.1.21", "key": "right"}).status_code == 409
    client.post(f"/api/v1/jobs/{jid}/cancel")
    assert wait_for(desktop, jid)["status"] == "cancelled"
    deadline = time.monotonic() + 5
    while "server" in desktop.compute.active and time.monotonic() < deadline: time.sleep(.02)
    assert client.delete("/api/v1/compute/server").json()["server"]["connected"] is False


def test_desktop_mode_never_asks_a_worker(desktop, client, monkeypatch):
    def forbidden(command, *args, **kwargs):
        raise AssertionError(command)
    desktop.compute.runtime.state = "absent"
    monkeypatch.setattr(desktop.subprocess, "run", forbidden)
    monkeypatch.setattr(desktop.subprocess, "Popen", forbidden)
    assert client.get("/api/v1/models").status_code == 200
    health = client.get("/api/v1/health").json()
    assert health["status"] == "degraded" and health["worker"] == "Models cannot run yet. Open Compute."
    desktop.compute.runtime.state = "ready"
    health = client.get("/api/v1/health").json()
    assert health["worker_reachable"] and health["worker"] == "Next job: this computer (Synthetic GPU)"
    assert client.get("/api/v1/config").json()["worker_mode"] == "desktop"


def test_compute_routes(desktop, client):
    runtime = desktop.compute.runtime
    runtime.state = "absent"
    state = client.get("/api/v1/compute").json()
    assert state["effective"]["backend"] is None and state["settings"] == {"backend": "auto", "gpu": "T4"}
    assert state["consent"]["accepted"] is False and len(state["consent"]["points"]) == 5
    assert client.put("/api/v1/compute", json={"backend": "elsewhere"}).status_code == 422
    assert client.put("/api/v1/compute", json={"gpu": "TPU"}).status_code == 400
    assert client.put("/api/v1/compute", json={"gpu": "A100"}).json()["settings"] == {"backend": "auto", "gpu": "A100"}
    assert client.post("/api/v1/compute/runtime").json()["runtime"]["state"] == "installing"
    assert client.post("/api/v1/compute/runtime", json={"device": "cpu"}).status_code == 409
    assert client.post("/api/v1/compute/runtime/cancel").json()["runtime"]["state"] == "absent"
    assert client.delete("/api/v1/compute/runtime").status_code == 200
    assert client.get("/api/v1/compute/colab/usage").status_code == 409
    assert client.post("/api/v1/compute/colab/sign-in").json()["url"].startswith("https://accounts.google.com/")
    wrong = client.post("/api/v1/compute/colab/sign-in/complete", json={"code": "bad"})
    assert wrong.status_code == 400 and "expired" in wrong.json()["detail"]
    assert client.post("/api/v1/compute/colab/sign-in/complete", json={"code": " good "}).json()["account"]["connected"]
    assert client.get("/api/v1/compute/colab/usage").json() == {"usage": {"balance": 12.5}}
    assert client.post("/api/v1/compute/colab/consent", json={"accepted": True, "version": 7}).status_code == 409
    state = client.post("/api/v1/compute/colab/consent", json={"accepted": True, "version": 1}).json()
    assert state["consent"]["accepted_at"] and state["effective"]["backend"] == "colab"
    assert json.loads((desktop.compute.path).read_text())["colab_consent"]["version"] == 1
    assert client.post("/api/v1/compute/colab/sign-out").json()["account"]["connected"] is False


def test_another_web_site_cannot_change_the_setup(desktop, client):
    for headers in ({"Origin": "https://example.org"}, {"Sec-Fetch-Site": "cross-site"}):
        assert client.post("/api/v1/compute/colab/consent", json={"accepted": True}, headers=headers).status_code == 403
        assert client.post("/api/v1/compute/runtime", headers=headers).status_code == 403
    same = {"Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"}
    assert client.post("/api/v1/compute/colab/consent", json={"accepted": True}, headers=same).status_code == 200


def test_the_local_models_are_not_removed_under_a_running_job(desktop, client, synthetic_ct):
    script(desktop, total="slow")
    jid = submit(client, synthetic_ct, "total").json()["id"]
    deadline = time.monotonic() + 20
    while "local" not in desktop.compute.active and time.monotonic() < deadline: time.sleep(.02)
    assert client.delete("/api/v1/compute/runtime").status_code == 409
    assert client.post("/api/v1/compute/runtime").status_code == 409
    client.post(f"/api/v1/jobs/{jid}/cancel")
    wait_for(desktop, jid)
    deadline = time.monotonic() + 5
    while "local" in desktop.compute.active and time.monotonic() < deadline: time.sleep(.02)
    assert client.delete("/api/v1/compute/runtime").status_code == 200


def test_a_connected_account_without_consent_needs_only_the_conditions(desktop):
    runtime = desktop.compute.runtime
    connect(desktop)
    desktop.compute.save(colab_consent=None)
    runtime.state = "absent"
    assert desktop.compute.effective()["text"].endswith("Set up the local models, or connect a compute server, or accept the conditions for Google Colab.")
    runtime.capable, runtime.reason = False, "No graphics card."
    assert desktop.compute.effective()["text"].endswith("for Google Colab. Connect a compute server, or accept the conditions for Google Colab.")
    desktop.compute.account.connected = False
    assert desktop.compute.effective()["text"].endswith("is not connected. Connect a compute server or Google Colab.")


def test_damaged_settings_fall_back_to_the_defaults(desktop):
    desktop.compute.path.parent.mkdir(parents=True, exist_ok=True)
    for text in ("{", "[]", '{"backend":"moon","gpu":7}'):
        desktop.compute.path.write_text(text)
        assert desktop.compute.settings() == {"backend": "auto", "gpu": "T4", "colab_consent": None}


def test_the_admin_page_needs_no_password_in_the_desktop_app(desktop, client):
    """The guard of the window already keeps everybody else out."""
    assert client.get("/api/v1/admin/session").json() == {"password_set": False, "signed_in": True, "own_settings": True}
    assert client.get("/api/v1/admin/llm").json()["api_key_set"] is False
    refused = client.post("/api/v1/llm/draft-report", json=REPORT)
    assert refused.status_code == 409 and refused.json()["detail"].endswith("Set one on the Admin page.")
    change = {"base_url": "https://api.example.test/v1", "model": "m", "api_key": "synthetic-key-0123"}
    assert client.put("/api/v1/admin/llm", content=json.dumps(change), headers={"Content-Type": "text/plain"}).status_code in (415, 422)
    saved = client.put("/api/v1/admin/llm", json=change)
    assert saved.status_code == 200 and saved.json()["api_key_hint"] == "…0123" and "synthetic-key" not in saved.text
    assert is_private(desktop.llm.settings_path)
    assert client.get("/api/v1/llm/status").json()["own_settings"]
    refused = client.post("/api/v1/llm/draft-report", json=REPORT)
    assert refused.status_code == 403 and refused.json()["detail"].startswith("You have not approved this model")
    for method, path in (("post", "login"), ("put", "password"), ("post", "logout")):
        assert getattr(client, method)("/api/v1/admin/" + path, json={}).status_code == 404


# Server modes ---------------------------------------------------------------------------------------

def test_server_modes_have_no_compute_routes(portal):
    client = TestClient(portal.app)
    assert portal.compute is None
    assert client.get("/api/v1/compute").status_code == 404
    assert client.post("/api/v1/compute/runtime").status_code in {404, 405}


@pytest.mark.parametrize("mode", ["local", "ssh", "colab", "auto"])
def test_server_modes_keep_the_administrator_password(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("PORTAL_DATA", str(tmp_path / "jobs"))
    monkeypatch.setenv("WORKER_MODE", mode)
    monkeypatch.delenv("PORTAL_CONFIG_DIR", raising=False)
    spec = importlib.util.spec_from_file_location("server_portal", ROOT / "app.py")
    portal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(portal)
    client = TestClient(portal.app)
    assert client.get("/api/v1/admin/session").json() == {"password_set": False, "signed_in": False}
    assert client.get("/api/v1/llm/status").json() == {"configured": False, "model": None, "patient_data_approved": False}
    assert client.get("/api/v1/admin/llm").status_code == client.put("/api/v1/admin/llm", json={}).status_code == 409
    login = lambda password: client.post("/api/v1/admin/login", json={"password": password}).status_code
    assert login("synthetic password") == 409
    portal.llm.save(portal.llm.admin_path, hash_password("synthetic password"))
    assert client.get("/api/v1/admin/llm").status_code == 401
    monkeypatch.setattr("portal_llm.time.sleep", lambda _: None)
    assert login("wrong") == 401 and login("synthetic password") == 200
    assert client.get("/api/v1/admin/llm").status_code == client.post("/api/v1/admin/logout", json={}).status_code == 200
    assert client.get("/api/v1/admin/llm").status_code == 401


def server_job(portal, *models, **changes):
    job = portal.BASE / portal.new_job_id()
    (job / "input").mkdir(parents=True); (job / "output").mkdir()
    (job / "input/a").write_bytes(b"x")
    (job / "job.json").write_text(json.dumps({"id": job.name, "status": "queued", "created": time.time(), "models": list(models),
                                              "app_version": portal.__version__, **changes}))
    portal.save_metadata(job, input_manifest=portal.job_input_manifest(job))
    return job


def test_local_server_job_can_be_cancelled_and_retried(portal, monkeypatch):
    client = TestClient(portal.app)
    job = server_job(portal, "total", "body")
    runs = []
    def local(job, task, *args):
        runs.append(task)
        (job / "output" / f"{task}_RTSTRUCT.dcm").write_bytes(b"x")
        if runs == ["total"]: portal.request_stop(job)
    monkeypatch.setattr(portal, "run_local_task", local)
    portal.process(job)
    data = portal.metadata(job)
    assert runs == ["total"] and data["status"] == "cancelled" and data["partial_results"]
    assert client.get(f"/api/v1/jobs/{job.name}/result").status_code == 200
    assert "execution_backend" not in manifest_of(client, job.name)[0]["total"]
    assert client.post(f"/api/v1/jobs/{job.name}/retry").status_code == 202
    assert wait_for(portal, job.name)["status"] == "complete" and runs == ["total", "total", "body"]


def test_failed_local_job_offers_the_finished_models(portal, monkeypatch):
    client = TestClient(portal.app)
    job, broken = server_job(portal, "total", "body", "lung_vessels"), [True]
    def local(job, task, *args):
        (job / "output" / f"{task}_RTSTRUCT.dcm").write_bytes(b"x")
        if task == "body" and broken: raise RuntimeError("synthetic defect")
    monkeypatch.setattr(portal, "run_local_task", local)
    portal.process(job)
    data = portal.metadata(job)
    assert (data["status"], data["error"], data["partial_results"]) == ("failed", "synthetic defect", True)
    assert data["detail"].startswith("Failed before body, lung_vessels finished.") and "report_status" not in data
    models, manifest = manifest_of(client, job.name)
    assert {name: (model["outcome"], model.get("finished", True)) for name, model in models.items()} == {
        "total": ("rtstruct", True), "body": ("no_rtstruct", False), "lung_vessels": ("no_rtstruct", False)}
    assert "The job failed before these models finished: body, lung_vessels" in manifest["notes"]
    with zipfile.ZipFile(io.BytesIO(client.get(f"/api/v1/jobs/{job.name}/result").content)) as z:
        assert [name for name in z.namelist() if name.endswith(".dcm")] == ["total_RTSTRUCT.dcm"]
    broken.clear()
    assert client.post(f"/api/v1/jobs/{job.name}/retry").status_code == 202
    data = wait_for(portal, job.name)
    assert data["status"] == "complete" and not data["partial_results"] and data["error"] is None


def test_failed_job_keeps_its_first_error_when_packaging_fails_too(portal, monkeypatch):
    job = server_job(portal, "total", "body")
    def local(job, task, *args):
        if task == "body": raise RuntimeError("synthetic defect")
        (job / "output/total_RTSTRUCT.dcm").write_bytes(b"x")
    monkeypatch.setattr(portal, "run_local_task", local)
    monkeypatch.setattr(portal, "MAX_RESULT_BYTES", 0)
    portal.process(job)
    data = portal.metadata(job)
    assert data["status"] == "failed" and not data.get("partial_results")
    assert data["error"].startswith("synthetic defect\nThe finished results could not be packaged.")


def test_a_job_that_only_failed_to_package_does_not_become_complete(portal, monkeypatch):
    job = server_job(portal, "total")
    monkeypatch.setattr(portal, "run_local_task", lambda job, *args: (job / "output/total_RTSTRUCT.dcm").write_bytes(b"x"))
    package, calls = portal.finalize_results, []
    def once(*args):
        calls.append(args)
        if len(calls) == 1: raise OSError("disk full")
        return package(*args)
    monkeypatch.setattr(portal, "finalize_results", once)
    portal.process(job)
    data = portal.metadata(job)
    assert (data["status"], data["error"], len(calls)) == ("failed", "disk full", 1)


@pytest.mark.parametrize("home", [True, False])
def test_failed_ssh_job_brings_finished_results_home_or_keeps_them_on_the_worker(portal, monkeypatch, home):
    monkeypatch.setattr(portal, "WORKER_MODE", "ssh")
    job, calls = server_job(portal, "total", "body"), []
    monkeypatch.setattr(portal, "reset_task_output", lambda job, task, remote=None: None)
    monkeypatch.setattr(portal, "prepare_worker_job", lambda *args: None)
    monkeypatch.setattr(portal, "remove_worker_job", lambda *args, **kw: calls.append("remove"))
    def worker(job, remote, task, *args):
        if task == "body": raise RuntimeError("synthetic defect")
    monkeypatch.setattr(portal, "run_worker_task", worker)
    def retrieve(job, remote, task=None):
        calls.append("retrieve")
        if home: (job / "output/total_RTSTRUCT.dcm").write_bytes(b"x")
    monkeypatch.setattr(portal, "retrieve_worker_results", retrieve)
    portal.process(job)
    data = portal.metadata(job)
    assert (data["status"], data["error"]) == ("failed", "synthetic defect") and bool(data.get("partial_results")) is home
    assert calls == (["retrieve", "remove"] if home else ["retrieve"]) and bool(data.get("remote_results_retained")) is not home
    # A retry fetches again, also when the first attempt could not.
    home = True; calls.clear()
    monkeypatch.setattr(portal, "enqueue_jobs", lambda jobs: None)
    assert TestClient(portal.app).post(f"/api/v1/jobs/{job.name}/retry").status_code == 202
    portal.process(job)
    data = portal.metadata(job)
    assert calls == ["retrieve", "remove"] and data["status"] == "failed" and data["partial_results"]


def test_failed_ssh_job_fetches_the_record_of_a_model_that_found_nothing(portal, monkeypatch):
    monkeypatch.setattr(portal, "WORKER_MODE", "ssh")
    job, calls = server_job(portal, "lung_nodules", "body"), []
    monkeypatch.setattr(portal, "reset_task_output", lambda job, task, remote=None: None)
    monkeypatch.setattr(portal, "prepare_worker_job", lambda *args: None)
    monkeypatch.setattr(portal, "remove_worker_job", lambda *args, **kw: calls.append("remove"))
    monkeypatch.setattr(portal, "retrieve_worker_results", lambda *args: calls.append("retrieve"))
    def worker(job, remote, task, *args):
        raise RuntimeError("synthetic defect" if task == "body" else "empty prediction: no RTSTRUCT created")
    monkeypatch.setattr(portal, "run_worker_task", worker)
    portal.process(job)
    data = portal.metadata(job)
    assert calls == ["retrieve", "remove"] and data["no_structures_found"] == ["lung_nodules"] and data["partial_results"]


def test_a_model_that_fails_when_it_runs_again_is_not_finished(portal, monkeypatch):
    """After a restart a model without a file runs again, for example one that had found nothing."""
    job = server_job(portal, "lung_nodules", "body", completed_models=["lung_nodules"], empty_models=["lung_nodules"])
    def local(*args): raise RuntimeError("synthetic defect")
    monkeypatch.setattr(portal, "run_local_task", local)
    portal.process(job)
    data = portal.metadata(job)
    assert data["status"] == "failed" and data["completed_models"] == data["empty_models"] == [] and not data.get("partial_results")


@pytest.mark.parametrize("count", [0, 3])
def test_restart_of_an_ssh_job_forgets_or_fetches_what_was_on_the_worker(portal, monkeypatch, count):
    monkeypatch.setattr(portal, "WORKER_MODE", "ssh")
    job, calls = server_job(portal, "total", "lung_nodules", "body", status="processing", current_task="body", recovery_count=count,
                            completed_models=["total", "lung_nodules"], empty_models=["lung_nodules"]), []
    monkeypatch.setattr(portal, "stop_remote_task", lambda remote, task: calls.append(f"stop {task}"))
    monkeypatch.setattr(portal, "answers", lambda command, timeout: calls.append("delete"))
    monkeypatch.setattr(portal, "remove_worker_job", lambda *args, **kw: calls.append("remove"))
    def retrieve(job, remote, task=None):
        calls.append("retrieve")
        (job / "output/total_RTSTRUCT.dcm").write_bytes(b"x")
    monkeypatch.setattr(portal, "retrieve_worker_results", retrieve)
    monkeypatch.setattr(portal, "enqueue_jobs", lambda jobs, **kw: None)
    portal.recover_interrupted_jobs()
    data = portal.metadata(job)
    assert data["recovery_count"] == count + 1
    if count:
        assert calls == ["stop body", "retrieve", "remove"] and data["status"] == "failed" and data["partial_results"]
        assert "recovery limit" in data["error"] and data["completed_models"] == ["total", "lung_nodules"]
    else:
        assert calls == ["stop body", "delete"] and data["status"] == "queued" and data["completed_models"] == ["lung_nodules"]


@pytest.mark.parametrize("finished", [True, False])
def test_cancelled_ssh_job_brings_finished_results_home(portal, monkeypatch, finished):
    monkeypatch.setattr(portal, "WORKER_MODE", "ssh")
    job, calls = server_job(portal, "total", "body"), []
    monkeypatch.setattr(portal, "reset_task_output", lambda job, task, remote=None: None)
    monkeypatch.setattr(portal, "prepare_worker_job", lambda *args: None if finished else portal.request_stop(job))
    monkeypatch.setattr(portal, "remove_worker_job", lambda *args, **kw: calls.append("remove"))
    monkeypatch.setattr(portal, "run_worker_task", lambda job, remote, task, *args: portal.request_stop(job))
    def retrieve(job, remote, task=None):
        calls.append("retrieve")
        (job / "output/total_RTSTRUCT.dcm").write_bytes(b"x")
    monkeypatch.setattr(portal, "retrieve_worker_results", retrieve)
    portal.process(job)
    data = portal.metadata(job)
    assert data["status"] == "cancelled" and bool(data.get("partial_results")) is finished
    assert calls == (["retrieve", "remove"] if finished else ["remove"])


@pytest.mark.parametrize("mode", ["auto", "colab"])
def test_orchestrated_colab_jobs_cannot_be_cancelled_once_they_run(portal, monkeypatch, mode):
    monkeypatch.setattr(portal, "WORKER_MODE", mode)
    client = TestClient(portal.app)
    job = server_job(portal, "total", status="processing")
    response = client.post(f"/api/v1/jobs/{job.name}/cancel")
    assert response.status_code == 409 and "Colab orchestrator" in response.json()["detail"]
    assert not portal.metadata(job).get("cancel_requested")


@pytest.mark.parametrize("changes,status", [(dict(status="complete"), 409), (dict(status="failed"), 409),
    (dict(status="staging"), 409), (dict(status="processing", tool="prostate_sbrt_crop"), 409), (dict(status="cancelled"), 202)])
def test_cancel_answers_for_other_states(portal, changes, status):
    job = server_job(portal, "total", **changes)
    client = TestClient(portal.app)
    assert client.post(f"/api/v1/jobs/{job.name}/cancel").status_code == status
    assert client.post("/api/v1/jobs/missing/cancel").status_code == 404
    assert portal.metadata(job)["status"] == changes["status"]


def test_retry_forgets_models_whose_results_it_deleted(portal, monkeypatch):
    """The old record made an unfinished model look finished, and auto mode then read it as an empty prediction."""
    job = server_job(portal, "total", "body", status="failed", completed_models=["total"])
    (job / "output/total_RTSTRUCT.dcm").write_bytes(b"x")
    monkeypatch.setattr(portal, "enqueue_jobs", lambda jobs: None)
    assert TestClient(portal.app).post(f"/api/v1/jobs/{job.name}/retry").status_code == 202
    assert portal.metadata(job)["completed_models"] == []
