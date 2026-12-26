"""The compute server over HTTP with a small stand-in for the models: transfer, queue, hostile input and clean-up."""
import errno
import functools
import gzip
import hashlib
import io
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from pathlib import Path

import pytest
import requests
import uvicorn
import yaml

import compute_job
import compute_server
from dicom_deidentify import deidentify_series
from platform_support import process_identity
from rtseg_version import __version__

ROOT = Path(__file__).parents[1]
KEY = "a-key-of-the-tests-0123456789"
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="The compute server runs in a Linux container")

RUN_TASK = r'''
import json, os, subprocess, sys, time
from pathlib import Path
job, task = Path(sys.argv[1]), sys.argv[2]
work, weights = job / "external" / task, Path(os.environ["TOTALSEG_WEIGHTS_PATH"])
work.mkdir(parents=True)
(weights / f"Dataset_{task}").mkdir(exist_ok=True)
print(json.dumps({"images": sorted(path.name for path in (job / "input").iterdir()), "environment": dict(os.environ),
                  "settings": json.loads(Path(os.environ["TOTALSEG_HOME_DIR"], "config.json").read_text())}), flush=True)
if task == "total":  # Runs until it is stopped, with a model in a session of its own, like run_task.py.
    model = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
    (job / "pids").write_text(json.dumps([os.getpid(), model.pid]))
    time.sleep(600)
if task == "teeth":
    sys.exit("The model failed.")
(work / "prediction.nii.gz").touch()
if task == "lung_nodules":
    sys.exit("The model found nothing.")
(job / "output" / f"{task}_RTSTRUCT.dcm").write_bytes(os.urandom(5 * 1024 ** 2))
(job / "output" / f"{task}_RTSTRUCT.dcm.orientation.json").write_text("{}")
'''


class Client:
    def __init__(self, url, app):
        self.url, self.app = f"{url}/compute/v1", app
        self.http = requests.Session()
        self.http.headers["Authorization"] = f"Bearer {KEY}"

    def ask(self, method, path="", **options):
        return self.http.request(method, self.url + path, timeout=30, allow_redirects=False, **options)

    def refused(self, method, path, **options):
        answer = self.ask(method, path, **options)
        body = answer.json()
        assert set(body) == {"detail", "code"} and body["detail"].endswith(".")
        return answer.status_code, body["code"]

    def upload(self, archive, tasks, name=None):
        job = f"/jobs/{name or uuid.uuid4().hex}"
        parts, manifest = split(archive, tasks)
        assert self.ask("PUT", job, json=manifest).status_code == 201
        for entry, content in zip(manifest["parts"], parts):
            assert self.ask("PUT", f"{job}/parts/{entry['name']}", data=content).status_code == 204
        assert self.ask("POST", f"{job}/start").json() == {"started": True}
        return job

    def status(self, job, offsets=None):
        answer = self.ask("POST", f"{job}/status", json={"offsets": offsets or {}})
        assert answer.status_code == 200, answer.text
        return answer.json()

    def wait(self, job, condition, seconds=30):
        deadline = time.monotonic() + seconds
        while not condition(answer := self.status(job)):
            assert time.monotonic() < deadline, answer
            time.sleep(0.1)
        return answer

    def wait_ready(self):
        deadline = time.monotonic() + 30
        while not self.ask("GET").json()["ready"]:
            assert time.monotonic() < deadline
            time.sleep(0.1)

    def finished(self, job):
        return self.wait(job, lambda answer: answer["state"] and answer["state"]["phase"] in ("finished", "failed"))["state"]

    def pids(self, job):
        """The processes of the endless model."""
        path = self.folder(job) / "work/job/pids"
        self.wait(job, lambda answer: path.is_file() and path.stat().st_size)
        return json.loads(path.read_text())

    def folder(self, job):
        return self.app.state.server.folder / job.rsplit("/", 1)[1]


def split(archive, tasks):
    parts = [archive[start:start + compute_server.PART_BYTES] for start in range(0, len(archive), compute_server.PART_BYTES)]
    return parts, {"tasks": tasks, "sha256": hashlib.sha256(archive).hexdigest(), "parts": [
        {"name": f"part-{index:05d}", "size": len(part), "sha256": hashlib.sha256(part).hexdigest()}
        for index, part in enumerate(parts)]}


def pack(*entries):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in entries:
            archive.writestr(name if isinstance(name, zipfile.ZipInfo) else zipfile.ZipInfo(name), content)
    return buffer.getvalue()


def gone(pid):
    return (process_identity(pid) or "Z")[0] == "Z"


@pytest.fixture
def program(tmp_path, monkeypatch):
    """The files that a job process uses, with the stand-ins for run_task.py and TotalSegmentator."""
    root = tmp_path / "app"
    (root / "totalsegmentator").mkdir(parents=True)
    for name in ("compute_job", "colab_vm_worker", "local_runtime", "platform_support", "run_totalsegmentator", "job_progress"):
        shutil.copy(ROOT / f"{name}.py", root)
    (root / "run_task.py").write_text(RUN_TASK)
    (root / "totalsegmentator/__init__.py").touch()
    (root / "totalsegmentator/map_tasks_config.py").write_text("TASK_ID_WEIGHTS_CONFIGS = " + repr({
        **{number: {"foldername": f"Dataset_{task}"} for number, task in enumerate(("body", "teeth", "total", "lung_nodules"))},
        **{name: {"rel_path": "lightning_models", "foldername": name} for name in ("body_stats", "cut_off")}}))
    monkeypatch.setattr(compute_server, "APP_ROOT", root)
    monkeypatch.setenv("RTSEG_DEVICE", "cpu")
    monkeypatch.setenv("RTSEG_COMPUTE_KEY", KEY)
    monkeypatch.setattr(compute_server, "check_machine", lambda: ({"name": "Test GPU", "memory_mb": 8192}, None))
    monkeypatch.setattr(compute_server, "RESERVE_BYTES", 0)
    return root


@pytest.fixture
def client(tmp_path, program):
    data = tmp_path / "data"
    data.mkdir()
    app = compute_server.create_app(data, compute_server.access_key(data))
    server = uvicorn.Server(uvicorn.Config(app, port=0, access_log=False, log_level="warning", ws="none"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        assert thread.is_alive()
        time.sleep(0.01)
    connection = Client(f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}", app)
    yield connection
    connection.http.close()
    server.should_exit = True
    thread.join(30)
    assert not thread.is_alive() and not list((data / "jobs").iterdir())


@pytest.fixture
def images(synthetic_ct):
    entries = []
    deidentify_series(synthetic_ct, lambda name, content: entries.append((f"job/input/{name}", content)))
    # Noise makes a second part.
    return pack(*entries, ("job/input/900000.dcm", os.urandom(compute_server.PART_BYTES)))


def test_two_models_from_the_upload_to_the_results(client, images, caplog):
    caplog.set_level(logging.INFO)
    client.wait_ready()
    about = client.ask("GET").json()
    assert about == {"service": "rtsegmentator-compute", "protocol": 1, "version": __version__, "ready": True,
                     "problem": None, "gpu": {"name": "Test GPU", "memory_mb": 8192},
                     "tasks": sorted(compute_server.TASKS), "queue": {"running": 0, "waiting": 0}}
    job, (parts, manifest) = f"/jobs/{uuid.uuid4().hex}", split(images, ["body", "teeth"])
    assert len(parts) == 2
    assert [client.ask("PUT", job, json=manifest).status_code for _ in range(2)] == [201, 200]
    for entry, content in zip(manifest["parts"], parts):
        assert [client.ask("PUT", f"{job}/parts/{entry['name']}", data=content).status_code for _ in range(2)] == [204, 204]
    assert [client.ask("POST", f"{job}/start").json() for _ in range(2)] == [{"started": True}] * 2
    assert client.refused("PUT", f"{job}/parts/part-00000", data=parts[0]) == (409, "conflict")

    state = client.finished(job)
    assert state["phase"] == "finished" and state["code"] is None
    assert [state["tasks"][task]["status"] for task in ("body", "teeth")] == ["done", "failed"]
    assert "The model failed." in state["tasks"]["teeth"]["error"]
    logs = client.status(job)["logs"]
    assert "body" not in client.status(job, {"body": logs["body"]["offset"]})["logs"]
    seen = json.loads(logs["body"]["text"])
    assert seen["images"] == [f"{index:06d}.dcm" for index in range(1, 13)] + ["900000.dcm"]
    assert seen["settings"]["send_usage_stats"] is False
    environment, folder = seen["environment"], client.folder(job)
    assert KEY not in json.dumps(environment)
    assert environment["RTSEG_DEVICE"] == "cpu" and environment["RTSEG_SCRATCH_ROOT"] == str(folder / "scratch")
    assert environment["TOTALSEG_WEIGHTS_PATH"] == str(folder.parents[1] / "weights")

    files = state["tasks"]["body"]["files"]
    assert [file["name"] for file in files] == ["body_RTSTRUCT.dcm", "body_RTSTRUCT.dcm.orientation.json"]
    assert len(files[0]["parts"]) == 2
    for index, file in enumerate(files):
        packed = b""
        for number, part in enumerate(file["parts"]):
            content = client.ask("GET", f"{job}/out/body-{index}-{number:05d}").content
            assert (len(content), hashlib.sha256(content).hexdigest()) == (part["size"], part["sha256"])
            packed += content
        assert hashlib.sha256(gzip.decompress(packed)).hexdigest() == file["sha256"]
    assert client.refused("GET", f"{job}/out/body-0-00002") == (404, "input")

    assert [client.ask("DELETE", job).status_code for _ in range(2)] == [204, 204]
    assert not folder.exists()
    for method, path in (("POST", "/start"), ("POST", "/status"), ("GET", "/out/body-0-00000"), ("PUT", "/parts/part-00000")):
        assert client.refused(method, job + path, json={"offsets": {}}) == (404, "unknown_job")
    assert KEY not in caplog.text and "deleted: finished, body done, teeth failed\n" in caplog.text


def test_the_next_job_starts_when_the_running_one_is_deleted(client, images):
    first, second, third = (client.upload(images, tasks) for tasks in (["total"], ["body"], ["body"]))
    pids = client.pids(first)
    assert client.status(first)["alive"] and "tail" not in client.status(first)
    waiting = client.status(third)
    assert waiting["alive"] and (waiting["state"]["phase"], waiting["state"]["position"]) == ("queued", 2)
    assert waiting["state"]["tasks"] == {"body": {"status": "waiting"}}
    assert client.ask("GET").json()["queue"] == {"running": 1, "waiting": 2}
    assert not any(map(gone, pids))
    assert client.ask("DELETE", first).status_code == 204
    assert all(map(gone, pids)) and not client.folder(first).exists()
    client.wait(second, lambda answer: answer["state"] and answer["state"]["phase"] != "queued")
    assert client.ask("DELETE", second).status_code == 204
    assert client.finished(third)["tasks"]["body"]["status"] == "done"


def test_a_crashed_job_is_reported_and_leaves_no_model_behind(client, images):
    first, second = client.upload(images, ["total"]), client.upload(images, ["body"])
    pids = client.pids(first)
    client.app.state.server.current.process.kill()
    assert client.finished(second)["phase"] == "finished"
    assert all(map(gone, pids))
    answer = client.status(first)
    assert not answer["alive"] and answer["state"]["phase"] == "running" and "tail" in answer


def test_a_job_that_cannot_start_does_not_block_the_next_one(client, images, monkeypatch):
    launch = compute_server.Job.launch

    def fail_once(job):
        monkeypatch.setattr(compute_server.Job, "launch", launch)
        raise OSError(errno.EAGAIN, "Resource temporarily unavailable")
    monkeypatch.setattr(compute_server.Job, "launch", fail_once)
    first, second = client.upload(images, ["body"]), client.upload(images, ["body"])
    assert client.finished(second)["phase"] == "finished"
    answer = client.status(first)
    assert (answer["state"], answer["alive"]) == (None, False)


def test_an_abandoned_job_is_stopped_and_deleted(client, images, monkeypatch):
    job = client.upload(images, ["total"])
    pids, folder = client.pids(job), client.folder(job)
    monkeypatch.setattr(compute_server, "ABANDONED_SECONDS", 1)
    for _ in range(20):
        assert client.status(job)["alive"]
        time.sleep(0.1)
    deadline = time.monotonic() + 20
    while folder.exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not folder.exists() and all(map(gone, pids))
    assert client.refused("POST", f"{job}/start") == (404, "unknown_job")


def test_damaged_and_missing_parts(client, images):
    job, (parts, manifest) = f"/jobs/{uuid.uuid4().hex}", split(images, ["body"])
    assert client.ask("PUT", job, json=manifest).status_code == 201
    assert client.refused("PUT", job, json={**manifest, "tasks": ["teeth"]}) == (409, "conflict")
    first = f"{job}/parts/part-00000"
    for content in (parts[0][:-1], parts[0][:-1] + bytes([parts[0][-1] ^ 1]), parts[0] + b"x", iter([parts[0], b"x" * 10 ** 6]), b""):
        assert client.refused("PUT", first, data=content) == (422, "damaged")
    assert client.ask("POST", f"{job}/start").json() == {"bad": ["part-00000", "part-00001"]}
    assert client.ask("PUT", first, data=iter([parts[0][:1000], parts[0][1000:]])).status_code == 204
    assert client.refused("PUT", first, data=b"damaged") == (422, "damaged")  # The good copy stays.
    assert client.ask("POST", f"{job}/start").json() == {"bad": ["part-00001"]}
    for part in ("part-00002", "manifest.json", "..", "%2e%2e%2fmanifest.json"):
        assert client.refused("PUT", f"{job}/parts/{part}", data=b"x")[0] in (400, 404)
    assert sorted(path.name for path in client.folder(job).iterdir()) == ["manifest.json", "part-00000"]


def test_a_full_disk_during_the_upload(client, images, monkeypatch):
    job, (parts, manifest) = f"/jobs/{uuid.uuid4().hex}", split(images, ["body"])

    def fail(*_, code):
        raise OSError(code, os.strerror(code))
    with monkeypatch.context() as disk:
        disk.setattr(compute_server, "write_json", functools.partial(fail, code=errno.ENOSPC))
        assert client.refused("PUT", job, json=manifest) == (507, "disk_full")
    assert client.ask("PUT", job, json=manifest).status_code == 201
    with monkeypatch.context() as disk:
        disk.setattr(Path, "write_bytes", functools.partial(fail, code=errno.ENOSPC))
        assert client.refused("PUT", f"{job}/parts/part-00000", data=parts[0]) == (507, "disk_full")
    assert client.ask("PUT", f"{job}/parts/part-00000", data=parts[0]).status_code == 204
    monkeypatch.setattr(Path, "write_bytes", functools.partial(fail, code=errno.EIO))
    assert client.refused("PUT", f"{job}/parts/part-00000", data=parts[0]) == (500, "internal")


def test_only_the_right_key_opens_the_server(client):
    root = client.url.removesuffix("/compute/v1")
    assert requests.get(f"{root}/healthz", timeout=30).json() == {"status": "ok"}
    job = f"/jobs/{uuid.uuid4().hex}"
    for key in (None, "", "Bearer", "Bearer ", KEY, f"Bearer {KEY[:-1]}", f"Bearer {KEY}x", f"Basic {KEY}", "Bearer \xe9"):
        for method, path in (("GET", ""), ("PUT", job), ("PUT", f"{job}/parts/part-00000"), ("POST", f"{job}/start"),
                             ("POST", f"{job}/status"), ("GET", f"{job}/out/body-0-00000"), ("DELETE", job)):
            answer = requests.request(method, client.url + path, timeout=30, data=b"x" * 5 * 1024 ** 2 if method == "PUT" else None,
                                      headers={} if key is None else {"Authorization": key.encode("latin-1")})
            assert (answer.status_code, answer.json()["code"]) == (401, "unauthorized"), (key, method, path)
    for path in ("/docs", "/redoc", "/openapi.json", "/", "/compute/v1/"):
        answer = requests.get(root + path, timeout=30, allow_redirects=False)
        assert answer.status_code == 404 and answer.json()["code"] == "input"
        assert not {"location", "set-cookie", "access-control-allow-origin"} & set(answer.headers)


def test_invalid_descriptions_of_a_job(client, monkeypatch):
    _, manifest = split(b"x" * 100, ["body"])
    part, job = manifest["parts"][0], f"/jobs/{uuid.uuid4().hex}"
    for name in ("0" * 31, "0" * 33, "A" * 32, "g" * 32, "..", "%2e%2e%2f" + "0" * 32, "0" * 32 + "%0a"):
        assert client.refused("PUT", f"/jobs/{name}", json=manifest)[0] in (400, 404)
    for change in ({"parts": []}, {"parts": {}}, {"parts": None}, {"parts": [part, part]}, {"parts": [7]}, {"tasks": []},
                   {"tasks": "body"}, {"tasks": ["body", "body"]}, {"tasks": [["body"]]}, {"tasks": ["../body"]},
                   {"tasks": ["not_a_model"]}, {"tasks": ["tissue_types"]}, {"sha256": "0" * 63}, {"sha256": None},
                   *({"parts": [{**part, **wrong}]} for wrong in (
                       {"name": "../part-00000"}, {"name": "part-00001"}, {"size": 0}, {"size": -1}, {"size": "100"},
                       {"size": True}, {"size": 4 * 1024 ** 2 + 1}, {"sha256": "x" * 64}, {"path": "/etc"}))):
        assert client.refused("PUT", job, json={**manifest, **change}) == (400, "input"), change
    for content in (b"", b"[]", b"\xff", b"[" * 100_000):
        assert client.refused("PUT", job, data=content) == (400, "input")
    assert client.refused("PUT", job, data=b" " * (compute_server.MAX_JSON_BYTES + 1)) == (413, "too_large")
    with monkeypatch.context() as limits:
        limits.setattr(compute_server, "MAX_BYTES", 99)
        assert client.refused("PUT", job, json=manifest) == (413, "too_large")
    with monkeypatch.context() as limits:
        limits.setattr(compute_server, "RESERVE_BYTES", 2 ** 60)
        assert client.refused("PUT", job, json=manifest) == (507, "disk_full")
    assert not list(client.app.state.server.folder.iterdir())
    assert client.ask("PUT", job, json=manifest).status_code == 201
    with monkeypatch.context() as limits:  # Enough for this job alone, but not for two.
        size = sum(part["size"] for part in manifest["parts"])
        limits.setattr(compute_server.shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(8 * size, 0, 7 * size))
        assert client.refused("PUT", "/jobs/" + "f" * 32, json=manifest) == (507, "disk_full")
    for content in (b"", b"{}", b'{"offsets": []}', b'{"offsets": {"body": -1}}', b'{"offsets": {"body": "0"}}'):
        assert client.refused("POST", f"{job}/status", data=content) == (400, "input")
    for name in ("manifest.json", "..%2fmanifest.json", "%2e%2e%2fmanifest.json", "body-0-00000%00", "worker.log"):
        assert client.refused("GET", f"{job}/out/{name}")[0] == 404


def test_an_archive_with_a_program_is_refused(client, program):
    job = client.upload(pack(("job/input/000001.dcm", b"x"), ("app/run_task.py", b"raise SystemExit")), ["body"])
    state = client.finished(job)
    assert state["phase"] == "failed" and "not one image series" in state["error"]
    assert not list(client.folder(job).glob("work/**/*")) and (program / "run_task.py").read_text() == RUN_TASK


def entry(name, **fields):
    info = zipfile.ZipInfo(name)
    for field, value in fields.items():
        setattr(info, field, value)
    return info


@pytest.mark.parametrize("entries", [
    [], ["job/input/../../../evil.dcm"], ["/job/input/000001.dcm"], ["job/input/sub/000001.dcm"], ["job/input/"],
    ["job/input/run_task.py"], ["job/input/000001.dcm\n"], ["job\\input\\000001.dcm"], ["job/job.json"], ["JOB/input/000001.dcm"],
    ["job/input/\u0660\u0660\u0660\u0660\u0660\u0661.dcm"], ["job/input/000001.dcm", "job/input/000001.dcm"],
    [entry("job/input/000001.dcm", external_attr=(stat.S_IFLNK | 0o777) << 16)],
    [entry("job/input/000001.dcm", external_attr=(stat.S_IFIFO | 0o600) << 16)],
    [entry("job/input/000001.dcm", compress_type=zipfile.ZIP_LZMA)],
    [f"job/input/{index:06d}.dcm" for index in range(4)]])
@pytest.mark.filterwarnings("ignore:Duplicate name")
def test_only_images_are_unpacked(tmp_path, monkeypatch, entries):
    monkeypatch.setattr(compute_job, "MAX_FILES", 3)
    monkeypatch.setattr(compute_job, "RESERVE_BYTES", 0)
    root = tmp_path / "jobs/one"
    root.mkdir(parents=True)
    (root / "manifest.json").write_text('{"tasks": ["body"]}')
    with zipfile.ZipFile(io.BytesIO(pack(*((name, b"../../evil") for name in entries)))) as archive:
        with pytest.raises(RuntimeError, match="not one image series"):
            compute_job.Job(root).extract(archive)
    assert [path.name for path in tmp_path.rglob("*")] == ["jobs", "one", "manifest.json"]


@pytest.mark.parametrize("limit, message", [("MAX_BYTES", "not one image"), ("MAX_FILE_BYTES", "not one image"), (None, "disk space")])
def test_unpacked_size_is_limited(tmp_path, monkeypatch, limit, message):
    monkeypatch.setattr(compute_job, "RESERVE_BYTES", 0 if limit else 2 ** 60)
    if limit:
        monkeypatch.setattr(compute_job, limit, 10 ** 6)
    root = tmp_path / "jobs/one"
    root.mkdir(parents=True)
    (root / "manifest.json").write_text('{"tasks": ["body"]}')
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("job/input/000001.dcm", bytes(2 * 10 ** 6))
    assert len(buffer.getvalue()) < 10 ** 4
    with zipfile.ZipFile(buffer) as archive, pytest.raises(RuntimeError, match=message):
        compute_job.Job(root).extract(archive)


def test_only_complete_weights_that_this_version_uses_stay(client, images):
    weights = client.app.state.server.folder.parent / "weights"
    for name in ("Dataset_body", "Dataset_teeth", "Dataset_of_an_older_version", "lightning_models/body_stats",
                 "lightning_models/cut_off", "new/Dataset_teeth", "__MACOSX"):
        (weights / name).mkdir(parents=True)
    for name in ("Dataset_body", "Dataset_of_an_older_version", "lightning_models/body_stats", "new/Dataset_teeth"):
        (weights / name / compute_job.COMPLETE).touch()
    (weights / "tmp_download_file.zip").touch()
    client.finished(client.upload(images, ["body"]))  # A later run, even a failed one, keeps what is complete.
    assert {str(path.relative_to(weights)) for path in weights.rglob("*") if path.is_dir()} == {
        "Dataset_body", "lightning_models", "lightning_models/body_stats"}


def test_a_restart_deletes_the_jobs_and_keeps_the_key(tmp_path, monkeypatch):
    monkeypatch.delenv("RTSEG_COMPUTE_KEY", raising=False)
    key = compute_server.access_key(tmp_path)
    assert re.fullmatch(r"[\w-]{43}", key) and stat.S_IMODE((tmp_path / "access-key").stat().st_mode) == 0o600
    for name in ("jobs/one/work", "weights/Dataset_body"):
        (tmp_path / name).mkdir(parents=True)
    compute_server.Server(tmp_path)
    assert not list((tmp_path / "jobs").iterdir()) and (tmp_path / "weights/Dataset_body").is_dir()
    assert compute_server.access_key(tmp_path) == key
    (tmp_path / "access-key").write_text("\n")  # An empty key would let everybody in.
    assert len(compute_server.access_key(tmp_path)) == 43
    monkeypatch.setenv("RTSEG_COMPUTE_KEY", KEY)
    assert compute_server.access_key(tmp_path) == KEY
    for bad in ("x" * 19, "x" * 19 + " ", "ż" * 30):
        monkeypatch.setenv("RTSEG_COMPUTE_KEY", bad)
        with pytest.raises(SystemExit, match="at least 20 characters"):
            compute_server.access_key(tmp_path)


def test_a_server_without_a_usable_gpu_says_why(monkeypatch):
    monkeypatch.setattr(compute_job, "DEVICE", "gpu")
    monkeypatch.setattr(compute_job, "nvidia_cards", lambda: [])
    assert compute_job.check_machine() == (None, compute_job.NO_GPU) and "--gpus" in compute_job.NO_GPU
    monkeypatch.setattr(compute_job, "nvidia_cards", lambda: None)
    assert compute_job.check_gpu() == (None, compute_job.SILENT_DRIVER)
    monkeypatch.setattr(compute_job, "nvidia_cards", lambda: [{}])
    monkeypatch.setattr(compute_job, "PROBE", "raise RuntimeError('no kernel image is available')")
    assert compute_job.check_gpu() == (None, "PyTorch cannot use the GPU of the compute server. "
                                             "RuntimeError: no kernel image is available")
    monkeypatch.setattr(compute_job, "PROBE", 'print(\'{"name": "Small", "memory_mb": 4096}\')')
    assert "has 4 GB of memory" in compute_job.check_gpu()[1]
    monkeypatch.setattr(compute_job, "PROBE", 'print(\'{"name": "Large", "memory_mb": 11011}\')')
    for size, answer in ((2 ** 33, ({"name": "Large", "memory_mb": 11011}, None)), (2 ** 26, (None, compute_job.SMALL_SHARED_MEMORY))):
        monkeypatch.setattr(compute_job.shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(size, 0, size))
        assert compute_job.check_machine() == answer


def test_a_lost_gpu_fails_the_job_and_shows_in_the_description(client, images, monkeypatch, program):
    source = (program / "compute_job.py").read_text()
    (program / "compute_job.py").write_text(source.replace("    Job(Path(", "    check_machine = lambda: (None, 'Lost.')\n    Job(Path("))
    client.wait_ready()
    monkeypatch.setattr(compute_server, "check_machine", lambda: (None, "Lost."))
    state = client.finished(job := client.upload(images, ["body"]))
    assert (state["phase"], state["code"], state["error"]) == ("failed", "no_gpu", "Lost.")
    client.wait(job, lambda answer: client.ask("GET").json()["problem"])
    about = client.ask("GET").json()
    assert (about["ready"], about["problem"], about["gpu"]) == (False, "Lost.", None)


def test_compose_file_and_key_command(tmp_path):
    compose = yaml.safe_load((ROOT / "compose.compute.yaml").read_text())["services"]["compute"]
    assert compose["image"] == f"ghcr.io/kstawiski/rtsegmentator:{__version__.rpartition('.')[0]}"
    assert compose["command"] == ["compute"] and compose["ports"] == ["${COMPUTE_BIND:-127.0.0.1}:8090:8090"]
    script = ROOT / "docker/rtseg-compute-key"
    assert os.access(script, os.X_OK)
    result = subprocess.run([script], env={**os.environ, "RTSEG_COMPUTE_KEY": KEY}, capture_output=True, text=True, check=True)
    assert result.stdout == KEY + "\n"


def test_the_guide_explains_the_messages_that_the_server_sends():
    source = "".join((ROOT / f"{name}.py").read_text() for name in ("compute_server", "compute_job", "colab_vm_worker"))
    source = re.sub(r'"\s*f?"', "", source).replace("{self.machine}", compute_job.Job.machine)
    table = (ROOT / "docs/compute-server.md").read_text().partition("## Messages")[2]
    messages = re.findall(r"^\| ([A-Z][^|`]+) \|", table, re.M)[1:]
    assert len(messages) == 12 and [message for message in messages if message not in source] == []
