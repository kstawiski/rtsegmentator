"""What the portal needs from the operating system, checked on Linux, macOS and Windows with real processes and files."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import zipfile

from fastapi.testclient import TestClient
import nibabel as nib
import numpy as np
import pydicom
import pytest

import platform_support as support
from platform_support import WINDOWS
from rtseg_version import __version__
from system_helpers import is_private

ROOT = Path(__file__).parents[1]
# A user's folder can hold spaces and letters outside the Windows code page.
FOLDER = "Zażółć gęślą jaźń"

MODEL = '''
import os, subprocess, sys, tempfile, time
from pathlib import Path
options = dict(zip(sys.argv[1::2], sys.argv[2::2]))
folder = Path(os.environ["STUB_FOLDER"])
(folder / "arguments.txt").write_text(" ".join(sys.argv[1:]), encoding="utf-8")
(folder / "scratch.txt").write_text(tempfile.gettempdir(), encoding="utf-8")
if os.environ.get("STUB_HANG"):
    # As nnU-Net does, start a worker that does not end by itself.
    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    (folder / "pids.partial").write_text(f"{os.getpid()} {worker.pid}")
    os.replace(folder / "pids.partial", folder / "pids.txt")
    time.sleep(120)
import nibabel as nib
import numpy as np
print("Predicting… 100%", flush=True)
image = nib.load(options["-i"])
mask = np.zeros(image.shape, dtype=np.uint8)
mask[8:20, 10:24, 3:9] = 1
nib.save(nib.Nifti1Image(mask, image.affine), options["-o"])
'''


def eventually(condition, seconds=20):
    deadline = time.monotonic() + seconds
    while not (result := condition()):
        assert time.monotonic() < deadline, "Timed out"
        time.sleep(.02)
    return result


def running(pid, started):
    stat = support.process_identity(pid)
    return bool(stat and stat[0] != "Z" and stat[2] == started)


@pytest.fixture
def model_job(tmp_path, monkeypatch, synthetic_ct, request):
    """A job in the portal and a stand-in for TotalSegmentator that the real run_task.py finds and runs."""
    folder = tmp_path / FOLDER
    package = folder / "python/totalsegmentator"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "map_to_binary.py").write_text('class_map = {"total": {1: "spleen", 2: "liver"}}\n')
    (folder / "model.py").write_text(MODEL, encoding="utf-8")
    if WINDOWS:
        (folder / "TotalSegmentator.cmd").write_text('@"%STUB_PYTHON%" "%~dp0model.py" %*\n')
    else:
        (folder / "TotalSegmentator").write_text('#!/bin/sh\nexec "$STUB_PYTHON" "$STUB_FOLDER/model.py" "$@"\n')
        (folder / "TotalSegmentator").chmod(0o755)
    monkeypatch.setenv("STUB_PYTHON", sys.executable)
    monkeypatch.setenv("STUB_FOLDER", str(folder))
    monkeypatch.setenv("PATH", str(folder) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("PYTHONPATH", str(folder / "python"))
    portal = request.getfixturevalue("portal")
    monkeypatch.setattr(portal, "TASK_MONITOR_SECONDS", .05)
    job = folder / "jobs" / portal.new_job_id()
    job.mkdir(parents=True)
    (job / "output").mkdir()
    synthetic_ct.rename(job / "input")
    (job / "job.json").write_text(json.dumps(dict(id=job.name, status="processing", models=["total"], created=time.time())))
    return portal, job, folder


def test_lock_admits_one_holder_and_leaves_the_file_readable(tmp_path):
    path = tmp_path / "lock"
    path.write_text("content")
    with path.open("a+") as first, path.open("a+") as second:
        support.lock_file(first)
        with pytest.raises(BlockingIOError):
            support.lock_file(second, blocking=False)
        assert path.read_text() == "content"
        waiter = threading.Thread(target=support.lock_file, args=(second,))
        waiter.start()
        waiter.join(.1)
        assert waiter.is_alive()
        support.unlock_file(first)
        waiter.join(5)
        assert not waiter.is_alive()
        support.unlock_file(second)
        first.write(" more")
    assert path.read_text() == "content more"


def test_folder_lock_needs_a_real_folder_and_does_not_block_deleting_it(tmp_path):
    folder = tmp_path / "session"
    with pytest.raises(OSError):
        support.open_folder_lock(folder)
    assert not list(tmp_path.iterdir())
    folder.mkdir()
    first, second = support.open_folder_lock(folder), support.open_folder_lock(folder)
    support.lock_file(first, blocking=False)
    with pytest.raises(BlockingIOError):
        support.lock_file(second, blocking=False)
    os.close(second)
    folder.rmdir()
    os.close(first)
    support.remove_folder_lock(folder)
    assert not list(tmp_path.iterdir())


def test_metadata_stays_readable_while_it_is_saved(portal, tmp_path):
    """Windows refuses to replace a file that a request is reading, and to open one that is being replaced."""
    job = portal.BASE / "synthetic-job"
    job.mkdir()
    (job / "job.json").write_text(json.dumps(dict(id=job.name, status="processing", count=0)))
    stop, errors, reads = threading.Event(), [], []

    def read():
        try:
            while not stop.is_set():
                reads.append(portal.metadata(job)["count"])
                time.sleep(.001)
        except Exception as exc:
            errors.append(exc)
    readers = [threading.Thread(target=read) for _ in range(4)]
    for reader in readers:
        reader.start()
    try:
        for count in range(1, 201):
            portal.save_metadata(job, count=count)
    finally:
        stop.set()
        for reader in readers:
            reader.join()
    assert not errors and reads
    assert portal.metadata(job)["count"] == 200


def test_folder_with_an_open_file_is_deleted_whole_or_not_at_all(tmp_path):
    folder, hidden = tmp_path / "job", tmp_path / ".expired/job"
    (folder / "input").mkdir(parents=True)
    (folder / "job.json").write_text("{}")
    (folder / "result.zip").write_text("result")
    with (folder / "result.zip").open("rb"):
        if WINDOWS:
            with pytest.raises(PermissionError):
                support.remove_folder(folder, hidden)
            assert sorted(p.name for p in folder.iterdir()) == ["input", "job.json", "result.zip"]
        else:
            support.remove_folder(folder, hidden)
    if WINDOWS:
        support.remove_folder(folder, hidden)
    assert not folder.exists() and not hidden.exists()


def test_private_files_exclude_other_accounts(tmp_path):
    folder = tmp_path / "private"
    folder.mkdir()
    support.make_private(folder)
    (folder / "key").write_text("secret")
    support.make_private(folder / "key")
    assert (folder / "key").read_text() == "secret"
    assert is_private(folder) and is_private(folder / "key")


@pytest.mark.parametrize("name, stored", [
    ("IM.0001", "IM.0001"), ("slice:1.dcm", "slice_1.dcm"), ("a\\b?.dcm", "a_b_.dcm"), ("IM1. .", "IM1"),
    ("ż" * 150 + ".dcm", "ż" * 96 + ".dcm"), ("...", "upload"), ("", "upload")])
def test_uploaded_names_are_stored_under_names_windows_accepts(monkeypatch, tmp_path, name, stored):
    monkeypatch.setattr(support, "WINDOWS", True)
    assert support.stored_name(name) == stored
    (tmp_path / stored).write_text("x")
    assert [p.name for p in tmp_path.iterdir()] == [stored]


def test_zip_members_with_forbidden_names_keep_every_image(portal, synthetic_ct, tmp_path):
    archive = tmp_path / "study.zip"
    with zipfile.ZipFile(archive, "w") as target:
        for index, path in enumerate(sorted(synthetic_ct.iterdir())):
            target.write(path, f"study/con/IM:{index}")
    received = tmp_path / "received"
    received.mkdir()
    portal.safe_extract(archive, received, portal.MAX_BYTES)
    series, = portal.inspect_upload(received)["series"]
    assert series["slices"] == 12


def test_looking_at_the_input_folder_does_not_invalidate_the_job(portal, synthetic_ct, tmp_path):
    job = tmp_path / "synthetic-job"
    job.mkdir()
    synthetic_ct.rename(job / "input")
    data = dict(id=job.name, input_manifest=portal.job_input_manifest(job))
    (job / "input/.DS_Store").write_text("Finder")
    assert portal.input_manifest_complete(job, data)
    (job / "input/other.dcm").write_text("changed")
    assert not portal.input_manifest_complete(job, data)


def test_job_ids_keep_their_order_while_the_clock_stands_still(portal, monkeypatch):
    monkeypatch.setattr(portal.time, "time_ns", lambda: 1)
    monkeypatch.setattr(portal.time, "strftime", lambda form: "20261224-120000-")
    ids = [portal.new_job_id() for _ in range(20)]
    assert ids == sorted(ids) and len({name[:36] for name in ids}) == 20


def test_portal_loads_without_utf8_as_the_default_encoding(tmp_path):
    """Windows reads text files in its ANSI code page unless the code names an encoding."""
    code = ("import warnings\nwith warnings.catch_warnings(record=True) as found:\n"
            "    warnings.simplefilter('always', EncodingWarning)\n    import app\n"
            "print([f'{w.filename}:{w.lineno}' for w in found if issubclass(w.category, EncodingWarning)"
            f" and w.filename.startswith({str(ROOT)!r})"
            # This file is part of the protocols' verification digest, and its schema is plain ASCII.
            " and not w.filename.endswith('spec.py')])\n"
            "print(app.NODAL_MODEL_DETAILS == __import__('json').load("
            "open('catalog/nodal-models.json', encoding='utf-8')))")
    assert (ROOT / "schemas/target-spec-1.0.schema.json").read_bytes().isascii()
    result = subprocess.run([sys.executable, "-X", "utf8=0", "-X", "warn_default_encoding", "-c", code], cwd=ROOT,
                            env={**os.environ, "PORTAL_DATA": str(tmp_path)}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["[]", "True"]


def test_scripts_are_served_as_javascript(portal):
    client = TestClient(portal.app)
    for name, kind in (("app.js", "javascript"), ("app.css", "text/css")):
        assert kind in client.get(f"/static/{name}").headers["content-type"]


def test_model_check_names_what_is_missing(tmp_path):
    """The model list then says which files to install; it says nothing useful when this program fails."""
    environment = {**os.environ, "RTSEG_MODEL_ROOT": str(tmp_path / "models"), "RTSEG_RUNTIME_ROOT": str(tmp_path / "models")}
    for name in ("HOME", "XDG_CACHE_HOME", "RTSEG_SCRATCH_ROOT"):
        environment.pop(name, None)
    result = subprocess.run([sys.executable, str(ROOT / "model_preflight.py")], env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    checks = json.loads(result.stdout.splitlines()[-1])
    assert checks.pop("@version") == __version__
    assert checks and all(check["missing"] and not check["ready"] for check in checks.values())


def test_portal_scripts_can_run_in_their_own_interpreter(monkeypatch, request, tmp_path):
    monkeypatch.setenv("PORTAL_PYTHON", str(tmp_path / "helper"))
    monkeypatch.delenv("TARGET_PYTHON", raising=False)
    portal = request.getfixturevalue("portal")
    assert portal.targets.python == str(tmp_path / "helper")
    assert portal.LOCAL_PYTHON == sys.executable


def test_portal_scripts_default_to_the_model_interpreter(monkeypatch, request):
    monkeypatch.delenv("PORTAL_PYTHON", raising=False)
    monkeypatch.delenv("TARGET_PYTHON", raising=False)
    assert request.getfixturevalue("portal").targets.python == sys.executable


@pytest.mark.parametrize("grace", [0, .2])
def test_stop_group_ends_children_that_ignore_the_request(tmp_path, grace):
    marker = tmp_path / "child"
    child = ("import os, signal, time; from pathlib import Path; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
             f"Path({str(tmp_path / 'partial')!r}).write_text(str(os.getpid())); "
             f"os.replace({str(tmp_path / 'partial')!r}, {str(marker)!r}); time.sleep(120)")
    code = ("import subprocess, sys, time; "
            f"subprocess.Popen([sys.executable, '-c', {child!r}], start_new_session=True); time.sleep(120)")
    process = subprocess.Popen([sys.executable, "-c", code], **support.group_options())
    try:
        eventually(marker.exists)
        pid = int(marker.read_text())
        started = support.process_identity(pid)[2]
        assert pid in support.process_tree(process.pid)
        support.stop_group(process, grace)
        assert process.returncode is not None
        eventually(lambda: not running(pid, started), 5)
    finally:
        process.kill()


def test_cpu_time_shows_a_working_grandchild(tmp_path):
    busy = "while True: pass"
    code = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {busy!r}])"
    process = subprocess.Popen([sys.executable, "-c", code], **support.group_options())
    try:
        eventually(lambda: len(support.process_tree(process.pid)) > 1)
        first = support.process_cpu_times(process.pid)
        eventually(lambda: sum(support.process_cpu_times(process.pid).values()) > sum(first.values()) + .2)
    finally:
        support.stop_group(process, 0)
    assert not support.process_tree(process.pid)


@pytest.mark.parametrize("device", [None, "cpu"])
def test_total_task_runs_from_dicom_to_rtstruct(model_job, monkeypatch, device):
    portal, job, folder = model_job
    monkeypatch.delenv("RTSEG_DEVICE", raising=False)
    if device:
        monkeypatch.setenv("RTSEG_DEVICE", device)
    portal.run_local_task(job, "total", 1, 1)
    arguments = (folder / "arguments.txt").read_text(encoding="utf-8")
    assert f"--device {device or 'gpu'} " in arguments
    result = pydicom.dcmread(job / "output/total_RTSTRUCT.dcm")
    assert [str(roi.ROIName) for roi in result.StructureSetROISequence] == ["spleen"]
    assert "Predicting… 100%" in (job / "total.log").read_text(encoding="utf-8")
    assert not (job / "external/total").exists()
    data = portal.metadata(job)
    assert data["task_timings"]["total"]["status"] == "done" and data["task_pid"] is None


def test_unknown_device_is_refused(model_job, monkeypatch):
    portal, job, _ = model_job
    monkeypatch.setenv("RTSEG_DEVICE", "cuda:9")
    with pytest.raises(RuntimeError, match="RTSEG_DEVICE must be gpu, mps or cpu"):
        portal.run_local_task(job, "total", 1, 1)


@pytest.mark.parametrize("stopped_by", ["time limit", "restart"])
def test_stopping_a_task_ends_the_model_and_its_workers(model_job, monkeypatch, stopped_by):
    """The model is a child of run_task.py in its own session, and starts a worker process itself."""
    portal, job, folder = model_job
    monkeypatch.setenv("STUB_HANG", "1")
    outcome, clock = [], portal.time.monotonic
    skipped = threading.Event()
    monkeypatch.setattr(portal.time, "monotonic", lambda: clock() + (10 ** 6 if skipped.is_set() else 0))

    def run():
        try:
            portal.run_local_task(job, "total", 1, 1)
        except BaseException as exc:
            outcome.append(exc)
    task = threading.Thread(target=run)
    task.start()
    try:
        eventually((folder / "pids.txt").exists, 90)
        pids = {int(pid) for pid in (folder / "pids.txt").read_text().split()}
        data = eventually(lambda: (found := portal.metadata(job)).get("task_pid") and found)
        tree = support.process_tree(data["task_pid"])
        assert pids < set(tree)
        began = time.perf_counter()
        if stopped_by == "restart":
            portal.stop_recorded_task_tree(data)
        else:
            skipped.set()
        task.join(60)
        assert not task.is_alive()
        assert time.perf_counter() - began < 15  # The model ends when asked, so no grace period runs out.
        assert not [pid for pid, started in tree.items() if running(pid, started)]
        assert isinstance(outcome[0], subprocess.TimeoutExpired if stopped_by == "time limit" else RuntimeError)
    finally:
        for pid, started in support.process_tree(os.getpid()).items():
            if pid != os.getpid() and running(pid, started):
                support.signal_process(pid, support.KILL)
        task.join(60)
    # What the stopped run left behind, copies of the images included, goes with the next attempt.
    portal.reset_task_output(job, "total")
    assert not (job / "external/total").exists()
    assert not Path((folder / "scratch.txt").read_text(encoding="utf-8")).exists()
