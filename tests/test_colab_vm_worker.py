"""The program on the Colab machine: one start, complete logs, stalls, and the way out when the app never returns."""
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest

import colab_vm_worker as worker

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Colab machines run Linux")


def upload(root, **parts):
    root.mkdir()
    for name, content in parts.items():
        (root / name).write_bytes(content)
    (root / "manifest.json").write_text(json.dumps({
        "tasks": ["total", "body"], "sha256": hashlib.sha256(b"".join(parts.values())).hexdigest(),
        "parts": [{"name": name, "size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
                  for name, content in parts.items()]}))
    return root


def test_damaged_parts_are_named_and_the_work_starts_once(tmp_path):
    root = upload(tmp_path / "root", one=b"first", two=b"second", three=b"third")
    (root / "worker.py").write_text("import time; time.sleep(60)")
    (root / "one").write_bytes(b"fIrst"), (root / "two").write_bytes(b"sec"), (root / "three").unlink()
    assert worker.start(str(root)) == {"bad": ["one", "two", "three"]} and not (root / "pid.json").exists()
    for name, content in (("one", b"first"), ("two", b"second"), ("three", b"third")):
        (root / name).write_bytes(content)
    try:
        assert worker.start(str(root)) == {"started": True}
        pid = json.loads((root / "pid.json").read_text())
        assert worker.start(str(root)) == {"started": True} and json.loads((root / "pid.json").read_text()) == pid
        deadline = time.monotonic() + 5  # The new process shows the caller's command line for a moment.
        while not worker.alive(root) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert worker.status(str(root), {})["alive"]
    finally:
        os.killpg(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
    (root / "worker.log").write_text("Killed")
    answer = worker.status(str(root), {})
    assert not answer["alive"] and answer["tail"] == "Killed"


def test_logs_arrive_in_whole_characters(tmp_path, monkeypatch):
    (tmp_path / "logs").mkdir()
    text = "zażółć gęślą jaźń " * 5
    (tmp_path / "logs/total.log").write_text(text, encoding="utf-8")
    worker.write_json(tmp_path / "state.json", {"tasks": {"total": {}, "body": {}}})
    monkeypatch.setattr(worker, "LOG_BYTES", 7)
    received, offsets = "", {}
    for _ in range(60):
        logs = worker.status(str(tmp_path), offsets)["logs"]
        if not logs:
            break
        received, offsets["total"] = received + logs["total"]["text"], logs["total"]["offset"]
    assert received == text


@pytest.fixture
def machine(tmp_path, monkeypatch):
    root = upload(tmp_path / "root")
    for name in ("logs", "out", "work/app", "work/job/output"):
        (root / name).mkdir(parents=True)
    monkeypatch.syspath_prepend(str(ROOT))
    return worker.Worker(root)


def test_silent_and_killed_tasks_end_with_a_reason(machine, monkeypatch):
    monkeypatch.setattr(worker, "STALL_SECONDS", 1)
    script = machine.app / "run_task.py"
    script.write_text("print('begun', flush=True)\nimport time\ntime.sleep(60)")
    machine.run_task("total", dict(os.environ))
    assert machine.state["tasks"]["total"]["status"] == "failed" and "wrote nothing" in machine.state["tasks"]["total"]["error"]
    script.write_text("import os; os.kill(os.getpid(), 9)")
    machine.run_task("body", dict(os.environ))
    assert "ran out of memory" in machine.state["tasks"]["body"]["error"]


def test_results_are_split_into_checked_parts(machine, monkeypatch):
    import gzip
    monkeypatch.setattr(worker, "PART_BYTES", 100)
    content = os.urandom(350)
    path = machine.job / "output/total_RTSTRUCT.dcm"
    path.write_bytes(content)
    entry = machine.publish("total", 0, path)
    parts = [(machine.root / f"out/total-0-{index:05d}").read_bytes() for index in range(len(entry["parts"]))]
    assert len(parts) == 4 and gzip.decompress(b"".join(parts)) == content
    assert [hashlib.sha256(part).hexdigest() for part in parts] == [part["sha256"] for part in entry["parts"]]
    assert (entry["size"], entry["sha256"]) == (350, hashlib.sha256(content).hexdigest())


def test_failed_installation_is_repeated_then_reported(machine, tmp_path, monkeypatch):
    site = tmp_path / "site/torch-9.9.dist-info"
    site.mkdir(parents=True)
    (site / "METADATA").write_text("Metadata-Version: 2.1\nName: torch\nVersion: 9.9\n")
    monkeypatch.syspath_prepend(str(site.parent))
    monkeypatch.setattr(worker.shutil, "which", lambda name: "/usr/bin/uv")
    monkeypatch.setattr(worker.time, "sleep", lambda seconds: None)
    commands = []

    def run(command, **options):
        commands.append(command)
        return worker.subprocess.CompletedProcess(command, 1, "", "ERROR: No matching distribution")
    monkeypatch.setattr(worker.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="could not be installed(.|\n)*No matching distribution"):
        machine.install()
    assert [command[0] for command in commands] == ["uv", sys.executable, sys.executable]
    assert "torch==9.9\n" in (machine.root / "colab-torch.txt").read_text()
    assert all("-c" in command for command in commands)


def test_an_abandoned_machine_gives_itself_back(machine, monkeypatch):
    clock, asked = [time.time()], []
    (machine.root / "contact").touch()
    monkeypatch.setattr(worker.time, "time", lambda: clock[0])
    monkeypatch.setattr(worker.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr(worker.urllib.request, "urlopen", lambda request, timeout: asked.append((request.full_url, request.method)))
    monkeypatch.setenv("TBE_RUNTIME_ADDR", "192.0.2.1:8011")
    begun = clock[0]
    machine.wait_for_release()
    assert asked == [("http://192.0.2.1:8011/unassign", "POST")]
    assert worker.ABANDONED_SECONDS <= clock[0] - begun < worker.ABANDONED_SECONDS + 60
