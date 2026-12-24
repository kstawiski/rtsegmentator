"""Run one job on a Colab virtual machine, apart from the notebook kernel.

colab_backend.py uploads this file with the job. The kernel only calls check(), start() and status(); the work runs in
its own process, so a lost connection or a restarted kernel does not stop it. Standard library only.

compute_job.py runs the jobs of the compute server with the same Worker.
"""
from __future__ import annotations

import codecs
import gzip
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
import urllib.request
import zipfile
from pathlib import Path

PART_BYTES = 4 * 1024 ** 2
LOG_BYTES = 128 * 1024
STALL_SECONDS = 1800
# After the last contact and the last task the machine gives itself back. This limits what a crashed app can cost.
ABANDONED_SECONDS = 45 * 60
COLAB_TORCH = ("torch", "torchvision", "torchaudio")


def digest(path):
    value = hashlib.sha256()
    with open(path, "rb") as source:
        while chunk := source.read(1024 ** 2):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, value):
    incoming = Path(f"{path}.incoming")
    incoming.write_text(json.dumps(value))
    incoming.replace(path)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def alive(root):
    """A process id alone can belong to another process, and a finished child stays as a zombie."""
    pid = read_json(root / "pid.json")
    try:
        return bool(pid) and str(root).encode() in Path(f"/proc/{int(pid)}/cmdline").read_bytes()
    except OSError:
        return False


def check(root):
    """Names of uploaded parts that are absent or damaged."""
    parts = json.loads((root / "manifest.json").read_text())["parts"]
    return [part["name"] for part in parts
            if not (root / part["name"]).is_file() or (root / part["name"]).stat().st_size != part["size"]
            or digest(root / part["name"]) != part["sha256"]]


def start(root):
    """Start the work once. A repeated call, after a reply that got lost, finds it running."""
    root = Path(root)
    (root / "contact").touch()
    if alive(root) or (root / "state.json").is_file():
        return {"started": True}
    bad = check(root)
    if bad:
        return {"bad": bad}
    with open(root / "worker.log", "ab") as log:
        process = subprocess.Popen([sys.executable, "-u", str(root / "worker.py"), str(root)], stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    write_json(root / "pid.json", process.pid)
    for _ in range(500):  # Linux shows the command line, which alive() reads, a moment after the start.
        if alive(root) or process.poll() is not None:
            break
        time.sleep(0.01)
    return {"started": True}


def status(root, offsets):
    """State of the work and the log text after the given byte offsets."""
    root = Path(root)
    (root / "contact").touch()
    state, logs = read_json(root / "state.json"), {}
    for task in (state or {}).get("tasks", {}):
        path, offset = root / "logs" / f"{task}.log", int(offsets.get(task, 0))
        if path.is_file() and path.stat().st_size > offset:
            with path.open("rb") as log:
                log.seek(offset)
                chunk = log.read(LOG_BYTES)
            decoder = codecs.getincrementaldecoder("utf-8")("replace")
            text = decoder.decode(chunk)
            # A character that is cut in two follows with the next call.
            if text:
                logs[task] = {"text": text, "offset": offset + len(chunk) - len(decoder.getstate()[0])}
    reply = {"state": state, "alive": alive(root), "logs": logs, "now": time.time()}
    if not reply["alive"] and (root / "worker.log").is_file():
        reply["tail"] = (root / "worker.log").read_text(errors="replace")[-3000:]
    return reply


class Worker:
    machine = "Colab machine"

    def __init__(self, root):
        self.root = root
        self.manifest = json.loads((root / "manifest.json").read_text())
        self.app, self.job = root / "work/app", root / "work/job"
        self.state = {"phase": "unpacking", "error": None, "code": None, "seconds": {},
                      "tasks": {task: {"status": "waiting"} for task in self.manifest["tasks"]}}

    def save(self, **changes):
        self.state.update(changes)
        write_json(self.root / "state.json", self.state)

    def unpack(self):
        archive = self.root / "upload.zip"
        with archive.open("wb") as target:
            for part in self.manifest["parts"]:
                with (self.root / part["name"]).open("rb") as source:
                    shutil.copyfileobj(source, target)
        if digest(archive) != self.manifest["sha256"]:
            raise RuntimeError("The uploaded archive is damaged.")
        with zipfile.ZipFile(archive) as contents:
            self.extract(contents)
        for part in self.manifest["parts"]:
            (self.root / part["name"]).unlink()
        archive.unlink()
        (self.job / "output").mkdir()
        (self.root / "logs").mkdir()
        (self.root / "out").mkdir()

    def extract(self, contents):
        contents.extractall(self.root / "work")

    def install(self):
        """Pinned model packages next to the torch build that fits this machine."""
        from importlib.metadata import PackageNotFoundError, version
        present = {}
        for name in COLAB_TORCH:
            try:
                present[name] = version(name)
            except PackageNotFoundError:
                pass
        if "torch" not in present:
            raise RuntimeError("Colab provides no PyTorch on this machine.")
        constraints = self.root / "colab-torch.txt"
        constraints.write_text("".join(f"{name}=={value}\n" for name, value in present.items()))
        files = ["-r", str(self.app / "requirements-worker.txt"), "-c", str(constraints)]
        installers = [[sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", *files]]
        if shutil.which("uv"):
            installers.insert(0, ["uv", "pip", "install", "--quiet", "--system", *files])
        for attempt, command in enumerate([*installers, installers[-1]]):
            result = subprocess.run(command, capture_output=True, text=True, timeout=1800)
            print(result.stdout, result.stderr, flush=True)
            if not result.returncode:
                break
            time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(f"The model packages could not be installed.\n{result.stderr[-3000:]}")
        probe = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__, torch.cuda.is_available())"],
                               capture_output=True, text=True, timeout=600)
        if probe.stdout.split() != [present["torch"], "True"]:
            self.state["code"] = "no_gpu"
            raise RuntimeError(f"PyTorch cannot use a GPU on this machine. {probe.stdout.strip()} {probe.stderr[-2000:]}")
        return self.environment()

    def environment(self):
        """Variables for the models."""
        home = self.root / "settings"
        home.mkdir()
        # TotalSegmentator writes this file itself when it is absent, with its usage statistics switched on. Without
        # the last entry it writes into the log that it sends them.
        write_json(home / "config.json", {"totalseg_id": "", "send_usage_stats": False, "prediction_counter": 0,
                                          "statistics_disclaimer_shown": True})
        return dict(os.environ, RTSEG_APP_ROOT=str(self.app), RTSEG_MODEL_ROOT=str(self.root / "models"),
                    RTSEG_RUNTIME_ROOT=str(self.root / "models"), RTSEG_SCRATCH_ROOT="/tmp/rtseg", RTSEG_DEVICE="gpu",
                    TOTALSEG_HOME_DIR=str(home), PYTHONUNBUFFERED="1")

    def run_task(self, task, environment):
        from job_progress import TaskActivity
        record = self.state["tasks"][task]
        log, now = self.root / "logs" / f"{task}.log", time.time()
        activity = TaskActivity(now)
        record.update(status="running", started=now)
        with log.open("wb") as output:
            process = subprocess.Popen([sys.executable, str(self.app / "run_task.py"), str(self.job), task],
                                       env=environment, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
            while (code := process.poll()) is None:
                record["progress"] = activity.sample(log, time.time())
                self.save()
                if activity.stalled(time.time(), STALL_SECONDS, remote=True):
                    process.terminate()  # run_task.py then ends the model it started.
                    try:
                        process.wait(60)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                    code = "stalled"
                    output.write(f"\n{task} wrote nothing for {STALL_SECONDS // 60} minutes and was stopped.\n".encode())
                    break
                time.sleep(1)
        record["finished"] = time.time()
        if code:
            if code in (-9, 137):
                with log.open("ab") as output:
                    output.write(f"\nThe {self.machine} ran out of memory.\n".encode())
            with log.open("rb") as source:
                source.seek(max(0, log.stat().st_size - 24000))
                record["error"] = source.read().decode("utf-8", errors="replace")[-6000:]
            record["status"] = "failed"
        else:
            record["files"] = [self.publish(task, index, path) for index, path in enumerate(
                self.job / "output" / f"{task}_RTSTRUCT.dcm{suffix}" for suffix in ("", ".orientation.json"))
                if path.is_file()]
            record["status"] = "done"
        self.tidy(task)
        self.save()

    def tidy(self, task):
        shutil.rmtree(self.job / "external" / task, ignore_errors=True)

    def publish(self, task, index, path):
        """Split a compressed copy into parts that are downloaded and repeated one by one."""
        packed, parts = self.root / "out" / f"{task}-{index}.gz", []
        with path.open("rb") as source, gzip.open(packed, "wb", compresslevel=6) as target:
            shutil.copyfileobj(source, target, 1024 ** 2)
        with packed.open("rb") as source:
            while chunk := source.read(PART_BYTES):
                (self.root / "out" / f"{task}-{index}-{len(parts):05d}").write_bytes(chunk)
                parts.append({"size": len(chunk), "sha256": hashlib.sha256(chunk).hexdigest()})
        packed.unlink()
        return {"name": path.name, "size": path.stat().st_size, "sha256": digest(path), "parts": parts}

    def timed(self, phase, function, *args):
        self.save(phase=phase)
        started = time.time()
        result = function(*args)
        self.state["seconds"][phase] = round(time.time() - started, 1)
        return result

    def run(self):
        try:
            self.timed("unpacking", self.unpack)
            sys.path.insert(0, str(self.app))
            environment = self.timed("installing", self.install)
            self.save(phase="running")
            for task in self.manifest["tasks"]:
                try:
                    self.run_task(task, environment)
                except Exception:
                    self.state["tasks"][task].update(status="failed", error=traceback.format_exc()[-6000:])
            self.save(phase="finished")
        except Exception as exc:
            traceback.print_exc()
            self.save(phase="failed", error=str(exc)[-6000:])
        self.wait_for_release()

    def wait_for_release(self):
        """colab_backend releases the machine. When it does not come back, release it from here."""
        finished = time.time()
        while time.time() - max(finished, (self.root / "contact").stat().st_mtime) < ABANDONED_SECONDS:
            time.sleep(30)
        address = os.environ.get("TBE_RUNTIME_ADDR")
        if address:
            urllib.request.urlopen(urllib.request.Request(f"http://{address}/unassign", method="POST"), timeout=60)


if __name__ == "__main__":
    Worker(Path(sys.argv[1])).run()
