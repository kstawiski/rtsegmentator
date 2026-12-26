import hashlib
import http.server
import json
import os
import re
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import zipfile
from pathlib import Path

import pytest

import local_runtime
from local_runtime import LocalRuntime, Pins, RuntimeBusy

ROOT = Path(__file__).parents[1]
RTX3060 = ("NVIDIA GeForce RTX 3060", 12288, "566.36", "GPU-a", "8.6")
RTX5070 = ("NVIDIA GeForce RTX 5070", 12227, "591.86", "GPU-b", "12.0")
GTX1080 = ("NVIDIA GeForce GTX 1080 Ti", 11264, "566.36", "GPU-c", "6.1")
GTX1650 = ("NVIDIA GeForce GTX 1650", 4096, "566.36", "GPU-d", "7.5")
GTX980 = ("NVIDIA GeForce GTX 980 Ti", 6144, "566.36", "GPU-e", "5.2")
WHEELS = {"torch-2.8.0-cp312-cp312-any.whl": b"torch" * 200_000, "totalsegmentator-2.18.0-py3-none-any.whl": b"ts" * 5000,
          "six-1.17.0-py3-none-any.whl": b"six"}


class Store(http.server.BaseHTTPRequestHandler):
    """A package index with byte ranges, which can cut connections and answer with a sign-in page."""
    def do_GET(self):
        store = self.server
        name = self.path.rsplit("/", 1)[1]
        body = store.bodies[name]
        wanted = self.headers.get("Range")
        store.requests.append((name, wanted))
        start = int(re.match(r"bytes=(\d+)-", wanted).group(1)) if wanted else 0
        if store.refuse:
            return self.send_error(store.refuse)
        self.send_response(206 if wanted else 200)
        self.send_header("Content-Length", str(len(body) - start))
        self.end_headers()
        body = body[start:]
        if store.cuts.get(name, 0) > 0:
            store.cuts[name] -= 1
            body = body[:len(body) // 2]
        while body:
            store.gate.wait(20)
            self.wfile.write(body[:100_000])
            self.wfile.flush()
            store.sent += 1
            if store.pause_after == store.sent:
                store.gate.clear()
            body = body[100_000:]

    def log_message(self, *_):
        pass


@pytest.fixture
def store():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Store)
    server.daemon_threads = True
    server.bodies, server.cuts, server.requests = dict(WHEELS), {}, []
    server.refuse, server.sent, server.pause_after, server.gate = 0, 0, None, threading.Event()
    server.gate.set()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.gate.set()
    server.shutdown()
    server.server_close()


class Computer:
    """A pretended computer with fake programs and an app folder whose pins point to the local store."""
    def __init__(self, folder, monkeypatch, store):
        self.folder, self.patch, self.store = folder, monkeypatch, store
        self.app, self.root = folder / "app", folder / "data" / "runtime"
        (self.app / "requirements-local").mkdir(parents=True)
        self.pin()
        self.plan(smi=[RTX3060])
        for name in ("uv", "nvidia-smi"):
            (folder / name).touch()
        monkeypatch.setattr(local_runtime, "nvidia_programs", lambda: [str(folder / "nvidia-smi")])
        real = subprocess.Popen

        def launch(command, *rest, **options):
            path = Path(command[0])
            if path.parent == folder or path.is_relative_to(self.root):
                command = [sys.executable, str(ROOT / "tests/local_runtime_programs.py"), path.stem, str(folder), *command[1:]]
            return real(command, *rest, **options)
        monkeypatch.setattr(local_runtime.subprocess, "Popen", launch)
        monkeypatch.setattr(local_runtime, "RESERVE_BYTES", 0)
        self.is_a("linux", "x64")

    def is_a(self, name, arch, ram=31.8):
        self.patch.setattr(local_runtime, "system", lambda: (name, arch))
        self.patch.setattr(local_runtime, "memory_gb", lambda: ram)

    def plan(self, **plan):
        (self.folder / "plan.json").write_text(json.dumps({"smi": [RTX3060], **plan}))

    def pin(self, extra="", files=WHEELS, longest=20):
        lines = ["# python 3.12.13" + extra, "# installed 1000", f"# longest {longest}"]
        for name, body in files.items():
            lines += [f"# {len(body)} http://127.0.0.1:{self.store.server_address[1]}/{name}",
                      f"{'=='.join(name.split('-')[:2])} --hash=sha256:{hashlib.sha256(body).hexdigest()}"]
        for name in ("linux-x64-cu128", "linux-x64-cu126", "linux-x64-cpu", "windows-x64-cpu", "windows-x64-cu128",
                     "macos-arm64"):
            (self.app / "requirements-local" / f"{name}.txt").write_text("\n".join(lines) + "\n")

    def runtime(self):
        runtime = LocalRuntime(self.root, self.app, self.folder / "uv")
        runtime._tidying.join()
        return runtime

    def calls(self, program):
        path = self.folder / "calls.jsonl"
        lines = path.read_text().splitlines(keepends=True) if path.exists() else []
        calls = [json.loads(line) for line in lines if line.endswith("\n")]
        return [call for call in calls if call["program"] == program]


@pytest.fixture
def computer(tmp_path, monkeypatch, store):
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    return Computer(tmp_path, monkeypatch, store)


def wait_until(condition, seconds=20):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.02)


def finish(runtime):
    runtime._thread.join(30)
    return runtime.status()


def installed(runtime, device=None):
    runtime.install(device)
    status = finish(runtime)
    assert status["state"] == "ready", (status, (runtime.root / "install.log").read_text())
    return status


# Hardware

@pytest.mark.parametrize("cards, device, capable, build, reason", [
    ([RTX3060], "gpu", True, "cu128", "NVIDIA GeForce RTX 3060 with 12 GB"),
    ([RTX5070], "gpu", True, "cu128", "RTX 5070 with 12 GB"),
    ([GTX1080], "gpu", True, "cu126", "GTX 1080 Ti with 11 GB"),
    ([GTX1650], "cpu", False, "cu128", "4 GB of graphics memory. The models need at least 6 GB"),
    ([GTX980], "cpu", False, "cu126", "too old for current versions of PyTorch"),
    ([(*RTX3060[:2], "472.12", *RTX3060[3:])], "cpu", False, "cu128", "Install version 525.60.13 or newer"),
    ([], "cpu", False, "cpu", "No NVIDIA graphics card was found"),
    (None, "cpu", False, "cpu", "The NVIDIA driver does not answer"),
])
def test_nvidia_cards(computer, cards, device, capable, build, reason):
    computer.plan(smi=cards)
    runtime = computer.runtime()
    found = runtime.hardware()
    assert (found["device"], found["capable"], found["installable"]) == (device, capable, True)
    assert reason in found["reason"]
    assert runtime._found()["build"] == build
    assert set(found) == {"os", "arch", "ram_gb", "disk_free_gb", "gpu", "device", "capable", "installable", "reason"}


def test_a_driver_without_compute_capability_is_reported_as_too_old(computer):
    computer.is_a("windows", "x64")
    computer.plan(smi=[("Quadro P4000", 8192, "452.57", "GPU-f", "6.1")], old_smi=True)
    found = computer.runtime().hardware()
    assert found["gpu"] == {"kind": "cuda", "name": "Quadro P4000", "memory_mb": 8192}
    assert not found["capable"] and "452.57 is too old. Install version 528.33" in found["reason"]


def test_the_best_of_several_cards_is_chosen_and_pinned(computer):
    computer.plan(smi=[GTX1650, GTX980, RTX3060, GTX1080])
    runtime = computer.runtime()
    assert runtime.hardware()["gpu"]["name"] == "NVIDIA GeForce RTX 3060"
    assert runtime.environment()["CUDA_VISIBLE_DEVICES"] == "GPU-a"
    computer.patch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert "CUDA_VISIBLE_DEVICES" not in runtime.environment()


def test_one_card_needs_no_pinning_and_is_asked_for_once(computer):
    runtime = computer.runtime()
    runtime.hardware(), runtime.hardware()
    assert "CUDA_VISIBLE_DEVICES" not in runtime.environment()
    assert len(computer.calls("nvidia-smi")) == 1


@pytest.mark.parametrize("arch, ram, version, device, capable, installable, reason", [
    ("arm64", 16.0, "15.5", "mps", True, True, "Apple M2 with 16 GB"),
    ("arm64", 8.0, "15.5", "mps", False, True, "The computer has 8 GB of memory. The models need 16 GB"),
    ("arm64", 32.0, "13.6.1", "cpu", False, False, "macOS 14 or newer"),
    ("x64", 32.0, "15.5", "cpu", False, False, "no longer supports Macs with an Intel processor"),
])
def test_macs(computer, arch, ram, version, device, capable, installable, reason):
    computer.is_a("macos", arch, ram)
    computer.patch.setattr(local_runtime, "output_of", lambda command: "Apple M2")
    computer.patch.setattr(local_runtime.platform, "mac_ver", lambda: (version, ("", "", ""), arch))
    runtime = computer.runtime()
    found = runtime.hardware()
    assert (found["device"], found["capable"], found["installable"]) == (device, capable, installable)
    assert reason in found["reason"]
    if not installable:
        assert "cannot be installed on this computer" in runtime.status()["detail"]
    runtime.install("cpu")
    status = finish(runtime)
    assert status["state"] == "failed" and (reason if not installable else "Apple GPU only") in status["error"]
    assert not computer.calls("uv")
    if installable:
        assert installed(runtime)["device"] == runtime.environment()["RTSEG_DEVICE"] == "mps"


@pytest.mark.parametrize("name, installable", [("windows", True), ("linux", False)])
def test_arm_processors(computer, name, installable):
    computer.is_a(name, "arm64")
    runtime = computer.runtime()
    found = runtime.hardware()
    assert (found["device"], found["capable"], found["installable"]) == ("cpu", False, installable)
    assert "processor" in found["reason"]
    if installable:
        assert installed(runtime)["device"] == "cpu"
        assert computer.calls("uv")[0]["arguments"][-1] == "cpython-3.12.13-windows-x86_64-none"


def test_little_memory_or_disk_makes_a_good_card_insufficient(computer):
    computer.is_a("windows", "x64", 7.9)
    found = computer.runtime().hardware()
    assert found["device"] == "gpu" and not found["capable"] and "has 8 GB of memory" in found["reason"]
    computer.is_a("windows", "x64")
    computer.patch.setattr(local_runtime, "RESERVE_BYTES", 10**18)
    runtime = computer.runtime()
    assert not runtime.hardware()["capable"] and "The disk has" in runtime.hardware()["reason"]
    runtime.install()
    assert "free. The installation needs" in finish(runtime)["error"]
    assert not computer.store.requests


def test_the_hardware_check_never_raises(computer):
    computer.patch.setattr(local_runtime, "system", lambda: 1 / 0)
    found = computer.runtime().hardware()
    assert not found["capable"] and "could not be checked" in found["reason"]


def test_this_computer_can_be_examined():
    name, arch = local_runtime.system()
    assert name in ("windows", "macos", "linux") and arch in ("x64", "arm64")
    assert 0.5 < local_runtime.memory_gb() < 100_000


# Installation

def test_installation(computer):
    for name in ("PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH", "_PYI_ARCHIVE_FILE"):
        computer.patch.setenv(name, "/app/bundle")
    computer.patch.setenv("UV_INDEX_URL", "https://user.example/simple")
    runtime = computer.runtime()
    assert runtime.status()["state"] == "absent" and "The download is" in runtime.status()["detail"]
    assert runtime.python() is None
    status = installed(runtime)
    assert status["device"] == "gpu" and status["error"] is None and status["size_bytes"] > 0
    assert runtime.python().is_file() and runtime.python().is_relative_to(computer.root / "env")
    assert {path.name for path in computer.root.iterdir()} == {"env", "current.json", "totalsegmentator", "install.log"}

    packages, = runtime.python().parents[1].glob("Lib/site-packages" if local_runtime.WINDOWS else "lib/*/site-packages")
    assert "truststore.inject_into_ssl()" in (packages / "rtsegmentator_certificates.pth").read_text()
    assert not list(packages.rglob("*.lib"))
    space = {}
    exec((packages / "totalsegmentator/python_api.py").read_text(), space)
    assert space["convert_device_to_string"]("mps") == "mps"

    uv = computer.calls("uv")
    assert [call["arguments"][0] for call in uv] == ["python", "venv", "pip"]
    assert {"--no-deps", "--no-index", "--require-hashes", "--only-binary"} <= set(uv[2]["arguments"])
    for call in uv:
        environment = call["environment"]
        assert not {"PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH", "_PYI_ARCHIVE_FILE", "UV_INDEX_URL"} & set(environment)
        assert environment["UV_PYTHON_INSTALL_BIN"] == environment["UV_PYTHON_INSTALL_REGISTRY"] == "0"
        for name in ("UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "TMP"):
            assert Path(environment[name]).is_relative_to(computer.root)
    assert not computer.calls("python")[0]["environment"].get("PYTHONHOME")


def test_a_cut_connection_continues_where_it_stopped(computer, store):
    computer.patch.setattr(LocalRuntime, "_stop_if", lambda self, halt, wait=0: None)
    torch = next(iter(WHEELS))
    store.cuts[torch] = 2
    installed(computer.runtime())
    ranges = [wanted for name, wanted in store.requests if name == torch]
    assert ranges == [None, "bytes=500000-", "bytes=750000-"]


def test_cancelling_a_download_keeps_what_arrived(computer, store):
    store.pause_after = 5
    runtime = computer.runtime()
    runtime.install()
    wait_until(lambda: store.sent >= 5)
    time.sleep(0.3)
    assert runtime.status()["state"] == "installing" and 0 < runtime.status()["progress"] < 80
    with pytest.raises(RuntimeBusy):
        runtime.install()
    with pytest.raises(RuntimeBusy):
        runtime.remove()
    assert runtime.python() is None
    runtime.cancel()
    assert runtime.status()["detail"] == "Cancelling"
    store.pause_after = None
    store.gate.set()
    status = finish(runtime)
    assert status["state"] == "absent" and status["error"] is None
    assert not list((computer.root / "env").glob("*"))
    store.requests.clear()
    installed(computer.runtime())
    assert any(wanted for _, wanted in store.requests)


@pytest.mark.parametrize("step", ["python", "venv", "pip", "check"])
def test_cancelling_a_step_leaves_no_environment(computer, step):
    computer.plan(hang=[step])
    runtime = computer.runtime()
    runtime.install()
    wait_until(lambda: len(computer.calls("uv")) + len(computer.calls("python")) == ["python", "venv", "pip", "check"].index(step) + 1)
    runtime.cancel()
    started = time.monotonic()
    assert finish(runtime)["state"] == "absent"
    assert time.monotonic() - started < 10
    assert not list((computer.root / "env").glob("*")) and runtime.python() is None


@pytest.mark.parametrize("step, text, advice", [
    ("pip", "error: failed to write: No space left on device (os error 28)", "The disk is full"),
    ("pip", "cause: There is not enough space on the disk. (os error 112)", "The disk is full"),
    ("pip", "cause: The process cannot access the file because it is being used by another process. (os error 32)",
     "often the antivirus, keeps a file"),
    ("pip", "cause: Operation did not complete successfully because the file contains a virus (os error 225)",
     "The antivirus program blocked"),
    ("check", "ImportError: DLL load failed: An Application Control policy has blocked this file.", "security policy"),
    ("pip", "cause: The filename or extension is too long. (os error 206)", "too long for Windows"),
    ("python", "cause: invalid peer certificate: UnknownIssuer", "certificate to this computer"),
    ("python", "cause: tunnel error: proxy authorization required 407", "asks for a sign-in"),
    ("python", "cause: client error (Connect)\n  cause: dns error: failed to lookup address", "Check the internet connection"),
    ("venv", "something new", "something new"),
    ("check", "ModuleNotFoundError: No module named 'cv2'", "No module named 'cv2'"),
])
def test_failures_are_explained(computer, step, text, advice):
    computer.plan(fail={step: text})
    runtime = computer.runtime()
    runtime.install()
    status = finish(runtime)
    assert status["state"] == "failed" and advice in status["error"], status
    assert not list((computer.root / "env").glob("*")) and runtime.python() is None
    assert text.splitlines()[0] in (computer.root / "install.log").read_text()
    computer.plan()
    installed(runtime)


@pytest.mark.parametrize("error, advice", [
    (urllib.error.URLError(ssl.SSLCertVerificationError("certificate verify failed: unable to get local issuer")),
     "add its certificate to this computer"),
    (urllib.error.URLError(OSError("Tunnel connection failed: 407 Proxy Authentication Required")), "asks for a sign-in"),
    (urllib.error.URLError(OSError(28, "No space left on device")), "The disk is full"),
    (urllib.error.URLError(OSError(11001, "getaddrinfo failed")), "Check the internet connection"),
    (TimeoutError("timed out"), "Check the internet connection"),
])
def test_download_errors_are_explained(computer, error, advice):
    class Opener:
        def open(self, *_, **__):
            raise error
    computer.patch.setattr(LocalRuntime, "_opener", staticmethod(Opener))
    computer.patch.setattr(LocalRuntime, "_stop_if", lambda self, halt, wait=0: None)
    runtime = computer.runtime()
    runtime.install()
    status = finish(runtime)
    assert status["state"] == "failed" and advice in status["error"], status
    assert not computer.calls("uv")


def test_a_refusing_network_is_named_with_the_addresses_to_allow(computer, store):
    store.refuse = 403
    runtime = computer.runtime()
    runtime.install()
    error = finish(runtime)["error"]
    assert "The network refused the download" in error and "127.0.0.1" in error and "github.com" in error
    assert len(store.requests) <= 4


def test_wrong_bytes_are_never_installed(computer, store):
    name = "six-1.17.0-py3-none-any.whl"
    store.bodies[name] = b"SIX"
    runtime = computer.runtime()
    runtime.install()
    assert "arrived damaged twice" in finish(runtime)["error"]
    for page in (b"<html>Please sign in to the guest network</html>", b"-"):
        store.bodies[name] = page
        runtime.install()
        assert "sign-in page" in finish(runtime)["error"]
    assert not computer.calls("uv") and not list((computer.root / "downloads").glob("six*"))
    store.bodies[name] = WHEELS[name]
    installed(runtime)


def test_a_card_that_fails_its_test_is_not_ready(computer):
    computer.plan(problem="RuntimeError: PyTorch cannot use this graphics card")
    runtime = computer.runtime()
    runtime.install("gpu")
    status = finish(runtime)
    assert status["state"] == "failed" and "Update the NVIDIA driver" in status["error"]
    computer.plan()
    assert installed(runtime, "cpu")["device"] == "cpu"
    assert runtime.environment()["RTSEG_DEVICE"] == "cpu"


def test_a_device_the_computer_does_not_have_is_refused(computer):
    computer.plan(smi=[])
    runtime = computer.runtime()
    runtime.install("mps")
    assert "no graphics card for the setting" in finish(runtime)["error"]
    assert installed(runtime)["device"] == "cpu"


def test_a_folder_name_too_long_for_windows_is_refused_before_the_download(computer, store):
    computer.is_a("windows", "x64")
    computer.pin(longest=240)
    runtime = computer.runtime()
    runtime.install("cpu")
    assert "characters too long for Windows" in finish(runtime)["error"]
    assert not store.requests


def test_a_missing_uv_is_reported(computer):
    (computer.folder / "uv").unlink()
    runtime = computer.runtime()
    runtime.install()
    assert "uv is missing" in finish(runtime)["error"]


def test_a_failed_update_leaves_the_old_environment(computer):
    runtime = computer.runtime()
    installed(runtime)
    old = runtime.python()
    computer.pin(extra=" ")          # an app update changes the pins
    runtime = computer.runtime()
    assert runtime.status()["state"] == "outdated" and runtime.python() is None
    computer.plan(fail={"pip": "something new"})
    runtime.install()
    status = finish(runtime)
    assert status["state"] == "outdated" and "something new" in status["error"] and old.is_file()
    computer.pin()                   # the earlier app version still works with it
    assert runtime.status()["state"] == "ready" and runtime.python() == old
    computer.pin(extra=" ")
    computer.plan()
    installed(runtime)
    assert runtime.python() != old and old.is_file()       # a job may still use it
    assert computer.runtime().python().is_file() and not old.exists()


def test_leftovers_are_removed_at_the_next_start(computer):
    installed(computer.runtime())
    root = computer.root
    torch, small, six = WHEELS
    for name in ("env/dead/venv/lib/x", "cache/archive-v0/x", "tmp/x", "downloads/old-1.0-py3-none-any.whl",
                 f"downloads/{torch}.part", f"downloads/{six}", "weights/tmp_download_file.zip",
                 "weights/Dataset1_cut/trainer/fold_0/checkpoint_final.pth", "weights/Dataset2_empty/plans.json"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("half")
    os.utime(root / "downloads" / six, (0, 0))
    good = root / "weights/Dataset3_good/trainer/fold_0/checkpoint_final.pth"
    good.parent.mkdir(parents=True)
    with zipfile.ZipFile(good, "w") as archive:
        archive.writestr("data.pkl", "weights")
    for name in ("Dataset4_marked", "new/Dataset5_marked_but_not_moved"):
        (root / "weights" / name).mkdir(parents=True)
        (root / "weights" / name / ".rtsegmentator-complete").touch()
    runtime = computer.runtime()
    assert runtime.status()["state"] == "ready"
    assert len(list((root / "env").iterdir())) == 1
    assert [path.name for path in (root / "downloads").iterdir()] == [f"{torch}.part"]
    assert {path.name for path in (root / "weights").iterdir()} == {"Dataset3_good", "Dataset4_marked"}
    assert not (root / "cache").exists() and not (root / "tmp").exists()


def test_an_environment_without_its_python_is_not_ready(computer):
    runtime = computer.runtime()
    installed(runtime)
    runtime.python().unlink()
    assert runtime.status()["state"] == "absent" and runtime.python() is None


def test_removal(computer):
    runtime = computer.runtime()
    installed(runtime)
    (computer.root / "weights/Dataset1").mkdir(parents=True)
    runtime.remove()
    assert runtime.status()["state"] == "absent" and not list(computer.root.iterdir())
    installed(runtime)


# Model processes

def test_model_processes_get_a_clean_environment(computer):
    computer.patch.setenv("PYTHONHOME", "/app/bundle")
    computer.patch.setenv("LD_LIBRARY_PATH", "/app/bundle")
    computer.patch.setenv("LD_LIBRARY_PATH_ORIG", "/usr/local/cuda")
    computer.patch.delenv("PYTHONPATH", raising=False)
    runtime = computer.runtime()
    installed(runtime)
    variables = runtime.environment()
    assert variables["PYTHONHOME"] == "" and "PYTHONPATH" not in variables
    assert variables["LD_LIBRARY_PATH"] == "/usr/local/cuda"
    assert variables["PATH"].split(os.pathsep)[0] == str(runtime.python().parent)
    assert variables["RTSEG_DEVICE"] == "gpu" and 1 <= int(variables["OMP_NUM_THREADS"]) <= 8
    for name in ("TOTALSEG_HOME_DIR", "TOTALSEG_WEIGHTS_PATH", "MPLCONFIGDIR"):
        assert Path(variables[name]).is_relative_to(computer.root)


@pytest.mark.parametrize("text", [None, "{ cut", '{"send_usage_stats": true}', "[]"])
def test_usage_statistics_stay_off(computer, text):
    runtime = computer.runtime()
    config = computer.root / "totalsegmentator" / "config.json"
    if text is not None:
        config.parent.mkdir(parents=True)
        config.write_text(text)
    runtime.environment()
    settings = json.loads(config.read_text())
    assert settings["send_usage_stats"] is False and settings["prediction_counter"] == 0
    config.write_text(json.dumps({**settings, "prediction_counter": 7}))
    runtime.environment()
    assert json.loads(config.read_text())["prediction_counter"] == 7


def test_the_portal_process_imports_no_torch():
    code = "import sys, local_runtime; sys.exit('torch' in sys.modules or 'totalsegmentator' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0


# The pinned packages

@pytest.mark.parametrize("path", sorted((ROOT / "requirements-local").glob("*.txt")), ids=lambda path: path.stem)
def test_pins(path):
    pins = Pins(path)
    assert path.read_text().count("--hash=sha256:") == len(pins.files) > 100
    assert pins.python.startswith("3.12.") and pins.installed > pins.download > 3e8 and 100 < pins.longest < 150
    assert all(item["name"].endswith(".whl") for item in pins.files)
    assert {item["url"].split("/")[2] for item in pins.files} <= {"files.pythonhosted.org", "download-r2.pytorch.org"}
    versions = dict(item["requirement"].split("==") for item in pins.files)
    build = path.stem.rsplit("-", 1)[1]
    assert versions["torch"] == "2.8.0" + (f"+{build}" if build in ("cu126", "cu128") or path.stem == "linux-x64-cpu" else "")
    # 2.8.0 leaves a thread behind when the graphics card runs out of memory, and TotalSegmentator then never ends.
    assert local_runtime.numbers(versions["nnunetv2"]) >= (2, 8, 1)
    # The models give the same result on the server only with the same versions.
    for line in (ROOT / "requirements-worker.txt").read_text().splitlines():
        if "==" in line:
            name, version = line.lower().split("==")
            assert versions[name] == version, name
