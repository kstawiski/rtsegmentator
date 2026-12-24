"""The desktop app's own model environment: hardware check, installation and status.

The portal never imports torch. A bundled uv puts a private Python with torch and TotalSegmentator below one folder:

    env/<id>/              Python and its packages; current.json names the folder in use
    weights/               model weights, which TotalSegmentator downloads at the first use of a model
    totalsegmentator/      TotalSegmentator's settings
    downloads/ cache/ tmp/ used by an installation only

The pinned packages are in requirements-local/, written by scripts/lock_local_runtime.py.
"""
from __future__ import annotations

import atexit
import concurrent.futures
import ctypes
import hashlib
import http.client
import json
import logging
import os
import platform
import re
import shutil
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path

from platform_support import WINDOWS, group_options, replace_file, stop_group

logger = logging.getLogger(__name__)
# docs/local-inference.md gives the source of each limit.
MIN_DRIVER = {"windows": (528, 33), "linux": (525, 60, 13)}
MIN_GPU_MB = 5500        # a 6 GB card
MIN_RAM_GB = 13.5        # a 16 GB computer, less what its firmware and graphics reserve
MIN_MACOS = (14, 0)
MIN_COMPUTE, CU128_COMPUTE = (6, 1), (7, 5)
RESERVE_BYTES = 4 * 10**9      # Python, the weights of the first models and working space
KEEP_DOWNLOADS_SECONDS = 7 * 86400
PATH_LIMIT = 259
# Variables of the app's own interpreter, or of the user's other Pythons, that would redirect ours.
FOREIGN = ("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONUSERBASE", "PYTHONEXECUTABLE", "PYTHONPLATLIBDIR",
           "__PYVENV_LAUNCHER__", "VIRTUAL_ENV", "CONDA_PREFIX", "_MEIPASS", "_MEIPASS2", "TCL_LIBRARY", "TK_LIBRARY",
           "_PYI_APPLICATION_HOME_DIR", "_PYI_ARCHIVE_FILE", "_PYI_PARENT_PROCESS_LEVEL",
           "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "DYLD_FRAMEWORK_PATH", "DYLD_INSERT_LIBRARIES")
STATISTICS_OFF = {"totalseg_id": "rtsegmentator", "send_usage_stats": False, "prediction_counter": 0,
                  "statistics_disclaimer_shown": True}

# Runs in the new environment. Its last line is the result.
CHECK = r"""
import importlib.metadata, json, sys, warnings
warnings.filterwarnings("ignore")
device, expected = sys.argv[1:]
import cv2, nibabel, numpy, pydicom, rt_utils, scipy.ndimage, SimpleITK, truststore
import torch, nnunetv2.inference.predict_from_raw_data
import totalsegmentator.python_api as api
from totalsegmentator.map_to_binary import class_map
found = importlib.metadata.version("TotalSegmentator")
assert found == expected and "total" in class_map, f"TotalSegmentator {found} instead of {expected}"
assert api.convert_device_to_string("mps") == "mps"
name = {"gpu": "cuda"}.get(device, device)
result = {"torch": torch.__version__, "totalsegmentator": found, "device": device, "name": None, "problem": None}
try:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch cannot use this graphics card")
        result["name"] = torch.cuda.get_device_name(0)
    torch.manual_seed(0)
    network = torch.nn.Sequential(torch.nn.Conv3d(1, 8, 3, padding=1), torch.nn.InstanceNorm3d(8, affine=True),
                                  torch.nn.LeakyReLU(), torch.nn.ConvTranspose3d(8, 2, 2, stride=2))
    image = torch.randn(1, 1, 16, 16, 16)
    with torch.inference_mode():
        reference = network(image)
        answer = network.to(name)(image.to(name)).cpu()
    if not torch.allclose(answer, reference, atol=1e-2):
        raise RuntimeError("the graphics card gave a different result than the processor")
except Exception as error:
    result["problem"] = f"{type(error).__name__}: {error}"
print(json.dumps(result))
"""


class RuntimeBusy(RuntimeError):
    """An installation is running."""


class Problem(RuntimeError):
    """The message is ready for the user."""


class Cancelled(Exception):
    pass


def long_path(path: Path) -> str:
    """Windows opens names beyond 259 characters only in this form. The torch headers have such names."""
    path = os.path.abspath(path)
    return path if not WINDOWS or path.startswith("\\\\") else "\\\\?\\" + path


def delete(path: Path):
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(long_path(path), ignore_errors=True)
    else:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def folder_size(path) -> int:
    total = 0
    with os.scandir(path) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                total += folder_size(entry.path)
            elif entry.is_file(follow_symlinks=False):
                total += entry.stat(follow_symlinks=False).st_size
    return total


def plain_path(path: Path) -> Path:
    """The short name of an existing Windows folder such as C:\\Users\\Łukasz, which SimpleITK cannot open for NIfTI files.
    The path itself when it needs no change or Windows has no short name for it."""
    if WINDOWS and not str(path).isascii():
        buffer = ctypes.create_unicode_buffer(32768)
        if ctypes.WinDLL("kernel32").GetShortPathNameW(str(path), buffer, len(buffer)) and buffer.value.isascii():
            return Path(buffer.value)
    return Path(path)


def clean_environment() -> dict[str, str]:
    environment = {name: value for name, value in os.environ.items()
                   if name.upper() not in FOREIGN and not name.upper().startswith(("UV_", "PIP_"))}
    if os.environ.get("LD_LIBRARY_PATH_ORIG"):       # what PyInstaller replaced
        environment["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH_ORIG"]
    return environment


def output_of(command, timeout=10) -> str | None:
    try:
        result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
                                timeout=timeout, env=clean_environment(), **group_options())
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


# Hardware ---------------------------------------------------------------------------------------------------------

def system() -> tuple[str, str]:
    """Operating system and the processor's own architecture, also when this process runs under emulation."""
    name = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    machine = platform.machine().lower()
    arch = {"amd64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(machine, machine or "unknown")
    if name == "macos" and output_of(["/usr/sbin/sysctl", "-n", "hw.optional.arm64"]) == "1":
        arch = "arm64"
    if name == "windows":
        emulated, native = ctypes.c_ushort(), ctypes.c_ushort()
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        if kernel.IsWow64Process2(ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.byref(emulated),
                                  ctypes.byref(native)) and native.value == 0xAA64:
            arch = "arm64"
    return name, arch


def memory_gb() -> float:
    if not WINDOWS:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1024**3

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), *(
            (name, ctypes.c_ulonglong) for name in ("total", "free", "page", "page_free", "virtual", "virtual_free", "ext"))]
    status = Status(length=ctypes.sizeof(Status))
    ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(status))
    return status.total / 1024**3


def numbers(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text))


def nvidia_programs() -> list[str]:
    places = [shutil.which("nvidia-smi")]
    if WINDOWS:
        places += [os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe"),
                   os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"),
                                "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe")]
    else:
        places += ["/usr/bin/nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi"]
    return list(dict.fromkeys(place for place in places if place and os.path.isfile(place)))


def nvidia_cards() -> list[dict] | None:
    """Every NVIDIA card in the order of nvidia-smi. None when a driver is installed but does not answer."""
    programs = nvidia_programs()
    # Old drivers do not know compute_cap and refuse the whole question.
    for fields in ("name,memory.total,driver_version,uuid,compute_cap", "name,memory.total,driver_version,uuid"):
        for program in programs:
            answer = output_of([program, f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
            if answer is None:
                continue
            cards = []
            for line in answer.splitlines():
                values = [value.strip() for value in line.split(",")]
                if len(values) >= 4 and values[1].isdigit():
                    cards.append({"name": values[0], "memory_mb": int(values[1]), "driver": values[2], "uuid": values[3],
                                  "compute": numbers(values[4])[:2] if len(values) > 4 else ()})
            return cards
    return None if programs else []


def detect() -> dict:
    """What hardware() reports, without the disk, and what the installation needs to know about the graphics card."""
    name, arch = system()
    ram = round(memory_gb(), 1)
    found = {"os": name, "arch": arch, "ram_gb": ram, "gpu": {"kind": None, "name": None, "memory_mb": None},
             "device": "cpu", "capable": False, "installable": False, "reason": "", "build": "cpu", "uuid": None}
    if name == "macos":
        return detect_mac(found)
    if arch != "x64":
        # Windows 11 runs the packages for x64 processors on ARM, but no NVIDIA driver goes with them.
        found["installable"] = name == "windows"
        found["reason"] = ("PyTorch cannot use the graphics of Windows computers with an ARM processor."
                           if name == "windows" else "Local models need a processor of the Intel or AMD type (x64).")
        return found
    found["installable"] = True
    cards = nvidia_cards()
    if not cards:
        found["reason"] = ("The NVIDIA driver does not answer. Restart the computer or install the driver again."
                           if cards is None else "No NVIDIA graphics card was found.")
        return found

    def problem(card):
        if card["compute"] and card["compute"] < MIN_COMPUTE:
            return f"The {card['name']} is too old for current versions of PyTorch."
        if numbers(card["driver"]) < MIN_DRIVER[name]:
            return (f"The NVIDIA driver {card['driver']} is too old. Install version "
                    f"{'.'.join(map(str, MIN_DRIVER[name]))} or newer from nvidia.com/drivers and start the app again.")
        if card["memory_mb"] < MIN_GPU_MB:
            return (f"The {card['name']} has {card['memory_mb'] / 1024:.0f} GB of graphics memory. "
                    "The models need at least 6 GB.")
        return ""
    card = max(cards, key=lambda item: (not problem(item), item["memory_mb"]))
    found["gpu"] = {"kind": "cuda", "name": card["name"], "memory_mb": card["memory_mb"]}
    # Builds for CUDA 12.8 know the RTX 50 series, builds for CUDA 12.6 still know the GTX 10 series.
    found["build"] = "cu128" if card["compute"] >= CU128_COMPUTE else "cu126"
    found["uuid"] = card["uuid"] if len(cards) > 1 else None
    found["reason"] = problem(card)
    if not found["reason"]:
        found["device"] = "gpu"
        found["reason"] = memory_problem(ram) or f"{card['name']} with {card['memory_mb'] / 1024:.0f} GB of graphics memory."
        found["capable"] = not memory_problem(ram)
    return found


def detect_mac(found: dict) -> dict:
    if found["arch"] != "arm64":
        found["reason"] = "PyTorch no longer supports Macs with an Intel processor."
        return found
    ram = found["ram_gb"]
    chip = output_of(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]) or "Apple silicon"
    found["gpu"] = {"kind": "mps", "name": chip, "memory_mb": round(ram * 1024)}
    if numbers(platform.mac_ver()[0]) < MIN_MACOS:
        found["reason"] = f"Local models need macOS {MIN_MACOS[0]} or newer."
        return found
    found.update(installable=True, device="mps", capable=not memory_problem(ram),
                 reason=memory_problem(ram) or f"{chip} with {ram:.0f} GB of memory.")
    return found


def memory_problem(ram: float) -> str:
    return "" if ram >= MIN_RAM_GB else f"The computer has {ram:.0f} GB of memory. The models need 16 GB."


# Pinned packages --------------------------------------------------------------------------------------------------

class Pins:
    """One file of requirements-local/."""
    def __init__(self, path: Path):
        text = path.read_text(encoding="utf-8")
        self.path = path
        self.id = hashlib.sha256(text.encode()).hexdigest()
        self.python = re.search(r"^# python (\S+)", text, re.M).group(1)
        self.installed = int(re.search(r"^# installed (\d+)", text, re.M).group(1))
        self.longest = int(re.search(r"^# longest (\d+)", text, re.M).group(1))
        self.files = [{"size": int(size), "url": url, "requirement": requirement, "sha256": digest,
                       "name": urllib.parse.unquote(url.rsplit("/", 1)[1])}
                      for size, url, requirement, digest in
                      re.findall(r"^# (\d+) (\S+)\n(\S+) --hash=sha256:([0-9a-f]{64})$", text, re.M)]
        self.download = sum(item["size"] for item in self.files)
        self.totalsegmentator = next(item["requirement"].split("==")[1] for item in self.files
                                     if item["requirement"].lower().startswith("totalsegmentator=="))

    @property
    def hosts(self) -> str:
        return ", ".join(sorted({urllib.parse.urlsplit(item["url"]).hostname for item in self.files}
                                | {"github.com", "releases.astral.sh"}))


def gigabytes(count: float) -> str:
    return f"{count / 1e9:.1f} GB"


# Failures ---------------------------------------------------------------------------------------------------------

def blocked(text: str) -> str | None:
    if re.search(r"group policy|Application Control|(?:WinError|os error) (?:1260|4551)\b", text, re.I):
        return ("The security policy of this computer blocks programs that are installed for one user. "
                "Ask your IT department to allow the app's folder or use Google Colab.")
    if re.search(r"(?:WinError|os error) (?:225|226)\b|contains a virus", text, re.I):
        return "The antivirus program blocked a file of the installation. Ask your IT department to allow the app's folder."
    return None


def explain(text: str, hosts: str) -> str | None:
    """Plain advice for the error text of Python or uv, or None when the text is not a known one."""
    def says(pattern):
        return re.search(pattern, text, re.I)
    if blocked(text):
        return blocked(text)
    if says(r"No space left|not enough space|quota exceeded|(?:WinError|os error) (?:112|39)\b"):
        return "The disk is full. Free some space and start the installation again."
    if says(r"(?:WinError|os error) 206\b|name too long|path too long"):
        return "The folder of the app has a name that is too long for Windows. Install the app for a user with a shorter name."
    if says(r"certificate|CERTIFICATE_VERIFY|UnknownIssuer|SSLError|\[SSL"):
        return ("The secure connection could not be verified. Networks that inspect encrypted traffic cause this. "
                "Ask your IT department to add its certificate to this computer or to exempt these addresses: " + hosts)
    if says(r"\b407\b|proxy authentication"):
        return ("The network's proxy asks for a sign-in, which the installation cannot give. "
                "Ask your IT department to allow these addresses without a sign-in: " + hosts)
    if says(r"\b(?:403|451)\b|tunnel connection failed|unsuccessful tunnel"):
        return "The network refused the download. Ask your IT department to allow these addresses: " + hosts
    if says(r"getaddrinfo|name or service|nodename|name resolution|dns error|failed to lookup|refused|timed out|timeout|"
            r"unreachable|connection (?:was )?(?:reset|aborted|closed)|forcibly closed|error sending request|"
            r"network|remote end closed|broken pipe"):
        return ("The download was interrupted. Check the internet connection and start the installation again. "
                "Files that are already complete are kept.")
    if says(r"Access is denied|being used by another process|permission denied|(?:WinError|os error) (?:5|32|33)\b"):
        return ("Another program, often the antivirus, keeps a file of the installation locked. "
                "Wait a minute and start the installation again.")
    return None


# The environment --------------------------------------------------------------------------------------------------

class LocalRuntime:
    """One process at a time may use a root folder. Every public method is safe to call from any thread."""

    def __init__(self, root: Path, app_root: Path, uv: Path | None = None):
        self.root, self.app_root = Path(root).absolute(), Path(app_root).absolute()
        self._uv = uv or os.environ.get("RTSEG_UV") or shutil.which("uv")
        self._lock = threading.RLock()
        self._hardware_lock = threading.Lock()
        self._hardware = None
        self._cancel = threading.Event()
        self._thread = None
        self._step = ("", None, None)        # detail, progress, device
        self._error = None
        self._tidying = threading.Thread(target=self._tidy, name="local-runtime-tidy", daemon=True)
        self._tidying.start()
        atexit.register(self._stop)          # the app closes during an installation: leave no uv behind

    # Public API
    def hardware(self) -> dict:
        report = {name: value for name, value in self._found().items() if name not in ("build", "uuid")}
        report["gpu"] = dict(report["gpu"])
        report["disk_free_gb"] = round(self._free() / 1e9, 1)
        if report["capable"] and self._current() is None:
            try:
                self._require_space(self._pins(report["device"]))
            except Problem as error:
                report.update(capable=False, reason=str(error))
        return report

    def status(self) -> dict:
        with self._lock:
            running, (detail, progress, device), error = self._running(), self._step, self._error
        if running:
            return {"state": "installing", "detail": detail, "progress": progress, "device": device,
                    "size_bytes": None, "error": None}
        current = self._current()
        if current:
            state = "ready" if self._up_to_date(current) else "outdated"
            detail = {"ready": f"TotalSegmentator {current['totalsegmentator']} and PyTorch {current['torch']}.",
                      "outdated": "The app was updated and needs newer model software. Install it to use local models."}[state]
            return {"state": state, "detail": detail, "progress": None, "device": current["device"],
                    "size_bytes": current["size_bytes"], "error": error}
        return {"state": "failed" if error else "absent", "detail": "" if error else self._offer(), "progress": None,
                "device": None, "size_bytes": None, "error": error}

    def install(self, device: str | None = None) -> None:
        with self._lock:
            if self._running():
                raise RuntimeBusy("The installation is already running.")
            self._cancel.clear()
            self._error, self._step = None, ("Checking the computer", 0, device)
            self._thread = threading.Thread(target=self._install, args=(device,), name="local-runtime", daemon=True)
            self._thread.start()

    def cancel(self) -> None:
        """Ask a running installation to stop. status() leaves "installing" when it has, at once or after a stalled
        connection's timeout of 30 seconds."""
        with self._lock:
            self._cancel.set()
            self._step = ("Cancelling", *self._step[1:])

    def remove(self) -> None:
        """Delete the environment, its downloads and all model weights."""
        with self._lock:
            if self._running():
                raise RuntimeBusy("The installation is still running. Cancel it first.")
            self._tidying.join()
            self._error = None
            for name in ("current.json", "env", "downloads", "cache", "tmp", "weights", "totalsegmentator", "install.log"):
                delete(self.root / name)

    def python(self) -> Path | None:
        current = self._current()
        return self.root / current["python"] if current and self._up_to_date(current) and not self._running() else None

    def environment(self) -> dict[str, str]:
        """Variables to put over the portal's environment for a model process."""
        current = self._current()
        return (self._variables(current["device"], self.root / current["python"]) if current
                else self._variables(self._found()["device"], None))

    # State
    def _variables(self, device: str, python: Path | None) -> dict[str, str]:
        found = self._found()
        self._statistics_off()
        threads = str(max(1, min(8, (os.cpu_count() or 2) - 1)))     # one processor stays free for the app
        variables = {"RTSEG_DEVICE": device, "TOTALSEG_HOME_DIR": str(self.root / "totalsegmentator"),
                     "TOTALSEG_WEIGHTS_PATH": str(self.root / "weights"),
                     "MPLCONFIGDIR": str(self.root / "totalsegmentator" / "matplotlib"),
                     "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads,
                     "PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1"}
        if python:
            variables["PATH"] = os.pathsep.join([str(python.parent), *filter(None, [os.environ.get("PATH")])])
        if device == "mps":
            variables["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        if device == "gpu" and found["uuid"] and not os.environ.get("CUDA_VISIBLE_DEVICES"):
            variables["CUDA_VISIBLE_DEVICES"] = found["uuid"]
        # An empty value is the only way to undo an inherited variable by adding to the environment.
        variables.update({name: "" for name in FOREIGN if name in os.environ})
        if os.environ.get("LD_LIBRARY_PATH_ORIG"):
            variables["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH_ORIG"]
        return variables

    def _found(self) -> dict:
        with self._hardware_lock:
            if self._hardware is None:
                try:
                    self._hardware = detect()
                except Exception:
                    logger.exception("hardware check failed")
                    self._hardware = {"os": sys.platform, "arch": platform.machine(), "ram_gb": 0.0,
                                      "gpu": {"kind": None, "name": None, "memory_mb": None}, "device": "cpu",
                                      "capable": False, "installable": False, "build": "cpu", "uuid": None,
                                      "reason": "The hardware of this computer could not be checked."}
            return self._hardware

    def _running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _stop(self):
        self._cancel.set()
        if self._running():
            self._thread.join(5)

    def _current(self) -> dict | None:
        try:
            current = json.loads((self.root / "current.json").read_text(encoding="utf-8"))
            return current if (self.root / current["python"]).is_file() else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _up_to_date(self, current: dict) -> bool:
        try:
            return Pins(self._pin_file(current["variant"])).id == current["pins"]
        except (OSError, AttributeError):
            return False

    def _pin_file(self, variant: str) -> Path:
        return self.app_root / "requirements-local" / f"{variant}.txt"

    def _pins(self, device: str) -> Pins:
        found = self._found()
        variant = ("macos-arm64" if found["os"] == "macos" else
                   f"{found['os']}-x64-{found['build'] if device == 'gpu' else 'cpu'}")
        try:
            return Pins(self._pin_file(variant))
        except OSError:
            raise Problem("The app's list of model software is missing. Install the app again.") from None

    def _offer(self) -> str:
        found = self._found()
        if not found["installable"]:
            return "Local models cannot be installed on this computer. " + found["reason"]
        try:
            pins = self._pins(found["device"])
        except Problem as error:
            return str(error)
        kept = sum(self._present(item) for item in pins.files)
        return (f"Not installed. The download is {gigabytes(pins.download)}"
                + (f", of which {gigabytes(kept)} is already here" if kept > 5e7 else "")
                + f". The installation needs {gigabytes(pins.installed + pins.download + RESERVE_BYTES)} of free disk space.")

    def _free(self) -> int:
        folder = self.root
        while not folder.exists() and folder != folder.parent:
            folder = folder.parent
        try:
            return shutil.disk_usage(folder).free
        except OSError:
            return 0

    def _require_space(self, pins: Pins):
        needed = pins.installed + pins.download - sum(self._present(item) for item in pins.files) + RESERVE_BYTES
        free = self._free()
        if free < needed:
            raise Problem(f"The disk has {gigabytes(free)} free. The installation needs {gigabytes(needed)}.")

    def _statistics_off(self):
        """TotalSegmentator reports every run to its authors unless this file says no."""
        folder = self.root / "totalsegmentator"
        path = folder / "config.json"
        try:
            if json.loads(path.read_text(encoding="utf-8"))["send_usage_stats"] is False:
                return
        except (OSError, ValueError, KeyError, TypeError):
            pass
        folder.mkdir(parents=True, exist_ok=True)
        partial = folder / f"config-{uuid.uuid4().hex}.partial"
        partial.write_text(json.dumps(STATISTICS_OFF), encoding="utf-8")
        replace_file(partial, path)

    def _tidy(self):
        """Remove what an interrupted installation, an update or a stopped weight download left behind."""
        try:
            current = self._current()
            keep = Path(current["python"]).parts[1] if current else None
            for folder in self._children("env"):
                if folder.name != keep:
                    delete(folder)
            delete(self.root / "cache")
            delete(self.root / "tmp")
            pinned = {item["name"]: item["size"] for path in (self.app_root / "requirements-local").glob("*.txt")
                      for item in Pins(path).files}
            for path in self._children("downloads"):
                if (path.name.removesuffix(".part") not in pinned
                        or path.stat().st_mtime < time.time() - KEEP_DOWNLOADS_SECONDS):
                    delete(path)
            delete(self.root / "weights" / "tmp_download_file.zip")
            for folder in self._children("weights"):
                checkpoints = list(folder.rglob("*.pth"))
                # TotalSegmentator takes an existing folder for a complete one. A cut-off checkpoint is no ZIP file.
                if folder.is_dir() and not (checkpoints and all(map(zipfile.is_zipfile, checkpoints))):
                    delete(folder)
        except Exception:
            logger.exception("tidying the local model environment failed")

    def _children(self, name: str) -> list[Path]:
        folder = self.root / name
        return list(folder.iterdir()) if folder.is_dir() else []

    # Installation
    def _install(self, device):
        self._tidying.join()
        target = self.root / "env" / uuid.uuid4().hex[:8]
        started = time.monotonic()
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            (self.root / "install.log").write_text("", encoding="utf-8")
            self._build(target, device)
            self._log(f"finished after {time.monotonic() - started:.0f} s")
        except Cancelled:
            self._log("cancelled")
        except Exception as error:
            self._log(f"{type(error).__name__}: {error}")
            if not isinstance(error, (Problem, OSError)):
                logger.exception("installing the local model environment failed")
            message = str(error) if isinstance(error, Problem) else explain(f"{type(error).__name__}: {error}", "github.com")
            with self._lock:
                self._error = message or (f"The installation stopped ({type(error).__name__}: {error}). "
                                          f"Details are in {self.root / 'install.log'}")
        finally:
            current = self._current()
            if not current or not (self.root / current["python"]).is_relative_to(target):
                delete(target)
            delete(self.root / "cache")
            delete(self.root / "tmp")

    def _build(self, target: Path, device):
        found = self._found()
        device = device or found["device"]
        if not found["installable"]:
            raise Problem(found["reason"])
        if device not in ("cpu", {"cuda": "gpu", "mps": "mps"}.get(found["gpu"]["kind"])):
            raise Problem(f"This computer has no graphics card for the setting \"{device}\". {found['reason']}")
        if not self._uv or not Path(self._uv).is_file():
            raise Problem("The installation program uv is missing. Install the app again.")
        pins = self._pins(device)
        self._report("Checking the computer", 0, device)
        longest = len(str(target / "venv/Lib/site-packages")) + 1 + pins.longest
        if found["os"] == "windows" and longest > PATH_LIMIT:
            raise Problem(f"The folder {self.root} is {longest - PATH_LIMIT} characters too long for Windows.")
        for folder in self._children("env"):
            current = self._current()
            if not current or folder.name != Path(current["python"]).parts[1]:
                delete(folder)
        self._require_space(pins)
        self._download(pins)

        self._report("Installing Python", 80)
        key = {"windows": "windows-x86_64-none", "macos": "macos-aarch64-none", "linux": "linux-x86_64-gnu"}[found["os"]]
        key = f"cpython-{pins.python}-{key}"
        self._uv_run(["python", "install", "--no-bin", key], pins, target, timeout=1800, offline=False)
        base = target / "python" / key / ("python.exe" if WINDOWS else "bin/python3")
        self._uv_run(["venv", "--no-project", "--python", str(base), str(target / "venv")], pins, target, timeout=600)
        scripts = target / "venv" / ("Scripts" if WINDOWS else "bin")
        python = scripts / ("python.exe" if WINDOWS else "python")

        def unpacked():
            try:
                count = len(os.listdir(self.root / "cache" / "archive-v0"))
            except OSError:
                count = 0
            count = min(count, len(pins.files))
            self._report(f"Unpacking {count} of {len(pins.files)} packages", 82 + 12 * count // len(pins.files))
        self._uv_run(["pip", "install", "--python", str(python), "--no-deps", "--no-index", "--only-binary", ":all:",
                      "--find-links", str(self.root / "downloads"), "--require-hashes", "-r", str(pins.path)],
                     pins, target, timeout=7200, tick=unpacked)
        self._finish_packages(python)

        self._report("Testing the installation", 95)
        result = self._check(python, device, pins)
        self._report("Finishing", 99)
        size = folder_size(long_path(target))
        self._statistics_off()
        if self._cancel.is_set():
            raise Cancelled
        partial = self.root / "current.partial"
        partial.write_text(json.dumps({
            "python": python.relative_to(self.root).as_posix(), "variant": pins.path.stem, "pins": pins.id,
            "device": device, "torch": result["torch"], "totalsegmentator": result["totalsegmentator"],
            "size_bytes": size}), encoding="utf-8")
        replace_file(partial, self.root / "current.json")
        delete(self.root / "downloads")

    def _finish_packages(self, python: Path):
        packages = next((python.parents[1]).glob("Lib/site-packages" if WINDOWS else "lib/python*/site-packages"))
        # Model weights are downloaded later by the requests package, which would ignore the system's certificates.
        (packages / "rtsegmentator_certificates.pth").write_text(
            "import truststore; truststore.inject_into_ssl()\n", encoding="utf-8")
        for library in (packages / "torch" / "lib").glob("*.lib"):       # up to 2.8 GB, for compiling extensions only
            delete(library)
        # TotalSegmentator 2.17 loses the device name on processors and Apple GPUs, which stops its task "teeth"
        # (corrected upstream in pull request 645).
        api = packages / "totalsegmentator" / "python_api.py"
        text = api.read_text(encoding="utf-8")
        old = "        else:\n            return device.type\n"
        if text.count(old) != 1:
            raise RuntimeError("TotalSegmentator's python_api.py differs from the pinned version")
        delete(api)
        api.write_text(text.replace(old, old + "    return device\n"), encoding="utf-8")

    def _check(self, python: Path, device: str, pins: Pins) -> dict:
        environment = {**clean_environment(), **self._variables(device, python)}
        environment.pop("PYTORCH_ENABLE_MPS_FALLBACK", None)
        code, output = self._run([str(python), "-P", "-c", CHECK, device, pins.totalsegmentator], environment, timeout=1800)
        try:
            result = json.loads(output.strip().splitlines()[-1])
        except (ValueError, IndexError):
            code, result = code or 1, {}
        if code:
            raise Problem(blocked(output) or f"The test of the installation failed ({' '.join(output.split())[-300:]}). "
                                             f"Details are in {self.root / 'install.log'}")
        if result["problem"]:
            advice = ("Update the NVIDIA driver from nvidia.com/drivers and try again. " if device == "gpu" else "")
            raise Problem(f"The graphics card failed the test ({result['problem']}). {advice}"
                          "You can also install the slow version for the processor or use Google Colab.")
        return result

    def _uv_run(self, arguments, pins, target, *, timeout, offline=True, tick=None):
        temporary = self.root / "tmp"
        temporary.mkdir(parents=True, exist_ok=True)
        environment = {**clean_environment(), "UV_CACHE_DIR": str(self.root / "cache"),
                       "UV_PYTHON_INSTALL_DIR": str(target / "python"), "UV_PYTHON_INSTALL_BIN": "0",
                       "UV_PYTHON_INSTALL_REGISTRY": "0", "UV_NO_CONFIG": "1", "UV_NO_PROGRESS": "1",
                       "UV_SYSTEM_CERTS": "1", "TMPDIR": str(temporary), "TEMP": str(temporary), "TMP": str(temporary)}
        if offline:
            environment["UV_OFFLINE"] = "1"
        else:
            for scheme, proxy in urllib.request.getproxies().items():     # also the settings of Windows and macOS
                if scheme in ("http", "https", "all", "no"):
                    environment[f"{scheme.upper()}_PROXY"] = proxy
        code, output = self._run([str(self._uv), *arguments], environment, timeout=timeout, tick=tick)
        if code:
            raise Problem(explain(output, pins.hosts) or
                          f"A step of the installation failed ({' '.join(output.split())[-300:]}). "
                          f"Details are in {self.root / 'install.log'}")

    def _run(self, command, environment, *, timeout, tick=None) -> tuple[int, str]:
        self._log("$ " + subprocess.list2cmdline("..." if part is CHECK else part for part in command))
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace", env=environment, cwd=self.root,
                                   **group_options())
        deadline = time.monotonic() + timeout
        try:
            while True:
                try:
                    output = process.communicate(timeout=0.5)[0]
                    break
                except subprocess.TimeoutExpired:
                    if self._cancel.is_set():
                        raise Cancelled from None
                    if time.monotonic() > deadline:
                        raise Problem("The installation did not finish in time. Start it again.") from None
                    if tick:
                        tick()
        finally:
            if process.poll() is None:
                stop_group(process, 0)
                process.communicate()
        self._log(output)
        return process.returncode, output

    # Downloads
    def _present(self, item: dict) -> int:
        for name in (item["name"], item["name"] + ".part"):
            try:
                return min(item["size"], (self.root / "downloads" / name).stat().st_size)
            except OSError:
                continue
        return 0

    def _download(self, pins: Pins):
        folder = self.root / "downloads"
        folder.mkdir(parents=True, exist_ok=True)
        counted = threading.Lock()
        done = sum(self._present(item) for item in pins.files)
        halt = threading.Event()

        def advance(count):
            nonlocal done
            with counted:
                done += count
                self._report(f"Downloading {gigabytes(done)} of {gigabytes(pins.download)}", 80 * done // pins.download)
        advance(0)
        opener = self._opener()
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            jobs = [pool.submit(self._fetch, item, folder, opener, advance, halt)
                    for item in sorted(pins.files, key=lambda item: -item["size"])]
            try:
                for job in concurrent.futures.as_completed(jobs):
                    job.result()
            except (OSError, http.client.HTTPException) as error:
                raise Problem(explain(f"{type(error).__name__}: {error}", pins.hosts) or
                              f"The download failed ({type(error).__name__}: {error}). Start the installation again.") from error
            finally:
                halt.set()
                pool.shutdown(cancel_futures=True)

    @staticmethod
    def _opener():
        try:
            import truststore       # certificates of Windows and macOS, including those an IT department added
            context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        except ImportError:
            context = ssl.create_default_context()
        return urllib.request.build_opener(urllib.request.HTTPSHandler(context=context))

    def _fetch(self, item: dict, folder: Path, opener, advance, halt):
        """Download one wheel, continuing a partial file, until its checksum is right."""
        target, partial = folder / item["name"], folder / (item["name"] + ".part")
        if target.is_file() and target.stat().st_size == item["size"]:
            return
        failures = damaged = 0
        while True:
            have = partial.stat().st_size if partial.exists() else 0
            if have == item["size"]:
                digest = hashlib.sha256()
                with open(partial, "rb") as stream:
                    while chunk := stream.read(1 << 20):
                        self._stop_if(halt)
                        digest.update(chunk)
                if digest.hexdigest() == item["sha256"]:
                    return replace_file(partial, target)
                damaged += 1
                if damaged == 2:
                    delete(partial)
                    raise Problem(f"The file {item['name']} arrived damaged twice. The network may be changing downloads. "
                                  "Try again from another network or ask your IT department.")
            if have >= item["size"]:
                delete(partial)
                advance(-min(have, item["size"]))
                have = 0
            before = have
            try:
                request = urllib.request.Request(item["url"], headers={
                    "User-Agent": "RTsegmentator", **({"Range": f"bytes={have}-"} if have else {})})
                with opener.open(request, timeout=30) as response:
                    if have and response.status != 206:
                        advance(-have)
                        have = before = 0
                    length = response.headers.get("Content-Length")
                    if length and have + int(length) != item["size"]:
                        raise Problem(f"The network answered with something else than the file {item['name']}. "
                                      "Sign in to the network if it has a sign-in page, then try again.")
                    with open(partial, "ab" if have else "wb") as stream:
                        while have < item["size"] and (chunk := response.read(min(1 << 18, item["size"] - have))):
                            self._stop_if(halt)
                            stream.write(chunk)
                            have += len(chunk)
                            advance(len(chunk))
                if have < item["size"]:
                    raise ConnectionError("connection closed before the end of the file")
            except (OSError, http.client.HTTPException) as error:
                failures = 1 if have > before else failures + 1
                refused = isinstance(error, urllib.error.HTTPError) and error.code < 500 and error.code not in (408, 429)
                text = f"{error}"
                if (refused or failures == 5 or "certificate" in text.lower() or "407" in text
                        or getattr(error, "errno", None) in (13, 28) or getattr(error, "winerror", None) in (5, 112, 225, 226)):
                    raise
                self._log(f"{item['name']}: {type(error).__name__}: {error}; trying again at {have} bytes")
                self._stop_if(halt, 2 ** failures)

    def _stop_if(self, halt: threading.Event, wait: float = 0):
        deadline = time.monotonic() + wait
        while True:
            if self._cancel.is_set() or halt.is_set():
                raise Cancelled
            if time.monotonic() >= deadline:
                return
            time.sleep(0.2)

    def _report(self, detail: str, progress: int, device: str | None = None):
        with self._lock:
            if self._cancel.is_set():
                return
            self._step = (detail, max(0, min(99, progress)), device or self._step[2])

    def _log(self, text: str):
        try:
            with open(self.root / "install.log", "a", encoding="utf-8") as stream:
                stream.write(f"{time.strftime('%H:%M:%S')} {text.rstrip()}\n")
        except OSError:
            pass
