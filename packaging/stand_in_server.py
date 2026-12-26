"""A compute server on this computer for check_artifact.py: compute_server.py of this repository without a model.

Everything runs as in the container image except the TotalSegmentator program, which finds three shapes of the synthetic
CT (desktop/selftest.py) by their Hounsfield units. The server needs Linux. On the other systems `sitecustomize` answers
its three questions about Linux. Needs the packages of packaging/requirements.txt.
"""
import os
import secrets
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = r'''
import os, shutil, sys
if sys.platform != "linux":
    listdir, disk_usage = os.listdir, shutil.disk_usage
    os.listdir = lambda path=".": [] if path == "/proc" else listdir(path)
    os.sched_getaffinity = lambda pid: set(range(os.cpu_count()))
    shutil.disk_usage = lambda path: disk_usage(os.path.expanduser("~") if path == "/dev/shm" else path)
'''
LABELS = {1: "prostate", 2: "kidney_left", 3: "vertebrae_L5"}
PROGRAM = r'''
import argparse
from pathlib import Path
import nibabel, numpy
parser = argparse.ArgumentParser()
for name in ("-i", "-o", "--task", "--device", "--nr_thr_saving"):
    parser.add_argument(name, required=True)
parser.add_argument("--ml", action="store_true", required=True)
options = parser.parse_args()
for path in (Path(options.i).parents[2] / "input").iterdir():
    assert b"SYNTHETIC" not in path.read_bytes().upper(), "The images still name the patient"
image = nibabel.load(options.i)
values = numpy.asarray(image.dataobj)
labels = numpy.select([abs(values - 90) < 5, abs(values - 200) < 5, abs(values - 700) < 5], [1, 2, 3], 0)
nibabel.save(nibabel.Nifti1Image(labels.astype(numpy.uint8), image.affine), options.o)
'''


def write_programs(folder):
    package = folder / "totalsegmentator"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "map_to_binary.py").write_text(f"class_map = {{'total': {LABELS}}}\n")
    (package / "map_tasks_config.py").write_text("TASK_ID_WEIGHTS_CONFIGS = {}\n")
    (folder / "sitecustomize.py").write_text(SITE)
    program, start = folder / "program.py", folder / "bin/TotalSegmentator"  # A Mac takes it for the package if they are in one folder.
    program.write_text(PROGRAM)
    start.parent.mkdir()
    if sys.platform == "win32":
        start.with_suffix(".cmd").write_text(f'@"{sys.executable}" "{program}" %*\n')
    else:
        start.write_text(f"#!/bin/sh\nexec '{sys.executable}' '{program}' \"$@\"\n")
        start.chmod(0o755)


@contextmanager
def compute_server(folder, log):
    """The environment that tells the app's self-test the address and the access key."""
    programs, data = folder / "programs", folder / "data"
    write_programs(programs)
    data.mkdir()
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    address, key = f"http://127.0.0.1:{port}", secrets.token_urlsafe(24)
    environment = {**os.environ, "PORT": str(port), "PORTAL_DATA": str(data), "RTSEG_COMPUTE_KEY": key, "RTSEG_DEVICE": "cpu",
                   "PYTHONPATH": str(programs), "PATH": os.pathsep.join([str(programs / "bin"), os.environ["PATH"]])}
    with log.open("wb") as output:
        server = subprocess.Popen([sys.executable, str(ROOT / "compute_server.py")], env=environment, stdin=subprocess.DEVNULL,
                                  stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 90
            while True:
                try:
                    urllib.request.urlopen(address + "/healthz", timeout=5).close()
                    break
                except OSError:
                    if server.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError(f"The compute server did not start: {log.read_text(errors='replace')}") from None
                    time.sleep(0.5)
            yield {"RTSEG_TEST_SERVER": address, "RTSEG_TEST_KEY": key}
            left = list((data / "jobs").iterdir())
            if left:
                raise RuntimeError(f"The app left jobs on the compute server: {left}")
        finally:
            server.terminate()
            server.wait(30)
