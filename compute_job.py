"""One job of the compute server in a process of its own: python compute_job.py JOB_FOLDER.

The work is that of the Colab worker with the programs and packages of the container image. The uploaded archive is data:
only its images are unpacked, and nothing from it is executed or imported.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

from colab_vm_worker import Worker
from local_runtime import MIN_GPU_MB, nvidia_cards

APP_ROOT = Path(__file__).resolve().parent
DEVICE = os.environ.get("RTSEG_DEVICE") or "gpu"
MAX_BYTES = 8 * 1024 ** 3           # of one job, as sent and unpacked, like MAX_UPLOAD_BYTES of the portal
MAX_FILES, MAX_FILE_BYTES = 20_000, 256 * 1024 ** 2
RESERVE_BYTES = 5 * 1024 ** 3       # model weights and working space of a job
DISK_FULL = "The compute server has too little free disk space. Its administrator has to free some."
NO_GPU = ("The compute server has no access to an NVIDIA GPU. Its administrator has to install the NVIDIA Container "
          "Toolkit and start the container with --gpus.")
SILENT_DRIVER = "The NVIDIA driver of the compute server does not answer. Its administrator has to restart the container."
SMALL_SHARED_MEMORY = ("The container of the compute server has too little shared memory for the models. Its administrator has "
                       "to start it with --shm-size 8g.")
COMPLETE = ".rtsegmentator-complete"

# PyTorch also reports a GPU that is too new or too old for it. Only a calculation shows that it works.
PROBE = """
import json, torch
image, kernel = torch.ones(1, 1, 8, 8, 8).cuda(), torch.ones(1, 1, 3, 3, 3).cuda()
assert torch.nn.functional.conv3d(image, kernel).sum().item() == 5832
card = torch.cuda.get_device_properties(0)
print(json.dumps({"name": card.name, "memory_mb": card.total_memory // 1024 ** 2}))
"""


def check_machine():
    """(GPU, None) or (None, problem)."""
    gpu, problem = check_gpu() if DEVICE == "gpu" else (None, None)
    # nnU-Net passes the images between its processes through shared memory. Docker gives a container 64 MB.
    if not problem and shutil.disk_usage("/dev/shm").total < 10 ** 9:
        return None, SMALL_SHARED_MEMORY
    return gpu, problem


def check_gpu():
    """The test has a process of its own, so that the server occupies no GPU memory."""
    cards = nvidia_cards()
    if not cards:
        return None, NO_GPU if cards == [] else SILENT_DRIVER
    try:
        probe = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return None, SILENT_DRIVER
    if probe.returncode:
        reason = (probe.stderr.strip().splitlines() or ["no reason given"])[-1]
        return None, f"PyTorch cannot use the GPU of the compute server. {reason[:500]}"
    card = json.loads(probe.stdout.splitlines()[-1])
    if card["memory_mb"] < MIN_GPU_MB:
        return None, (f"The {card['name']} of the compute server has {card['memory_mb'] / 1024:.0f} GB of memory. "
                      "The models need at least 6 GB.")
    return card, None


class Job(Worker):
    machine = "compute server"

    def __init__(self, root):
        super().__init__(root)
        self.app = APP_ROOT
        self.weights = root.parents[1] / "weights"

    def extract(self, contents):
        entries = contents.infolist()
        safe = [re.fullmatch(r"job/input/([0-9]{6}\.dcm)", entry.filename) is not None
                and stat.S_IFMT(entry.external_attr >> 16) in (0, stat.S_IFREG) and not entry.flag_bits & 1
                and entry.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                and entry.file_size <= MAX_FILE_BYTES for entry in entries]
        size = sum(entry.file_size for entry in entries)
        if (not entries or not all(safe) or len({entry.filename for entry in entries}) != len(entries)
                or len(entries) > MAX_FILES or size > MAX_BYTES):
            raise RuntimeError("The uploaded archive is not one image series from the RTsegmentator app.")
        if shutil.disk_usage(self.root).free < size + RESERVE_BYTES:
            raise RuntimeError(DISK_FULL)
        (self.job / "input").mkdir(parents=True)
        for entry in entries:  # zipfile stops at the size that the entry declares.
            with contents.open(entry) as source, (self.job / "input" / Path(entry.filename).name).open("xb") as target:
                shutil.copyfileobj(source, target)

    def install(self):
        """Everything is in the image. A container can lose its GPU, and TotalSegmentator would then use the processor."""
        problem = check_machine()[1]
        if problem:
            self.state["code"] = "no_gpu"
            raise RuntimeError(problem)
        threads = str(max(1, min(8, len(os.sched_getaffinity(0)) - 1)))
        return dict(self.environment(), RTSEG_DEVICE=DEVICE, RTSEG_SCRATCH_ROOT=str(self.root / "scratch"),
                    TOTALSEG_WEIGHTS_PATH=str(self.weights), MPLCONFIGDIR=str(self.root / "settings/matplotlib"),
                    OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
                    PYTHONNOUSERSITE="1", PYTHONUTF8="1")

    def run_task(self, task, environment):
        self.remove_weights()
        super().run_task(task, environment)

    def remove_weights(self):
        """TotalSegmentator takes every existing folder for a complete one, also after a stopped download.

        So only folders stay that a finished prediction has used. Folders that this version of TotalSegmentator no
        longer names go as well. No other task runs at this moment.
        """
        from totalsegmentator.map_tasks_config import TASK_ID_WEIGHTS_CONFIGS
        named = {Path(entry.get("rel_path") or entry["foldername"]).parts[0] for entry in TASK_ID_WEIGHTS_CONFIGS.values()}
        self.weights.mkdir(exist_ok=True)
        for path in self.weights.iterdir():
            if path.name not in named or not (path / COMPLETE).is_file():
                shutil.rmtree(path) if path.is_dir() else path.unlink()

    def tidy(self, task):
        # The conversion can still fail after the prediction, for example when the model found nothing.
        if (self.state["tasks"][task]["status"] == "done"
                or (self.job / "external" / task / "prediction.nii.gz").is_file()):
            for path in self.weights.iterdir():
                if path.is_dir():
                    (path / COMPLETE).touch()
        super().tidy(task)

    def wait_for_release(self):
        """The server deletes the job, not the machine."""


if __name__ == "__main__":
    Job(Path(sys.argv[1])).run()
