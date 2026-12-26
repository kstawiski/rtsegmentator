"""An interrupted first run on the compute server downloaded all parts of a model again, up to six of 435 MB."""
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

from run_totalsegmentator import COMPLETE, UNPACKING

ROOT = Path(__file__).parents[1]
# The functions of TotalSegmentator 2.18.0 that matter here. A part with the name in STOP ends in the middle of unpacking.
LIBS = '''
import os, sys, zipfile
from pathlib import Path

def download_url_and_unpack(url, config_dir):
    print("downloading", Path(url).stem, flush=True)
    with zipfile.ZipFile(url) as archive:
        for name in archive.namelist():
            if name.startswith(os.environ.get("STOP", "-")) and name.endswith("checkpoint_final.pth"):
                (Path(config_dir) / name).parent.mkdir(parents=True)
                (Path(config_dir) / name).write_bytes(archive.read(name)[:9])
                if os.environ["HOW"] == "error": raise OSError("No space left on device")
                os._exit(9)
            archive.extract(name, config_dir)

def download_model_with_license_and_unpack(task_name, config_dir):
    print("No licence number")
    return False
'''
PROGRAM = '''
import os, sys
from pathlib import Path
from totalsegmentator import libs

def main():
    weights = Path(os.environ["TOTALSEG_WEIGHTS_PATH"])
    for part in sys.argv[1:]:
        if not (weights / part).exists():
            libs.download_url_and_unpack(f"{os.environ['SOURCE']}/{part}.zip", (weights / part).parent)
    if libs.download_model_with_license_and_unpack("teeth", weights) is not False: return 5
    print("segmented with", *sorted(path.name for path in weights.iterdir()))
'''


@pytest.fixture
def program(tmp_path):
    package, source, weights = tmp_path / "python/totalsegmentator", tmp_path / "source", tmp_path / "weights"
    for folder in (package / "bin", source, weights / "lightning_models"):
        folder.mkdir(parents=True)
    for name, text in (("__init__", ""), ("libs", LIBS), ("bin/__init__", ""), ("bin/TotalSegmentator", PROGRAM)):
        (package / f"{name}.py").write_text(text)
    for part in ("Dataset1", "Dataset2", "Dataset3"):
        with zipfile.ZipFile(source / f"{part}.zip", "w") as archive:
            for name in ("dataset.json", "fold_0/checkpoint_final.pth", "plans.json"):
                archive.writestr(f"{part}/{name}", f"{part} {name} " * 100)
            archive.writestr(f"__MACOSX/{part}", "")

    def run(*parts, **environment):
        result = subprocess.run([sys.executable, str(ROOT / "run_totalsegmentator.py"), *parts], text=True, capture_output=True,
                                env={**os.environ, "PYTHONPATH": str(package.parent), "SOURCE": str(source),
                                     "TOTALSEG_WEIGHTS_PATH": str(weights), **environment})
        return result.returncode, [line.split()[1] for line in result.stdout.splitlines() if line.startswith("downloading")]
    return run, weights


@pytest.mark.parametrize("how,code", [("killed", 9), ("error", 1)])
def test_complete_parts_stay_and_a_cut_part_is_never_there(program, how, code):
    run, weights = program
    parts = ["Dataset1", "Dataset2", "Dataset3"]
    assert run(*parts, STOP="Dataset2", HOW=how) == (code, ["Dataset1", "Dataset2"])
    assert not (weights / "Dataset2").exists() and (weights / "Dataset1" / COMPLETE).is_file()
    assert (weights / UNPACKING).exists() == (how == "killed")
    assert run(*parts) == (0, ["Dataset2", "Dataset3"])
    assert run(*parts) == (0, [])
    assert {path.name for path in weights.iterdir()} == {*parts, "__MACOSX", "lightning_models"}
    for part in parts:
        assert (weights / part / "fold_0/checkpoint_final.pth").read_text() == f"{part} fold_0/checkpoint_final.pth " * 100
        assert {path.name for path in (weights / part).iterdir()} == {"dataset.json", "fold_0", "plans.json", COMPLETE}


@pytest.mark.skipif(sys.platform == "win32", reason="The stand-ins are shell scripts")
def test_run_task_uses_it_for_the_program_beside_its_python(tmp_path):
    """A program that is only on the PATH belongs to another Python."""
    lines = (ROOT / "run_task.py").read_text(encoding="utf-8").split("_venv_totalsegmentator = ")[1].split("DEVICE = ")[0]
    code = ("import shutil, sys; from pathlib import Path; WINDOWS = False; APP_ROOT = Path('/app'); sys.executable = {!r}\n"
            "_venv_totalsegmentator = " + lines + "print(TOTAL_SEGMENTATOR)")
    for folder in ("beside", "elsewhere"): (tmp_path / folder).mkdir()
    for path in ("beside/TotalSegmentator", "elsewhere/TotalSegmentator"):
        (tmp_path / path).write_text("#!/bin/sh\n")
        (tmp_path / path).chmod(0o755)
    for folder, command in (("beside", [str(tmp_path / "beside/python"), "/app/run_totalsegmentator.py"]),
                            ("empty", [str(tmp_path / "elsewhere/TotalSegmentator")])):
        result = subprocess.run([sys.executable, "-c", code.format(str(tmp_path / folder / "python"))], capture_output=True,
                                text=True, env={**os.environ, "PATH": str(tmp_path / "elsewhere")})
        assert result.stdout.strip() == str(command), result.stderr
