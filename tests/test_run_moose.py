"""run_moose.py uses the verified model folder as it is and refuses the version with exchanged lung sides."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODELS = """
class Model:
    dataset = {"labels": {"background": 0, "lung_upper_lobe_left": 1}}
    def __download(self, output_manager):
        raise SystemExit("downloaded the model again")
    def load(self):
        self.__download(None)
"""
INIT = """
import os
from pathlib import Path
from . import models

def moose(image, name, output_dir, accelerator):
    model = models.Model()
    model.load()
    assert "PYTORCH_CUDA_ALLOC_CONF" in os.environ, "nnU-Net would turn expandable segments on"
    result = Path(output_dir) / "moose.nii.gz"
    result.write_text(os.environ["MOOSE_MODELS_DIR"])
    return [str(result)], [model]
"""


@pytest.mark.parametrize("version, works", [("3.2.2", False), ("4.0.0", False), ("4.0.1", True), ("4.1", True)])
def test_moose_version_and_model_folder(tmp_path, version, works):
    site = tmp_path / "site"
    (site / "moosez").mkdir(parents=True)
    (site / "moosez/__init__.py").write_text(INIT)
    (site / "moosez/models.py").write_text(MODELS)
    (site / f"moosez-{version}.dist-info").mkdir()
    (site / f"moosez-{version}.dist-info/METADATA").write_text(f"Metadata-Version: 2.1\nName: moosez\nVersion: {version}\n")
    output, labels = tmp_path / "out/result.nii.gz", tmp_path / "labels.json"
    output.parent.mkdir()
    result = subprocess.run(
        [sys.executable, str(ROOT / "run_moose.py"), "--input", "ct.nii.gz", "--output", str(output),
         "--labels", str(labels), "--model", "clin_ct_lungs", "--model-root", str(tmp_path / "bundle")],
        env={**os.environ, "PYTHONPATH": str(site)}, capture_output=True, text=True)
    assert (result.returncode == 0) is works, result.stderr
    if works:
        assert output.read_text() == str(tmp_path / "bundle")
        assert "lung_upper_lobe_left" in json.dumps(json.loads(labels.read_text()))
    else:
        assert "exchanges the left and right lung lobes" in result.stderr
