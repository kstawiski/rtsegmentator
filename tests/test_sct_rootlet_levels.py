"""SCT writes a nerve rootlet with the number of its spinal level (2 is C2, 9 is T1).

SCT 7.3 tutorial "Rootlets segmentation": "2: C2 rootlet, 3: C3 rootlet, etc."; the
dataset.json of model r20250318 names its outputs lvl1 to lvl9.
"""
import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LEVELS = {1: "C1", 2: "C2", 3: "C3", 4: "C4", 5: "C5", 6: "C6", 7: "C7", 8: "C8", 9: "T1"}


def test_each_rootlet_is_named_after_its_own_spinal_level(tmp_path):
    spec = json.loads((ROOT / "catalog/sct.json").read_text())["sct_rootlets"]
    volume = np.zeros((4, 4, 12), np.uint8)
    for level in LEVELS:
        volume[1:3, 1:3, level] = level
    nib.save(nib.Nifti1Image(volume, np.eye(4)), tmp_path / "prediction_rootlets.nii.gz")
    subprocess.run([sys.executable, str(ROOT / "combine_sct_outputs.py"),
                    "--glob", str(tmp_path / "prediction*.nii.gz"), "--output", str(tmp_path / "combined.nii.gz"),
                    "--labels", str(tmp_path / "labels.json"), "--output-names", json.dumps(spec["output_names"]),
                    "--multiclass-labels", json.dumps(spec["multiclass_labels"])], check=True)
    combined = np.asarray(nib.load(tmp_path / "combined.nii.gz").dataobj)
    names = {int(value): name for value, name in json.loads((tmp_path / "labels.json").read_text()).items()}
    assert {level: names[int(combined[1, 1, level])] for level in LEVELS} == {
        level: f"Rootlets_{name}" for level, name in LEVELS.items()}


def test_the_structure_list_shows_the_same_rootlet_levels():
    listed = json.loads((ROOT / "catalog/structures.json").read_text())["sct_rootlets"]["names"]
    assert listed == [f"Rootlets_{name}" for name in LEVELS.values()]
