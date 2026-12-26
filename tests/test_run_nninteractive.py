"""run_nninteractive.py returns the mask on the prompt, whichever axis order the model gets."""
import json
import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TORCH = """
import numpy as np
uint8 = np.uint8
device = str
class Tensor:
    def __init__(self, shape): self.array = np.zeros(shape, np.uint8)
    def numpy(self): return self.array
def zeros(shape, dtype): return Tensor(shape)
"""
SESSION = """
import json, os
class nnInteractiveInferenceSession:  # marks what the prompt names, where the prompt names it
    license = "test"
    def __init__(self, **options): pass
    def initialize_from_trained_model_folder(self, folder, use_fold): pass
    def set_image(self, image):
        self.image = image[0]
        open(os.environ["SEEN"], "w").write(json.dumps(self.image.shape))
    def set_target_buffer(self, target):
        assert target.array.shape == self.image.shape
        self.target = target.array
    def note(self, predict):
        with open(os.environ["PREDICTED"], "a") as log: log.write(f"{int(predict)}")
    def add_point_interaction(self, point, include_interaction, run_prediction):
        self.note(run_prediction)
        assert self.image[tuple(point)] == (1000 if include_interaction else 500)
        self.target[tuple(point)] = include_interaction
    def add_bbox_interaction(self, box, include_interaction, run_prediction):
        self.note(run_prediction)
        self.target[tuple(slice(*side) for side in box)] = 1
"""


# The prompt has a box, a positive and a negative point. v1.0 predicts after the last one, v2.0 after each.
@pytest.mark.parametrize("options, seen, predicted", [
    ([], [7, 5, 4], "001"), (["--slice-first", "--predict-each"], [4, 5, 7], "111")])
def test_mask_lies_on_the_prompt_in_both_axis_orders(tmp_path, options, seen, predicted):
    package = tmp_path / "site/nnInteractive/inference"
    package.mkdir(parents=True)
    (tmp_path / "site/torch.py").write_text(TORCH)
    (package / "inference_session.py").write_text(SESSION)
    image = np.ones((7, 5, 4), np.int16)  # column, row, slice
    image[6, 1, 3] = 1000
    image[2, 4, 0] = 500
    affine = np.array([[-0.5, 0, 0, 10], [0, -0.7, 0, 20], [0, 0, 3, -30], [0, 0, 0, 1.0]])
    nib.save(nib.Nifti1Image(image, affine), tmp_path / "input.nii.gz")
    (tmp_path / "prompt.json").write_text(json.dumps({
        "positive_points": [[6, 1, 3]], "negative_points": [[2, 4, 0]], "box": [[4, 3, 1], [1, 2, 1]]}))
    done = subprocess.run(
        [sys.executable, str(ROOT / "run_nninteractive.py"), "--input", str(tmp_path / "input.nii.gz"),
         "--output", str(tmp_path / "out.nii.gz"), "--prompt", str(tmp_path / "prompt.json"), "--model-dir", "unused",
         "--source", str(tmp_path / "site"), "--site-packages", str(tmp_path / "site"), *options],
        env=dict(os.environ, PYTHONPATH=str(tmp_path / "site"), SEEN=str(tmp_path / "seen.json"),
                 PREDICTED=str(tmp_path / "predicted")),
        capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    expected = np.zeros((7, 5, 4), np.uint8)
    expected[6, 1, 3] = 1
    expected[1:5, 2:4, 1] = 1
    mask = nib.load(tmp_path / "out.nii.gz")
    np.testing.assert_array_equal(np.asarray(mask.dataobj), expected)
    np.testing.assert_allclose(mask.affine, affine)
    assert json.loads((tmp_path / "seen.json").read_text()) == seen
    assert (tmp_path / "predicted").read_text() == predicted
