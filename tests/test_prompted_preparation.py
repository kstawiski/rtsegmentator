"""What the prompted runners give the publishers' programs. Small stand-ins take the place of torch and of the models."""
import json
import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
AFFINE = np.array([[-0.8, 0, 0, 10], [0, -0.8, 0, 20], [0, 0, 3, -30], [0, 0, 0, 1.0]])  # column, row, slice
TORCH = """
import contextlib
import numpy as np
float32, int64, bfloat16 = np.float32, np.int64, None
class Tensor(np.ndarray):
    def to(self, *_): return self
    cuda = cpu = to
    def numpy(self): return np.asarray(self)
    def float(self): return self.astype(np.float32)
def tensor(values, dtype=None, device=None): return np.array(values, dtype).view(Tensor)
from_numpy = tensor
def autocast(*_, **__): return contextlib.nullcontext()
no_grad = inference_mode = contextlib.nullcontext
"""
# Fills the prompt on its own slice. The coordinates are those of the source image. ELSEWHERE adds a whole wrong slice.
VIDEO = """
import os
import numpy as np
import torch
class Predictor:
    def init_state(self, images, height, width):
        np.save(os.environ["SEEN"], images)
        self.masks = np.full((len(images), 1, 1, height, width), -1.0)
    val_init_state = init_state
    def add_new_points_or_box(self, inference_state, frame_idx, obj_id, points=None, labels=None, box=None):
        for x0, y0, x1, y1 in [box] if box is not None else np.concatenate([points, points], 1):
            self.masks[frame_idx, 0, 0, int(y0):int(y1) + 1, int(x0):int(x1) + 1] = 1
    add_new_points = add_new_points_or_box
    def add_new_bbox(self, inference_state, frame_idx, obj_id, bbox):
        self.add_new_points_or_box(inference_state, frame_idx, obj_id, box=bbox)
    def propagate_in_video(self, state, reverse=False):
        if os.environ.get("ELSEWHERE"): self.masks[0] = 1
        return [(i, [1], torch.tensor(m)) for i, m in enumerate(self.masks)]
    def reset_state(self, state): self.masks[:] = -1
def build_sam2_video_predictor(*_, **__): return Predictor()
build_sam2_video_predictor_npz = build_sam2_video_predictor
"""


def run(tmp_path, script, image, prompt, modules, *options):
    """Runs one runner with stand-in modules. Returns what the model saw and the mask."""
    for name, text in {"torch/__init__.py": TORCH, **modules}.items():
        path = tmp_path / "site" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    nib.save(nib.Nifti1Image(image, AFFINE), tmp_path / "input.nii.gz")
    (tmp_path / "prompt.json").write_text(json.dumps(prompt))
    done = subprocess.run(
        [sys.executable, str(ROOT / script), "--input", str(tmp_path / "input.nii.gz"),
         "--output", str(tmp_path / "out.nii.gz"), "--prompt", str(tmp_path / "prompt.json"), *options],
        env=dict(os.environ, PYTHONPATH=str(tmp_path / "site"), RTSEG_MODEL_ROOT=str(tmp_path), SEEN=str(tmp_path / "seen.npy")),
        capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    result = nib.load(tmp_path / "out.nii.gz")
    np.testing.assert_allclose(result.affine, AFFINE, atol=1e-5)
    return np.load(tmp_path / "seen.npy"), np.asarray(result.dataobj)


def medsam2(tmp_path, implementation, prompt):
    image = np.full((30, 20, 4), -1000, np.int16)
    image[5:25, 5:15] = 50
    image[10:12, 6:8] = 1000
    return run(tmp_path, "run_medsam2.py", image, prompt,
               {"sam2/build_sam.py": VIDEO, "sam2_train/build_sam.py": VIDEO}, "--source", str(tmp_path / "site"),
               "--checkpoint", "unused", "--site-packages", str(tmp_path / "site"), "--implementation", implementation)


def test_medical_sam2_gets_frames_from_0_to_255(tmp_path):
    """Its loader divides by 255 and normalizes. The runner must not do the same before it."""
    frames, _ = medsam2(tmp_path, "imprintlab", {"box": [[8, 3, 2], [14, 9, 2]]})
    assert frames.shape == (4, 3, 1024, 1024)
    assert (frames.min(), frames.max()) == (0, 255)
    assert frames[0, 0, 512, 800] == 127  # 50 HU in the window from -200 to 300 HU


def test_medsam2_gets_normalized_frames(tmp_path):
    frames, _ = medsam2(tmp_path, "wanglab", {"box": [[8, 3, 2], [14, 9, 2]]})
    np.testing.assert_allclose(frames[0, :, 0, 0], [-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225], atol=1e-5)
    np.testing.assert_allclose(frames[0, :, 256, 400], (127 / 255 - np.array([0.485, 0.456, 0.406])) / [0.229, 0.224, 0.225], atol=1e-5)


@pytest.mark.parametrize("implementation", ["wanglab", "imprintlab"])
@pytest.mark.parametrize("prompt", [{"box": [[8, 3, 2], [14, 9, 2]]}, {"positive_points": [[14, 9, 2]]}])
def test_medsam2_prompt_stays_in_place_when_the_image_is_not_512_wide(tmp_path, implementation, prompt):
    """Both programs scale the coordinates themselves."""
    _, mask = medsam2(tmp_path, implementation, prompt)
    expected = np.zeros((30, 20, 4), np.uint8)
    expected[8 if "box" in prompt else 14:15, 3 if "box" in prompt else 9:10, 2] = 1
    np.testing.assert_array_equal(mask, expected)


@pytest.mark.parametrize("implementation, voxels", [("imprintlab", {"box": 49, "point": 1}), ("wanglab", {"box": 600, "point": 600})])
@pytest.mark.parametrize("prompt", [{"box": [[8, 3, 2], [14, 9, 2]]}, {"positive_points": [[14, 9, 2]]}])
def test_medical_sam2_keeps_the_part_at_the_prompt(tmp_path, monkeypatch, implementation, voxels, prompt):
    """MedSAM2 keeps the largest part, as its publisher's program does."""
    monkeypatch.setenv("ELSEWHERE", "1")
    _, mask = medsam2(tmp_path, implementation, prompt)
    assert mask.sum() == voxels["box" if "box" in prompt else "point"]
    assert mask[14, 9, 2] == (implementation == "imprintlab")
