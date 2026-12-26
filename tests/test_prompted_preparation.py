"""What the prompted runners give the publishers' programs. Small stand-ins take the place of torch and of the models."""
import json
import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from PIL import Image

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
# Fills the prompt on its own slice, and a mask also on the next slice in the direction of the pass. The coordinates are
# those of the source image. ELSEWHERE (slice, first column) adds a large second part.
VIDEO = """
import os
import numpy as np
import torch
class Predictor:
    def init_state(self, images, height, width):
        np.save(os.environ["SEEN"], images)
        self.masks = np.full((len(images), 1, 1, height, width), -1.0)
        self.given = None
    val_init_state = init_state
    def add_new_points_or_box(self, inference_state, frame_idx, obj_id, points=None, labels=None, box=None):
        for x0, y0, x1, y1 in [box] if box is not None else np.concatenate([points, points], 1):
            self.masks[frame_idx, 0, 0, int(y0):int(y1) + 1, int(x0):int(x1) + 1] = 1
        return frame_idx, [1], torch.tensor(self.masks[frame_idx])
    add_new_points = add_new_points_or_box
    def add_new_mask(self, inference_state, frame_idx, obj_id, mask): self.given = frame_idx, np.where(mask, 1, -1)
    def add_new_bbox(self, inference_state, frame_idx, obj_id, bbox):
        self.add_new_points_or_box(inference_state, frame_idx, obj_id, box=bbox)
    def propagate_in_video(self, state, reverse=False):
        if self.given: self.masks[self.given[0] + (-1 if reverse else 1)] = self.given[1]
        if os.environ.get("ELSEWHERE"):
            frame, column = map(int, os.environ["ELSEWHERE"].split())
            self.masks[frame, ..., column:] = 1
        return [(i, [1], torch.tensor(m)) for i, m in enumerate(self.masks)]
    def reset_state(self, state): self.masks[:] = -1; self.given = None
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
         "--output", str(tmp_path / "out.nii.gz"),
         *(["--prompt", str(tmp_path / "prompt.json")] if prompt else []), *options],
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
def test_medsam2_frames_are_resized_with_the_publishers_filter(tmp_path, implementation):
    """Both programs resize an RGB frame without naming a filter."""
    frames, _ = medsam2(tmp_path, implementation, {"box": [[8, 3, 2], [14, 9, 2]]})
    frame = np.zeros((20, 30), np.uint8)
    frame[5:15, 5:25] = 127
    frame[6:8, 10:12] = 255
    expected = np.asarray(Image.fromarray(frame).convert("RGB").resize(frames.shape[2:]), np.float32).transpose(2, 0, 1)
    if implementation == "wanglab":
        expected = (expected / 255 - np.array([0.485, 0.456, 0.406])[:, None, None]) / np.array([0.229, 0.224, 0.225])[:, None, None]
    np.testing.assert_allclose(frames[0], expected, atol=1e-5)


@pytest.mark.parametrize("implementation", ["wanglab", "imprintlab"])
@pytest.mark.parametrize("prompt", [{"box": [[8, 3, 2], [14, 9, 2]]}, {"positive_points": [[14, 9, 2]]}])
def test_medsam2_prompt_stays_in_place_when_the_image_is_not_512_wide(tmp_path, implementation, prompt):
    """Both programs scale the coordinates themselves. MedSAM2 propagates the mask of the prompted slice both ways, not the prompt."""
    _, mask = medsam2(tmp_path, implementation, prompt)
    expected = np.zeros((30, 20, 4), np.uint8)
    expected[8 if "box" in prompt else 14:15, 3 if "box" in prompt else 9:10, 1 if implementation == "wanglab" else 2:4 if implementation == "wanglab" else 3] = 1
    np.testing.assert_array_equal(mask, expected)


@pytest.mark.parametrize("prompt", [{"box": [[29.9, 10, 2], [27, 15, 2]]}, {"positive_points": [[29.9, 10, 2]]}])
def test_medsam2_prompt_at_the_edge_stays_in_the_image(tmp_path, prompt):
    _, mask = medsam2(tmp_path, "imprintlab", prompt)
    assert mask[29, 10, 2] == 1


@pytest.mark.parametrize("elsewhere, implementation, voxels", [
    ("0 20", "imprintlab", {"box": 49, "point": 1}),             # away from the prompt
    ("3 15", "imprintlab", {"box": 49 + 300, "point": 1 + 300}),  # touches the part at the prompt with its edges
    ("0 20", "wanglab", {"box": 147 + 200, "point": 3 + 200})])
@pytest.mark.parametrize("prompt", [{"box": [[8, 3, 2], [14, 9, 2]]}, {"positive_points": [[14, 9, 2]]}])
def test_medical_sam2_keeps_the_part_at_the_prompt(tmp_path, monkeypatch, elsewhere, implementation, voxels, prompt):
    """MedSAM2 keeps all parts, as the program of its checkpoint does."""
    monkeypatch.setenv("ELSEWHERE", elsewhere)
    _, mask = medsam2(tmp_path, implementation, prompt)
    assert mask.sum() == voxels["box" if "box" in prompt else "point"]
    assert mask[14, 9, 2] == 1


def test_medical_sam2_stops_when_it_draws_only_elsewhere(tmp_path, monkeypatch):
    """The contour would lie in another structure."""
    monkeypatch.setenv("ELSEWHERE", "0 20")
    monkeypatch.setitem(globals(), "VIDEO", VIDEO.replace("+ 1] = 1\n        return frame_idx", "+ 1] = -1\n        return frame_idx"))
    with pytest.raises(AssertionError, match="drew nothing at the prompt"):
        medsam2(tmp_path, "imprintlab", {"box": [[8, 3, 2], [14, 9, 2]]})


SAT3D = """
import os
import numpy as np
import torch
class Model:
    def __init__(self, checkpoint=None): self.prompt_encoder = Points()
    def to(self, *_): return self
    def eval(self): return self
    def load_state_dict(self, *_, **__): pass
    def __call__(self, values): return values
    def image_encoder(self, image): self.image = image; return image
    def mask_decoder(self, **_):
        np.save(os.environ["SEEN"], self.image[0, 0])
        [[point]], [[label]] = self.prompt_encoder.given
        assert label == 1 and self.image[0, 0][tuple(point.astype(int))] == self.image.max()  # the point is on the brightest voxel
        return np.where(self.image == self.image.max(), 9.0, -9.0).view(torch.Tensor), None
class Points:
    def __call__(self, points, boxes, masks, conf): self.given = points; return None, None
    def get_dense_pe(self): return None
Discriminator = Model
"""
# The publisher's file before and after 2026-09-14, when the constructor got the name that the file uses.
SAT3D_BUILDER = """
from networks import Model
def {}(checkpoint=None): return Model(checkpoint)
sam_model_registry3D = {{"swin_c": build_sam3D_swin}}
"""
SAT3D_TORCH = TORCH + """
class cuda: is_available = staticmethod(lambda: False)
def device(name): return name
def load(*_, **__): return {"model_state_dict": {}}
def zeros(shape, device=None): return tensor(np.zeros(shape, np.float32))
def sigmoid(values): return 1 / (1 + np.exp(-values))
"""


def sat3d(tmp_path, image, prompt, modality="CT", constructor="build_sam3D_swin"):
    return run(tmp_path, "run_sat3d.py", image, prompt, {
        "torch/__init__.py": SAT3D_TORCH, "torch/nn/__init__.py": "class Module: pass\nclass init: trunc_normal_ = None\n",
        "torch/nn/functional.py": "def interpolate(values, size, **_): return values\n",
        "../sources/SAT3D/networks.py": SAT3D,
        "../sources/SAT3D/segment_anything_with_swin_conf/build_samswin3D.py": SAT3D_BUILDER.format(constructor)}, "--modality", modality)


def test_sat3d_stops_when_a_positive_point_is_outside_its_cube(tmp_path):
    with pytest.raises(AssertionError, match="Place the positive points closer together or run one job for each structure"):
        sat3d(tmp_path, np.zeros((140, 8, 8), np.int16), {"positive_points": [[4, 4, 4], [136, 4, 4]], "negative_points": [[70, 4, 4]]})


def test_sat3d_measures_its_cube_in_whole_voxels(tmp_path, monkeypatch):
    """The inverse of this affine puts the second point at 190.99999999999997, just inside a cube that ends at 191."""
    monkeypatch.setitem(globals(), "AFFINE", np.array([[-0.9, 0, 0, 115.2], [0, -0.9, 0, 115], [0, 0, 2.5, 0], [0, 0, 0, 1]]))
    with pytest.raises(AssertionError, match="Place the positive points closer together"):
        sat3d(tmp_path, np.zeros((256, 256, 128), np.int16), {"positive_points": [[192, 128, 64], [64, 128, 64]]})


@pytest.mark.parametrize("modality, lowest, constructor", [("CT", -1000, "build_sam3D_swin"), ("MR", -3000, "build_sam3D_swin2")])
def test_sat3d_gets_the_whole_crop_normalized_in_ras(tmp_path, modality, lowest, constructor):
    """The publisher clips CT to -1000..1000 HU and applies mean and deviation of the voxels above zero to every voxel."""
    image = np.full((30, 20, 8), -3000, np.int16)  # left, posterior, head
    image[4:20, 5:18] = -100
    image[6:10, 5:18] = 60
    image[7, 6, 5] = 900
    crop, mask = sat3d(tmp_path, image, {"positive_points": [[7, 6, 5]]}, modality, constructor)
    expected = np.zeros_like(mask)
    expected[7, 6, 5] = 1
    np.testing.assert_array_equal(mask, expected)
    above = image[image > 0]
    # Seen from the right, column 9 comes before the point in column 7, column 5 and the air in column 3 after it.
    seen = [crop[x, 64, 64] for x in (62, 64, 66, 68)] + [crop[0, 0, 0]]
    np.testing.assert_allclose(seen, (np.array([60, 900, -100, lowest, 0]) - above.mean()) / above.std(), rtol=1e-4)


MEDSAM = """
import os
import numpy as np
import torch
class Model:
    def __init__(self, checkpoint): self.prompt_encoder = Boxes()
    def cuda(self): return self
    def eval(self): return self
    def state_dict(self): return {}
    def image_encoder(self, image): np.save(os.environ["SEEN"], image); return image
    def mask_decoder(self, **_): return torch.tensor(np.full((1, 1, 256, 256), 5.0)), None
class Boxes:
    def __call__(self, points, boxes, masks): return None, None
    def get_dense_pe(self): return None
sam_model_registry = {"vit_b": Model}
"""
# The publisher enlarges the probabilities, not the logits.
PROBABILITIES = """
import numpy as np
def interpolate(values, size, **_):
    assert 0 <= values.min() and values.max() <= 1
    return np.full((1, 1, *size), values.mean()).view(type(values))
"""
# Overshoots at edges, as the cubic interpolation does.
SKIMAGE = """
import numpy as np
def resize(image, size, **_):
    rows, columns = (np.arange(new) * old // new for new, old in zip(size, image.shape))
    return image[rows][:, columns] * 1.1 - 10.0
"""


@pytest.mark.parametrize("modality, values, expected", [
    ("CT", [-1000, -160, 40, 240, 1000], [0, 0, 0.5, 1, 1]),   # level 40, width 400
    ("MR", [0, 1000, 1500, 2000, 9000], [0, 0, 0.5, 1, 1])])  # percentiles of the voxels above zero
def test_medsam_gets_the_publishers_range(tmp_path, modality, values, expected):
    image = np.zeros((40, 40, 3), np.int16) + values[0]
    image[4:36, 4:36] = np.repeat(np.linspace(values[1], values[3], 32).astype(np.int16), 32).reshape(32, 32)[..., None]
    image[4, 4, 0] = values[4]
    image[20, 30] = values[2]
    image[30, 30, 1] = values[4]
    seen, mask = run(tmp_path, "run_medsam.py", image, {"box": [[2, 3, 1], [30, 30, 1]]}, {
        "torch/__init__.py": TORCH + "def sigmoid(values): return 1 / (1 + np.exp(-values))\n", "torch/nn/__init__.py": "",
        "torch/nn/functional.py": PROBABILITIES,
        "skimage/__init__.py": "", "skimage/transform.py": SKIMAGE, "segment_anything/build_sam.py": MEDSAM},
        "--modality", modality, "--source", str(tmp_path / "site"), "--checkpoint", "unused")
    assert mask[:, :, 1].all() and not mask[:, :, [0, 2]].any()
    assert (seen.min(), seen.max()) == (0, 1)
    at = lambda column, row: seen[0, 0, int((row + 0.5) * 25.6), int((column + 0.5) * 25.6)]
    np.testing.assert_allclose([at(0, 0), at(4, 10), at(20, 30), at(35, 10), at(30, 30)], expected, atol=0.02)


# Finds every organ in the whole middle slice.
LOCATOR = """
class AnatomyDetection:
    def __init__(self, config): pass
    def get_extreme_corner(self, path): return None, {c: [[[1, 0, 0], [1, 40, 40]]] for c in range(1, 23)}, (40, 40, 3)
"""
MEDLSAM_SAM = MEDSAM + """
Model.preprocess = lambda self, image: (image - 120) / 57.0  # SAM's own normalization, wrong for this checkpoint
"""


def test_medlsam_gives_its_checkpoint_slices_from_0_to_1(tmp_path):
    image = np.linspace(-1000, 1500, 40 * 40 * 3).astype(np.int16).reshape(40, 40, 3)
    support = tmp_path / "HaN_OAR"
    for case in "123":
        (support / case).mkdir(parents=True)
        for name in ("data.nii.gz", "label.nii.gz"):
            (support / case / name).touch()
    (tmp_path / "weights.pth").touch()
    seen, mask = run(tmp_path, "run_medlsam.py", image, None, {
        "torch/__init__.py": TORCH + """
as_tensor = tensor
Tensor.clamp = lambda self, min: np.maximum(self, min)
def sigmoid(values): return 1 / (1 + np.exp(-values))
from . import nn
""", "torch/nn/__init__.py": "from . import functional\n",
        "torch/nn/functional.py": PROBABILITIES,
        "skimage/__init__.py": "", "skimage/transform.py": SKIMAGE,
        "MedLAM/__init__.py": "", "MedLAM/detection_functions.py": "", "MedLAM/Anatomy_detection.py": LOCATOR,
        "MedSAM/segment_anything/build_sam.py": MEDLSAM_SAM},
        "--source", str(tmp_path / "site"), "--medlam", str(tmp_path / "weights.pth"), "--medsam", str(tmp_path / "weights.pth"),
        "--support-root", str(support), "--work", str(tmp_path / "work"))
    assert (seen.min(), seen.max()) == (0, 1)
    assert mask[:, :, 1].all() and not mask[:, :, [0, 2]].any()
