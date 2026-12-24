"""Exercise the model namespace with the existing converter's synthetic cases."""
import hashlib
import json

import nibabel as nib
import numpy as np
import pytest

from target_engine.inputs import MaskLoader, SuppliedContours
from test_target_export import synthetic_run, synthetic_targets
import test_target_contours as contours


def model_reader(path, grid, affine):
    rt = SuppliedContours(path, grid, affine)
    assert rt.load("absent") is None
    loader = MaskLoader({}, path.parent, None, grid, affine, models={"test": rt})

    class Reader:
        def load(self, name):
            return loader(dict(kind="model", task="test", roi=name))
    return Reader()


@pytest.mark.parametrize("iop", [(1, 0, 0, 0, 1, 0), (-1, 0, 0, 0, 1, 0),
                                  (-1, 0, 0, 0, -1, 0), (.8, .6, 0, -.6, .8, 0)])
def test_model_roundtrip(monkeypatch, synthetic_ct, tmp_path, iop):
    monkeypatch.setattr(contours, "SuppliedContours", model_reader)
    contours.test_synthetic_writer_masks(synthetic_ct, tmp_path, iop)


def test_model_rejections(monkeypatch, synthetic_ct, tmp_path):
    monkeypatch.setattr(contours, "SuppliedContours", model_reader)
    contours.test_synthetic_contour_validation(synthetic_ct, tmp_path)


def test_mixed_sources(synthetic_ct, tmp_path):
    spec = synthetic_targets()
    out, _, _ = synthetic_run(synthetic_ct, tmp_path, spec)
    path = tmp_path / "model.dcm"
    (out / "targets.rtstruct.dcm").rename(path)
    spec["inputs"]["synthetic_missing"]["source"] = dict(kind="model", task="other", roi="synthetic_second")
    spec["inputs"]["supplied"] = dict(required=True, source=dict(kind="supplied_rtstruct", roi="synthetic_first"))
    out, raw, _ = synthetic_run(synthetic_ct, tmp_path, spec, "--model-rtstruct", f"other={path}",
                                 "--model-rtstruct", f"synthetic_task={path}", "--rtstruct", path)
    inputs = json.loads(raw)["inputs"]
    for key, kind, source in (("synthetic_seed", "nifti_mask", tmp_path / "synthetic_flipped.nii.gz"),
                              ("synthetic_missing", "model_rtstruct", path),
                              ("supplied", "supplied_rtstruct", path)):
        assert inputs[key]["source_kind"] == kind
        assert inputs[key]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    masks = [np.asarray(nib.load(out / s["mask"]).dataobj) for s in json.loads(raw)["structures"]]
    np.testing.assert_array_equal(masks[1], masks[2])
