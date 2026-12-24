"""Voxel identity on synthetic acquired planes and through both CLIs."""
import json
from pathlib import Path
import subprocess
import sys

import nibabel as nib
import numpy as np
import pydicom
import pytest

from rtstruct_geometry import add_roi, dicom_grid
from target_engine.geometry import Grid
from target_engine.inputs import SuppliedContours
from test_target_contours import synthetic_rt
from test_target_engine import synthetic_spec, synthetic_step, synthetic_structure

ROOT = Path(__file__).resolve().parents[1]


def test_diamond_cli(synthetic_ct, tmp_path):
    shape, affine, _ = dicom_grid(synthetic_ct, None)
    mask = np.zeros(shape, np.uint8)
    x, y = np.indices(shape[:2])
    for k, edge, cx, cy, radius in [(2, 2, 5, 7, 1), (3, 1, 6, 8, 3)]:
        mask[edge:16-edge, edge:16-edge, k] = 1
        mask[edge+2:14-edge, edge+2:14-edge, k] = 0
        mask[:, :, k] |= (abs(x-cx) + abs(y-cy) == radius)
    assert mask.sum() == 84 + 108
    image = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(mask, affine), image)
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({"synthetic_seed": str(image)}))
    model = tmp_path / "model.dcm"
    subprocess.run([sys.executable, ROOT / "convert_masks_validate_rtstruct.py", "--dicom", synthetic_ct,
                    "--model-input", image, "--masks-json", mapping, "--output", model], check=True)
    spec = synthetic_spec(synthetic_structure("Copy", synthetic_step("copy", "union", "synthetic_seed")))
    spec["evidence_verification"] = "stale"
    source = tmp_path / "spec.json"
    source.write_text(json.dumps(spec))
    subprocess.run([sys.executable, ROOT / "build_targets.py", "--dicom", synthetic_ct,
                    "--spec", source, "--model-rtstruct", f"other={model}",
                    "--model-rtstruct", f"synthetic_task={model}", "--rtstruct", mapping,
                    "--output-dir", tmp_path], check=True)
    result = json.loads((tmp_path / "target_result.json").read_text())
    np.testing.assert_array_equal(nib.load(tmp_path / result["structures"][0]["mask"]).dataobj, mask)
    ds = pydicom.dcmread(tmp_path / "targets.rtstruct.dcm")
    assert ds.StructureSetROISequence[0].ROIDescription == "Unverified (stale)"


def pattern(rng, n, kind):
    x, y = np.indices((n, n))
    a, b = rng.integers(3, n-2, 2)
    r = rng.integers(2, n//2)
    if kind == 0:
        m = np.zeros((n, n), bool)
        for _ in range(5):
            i, j = sorted(rng.choice(n+1, 2, replace=False))
            k, l = sorted(rng.choice(n+1, 2, replace=False))
            m[i:j, k:l] = True
        return m
    if kind == 1:
        return abs(x-a) + abs(y-b) == r
    if kind == 2:
        m = np.ones((n, n), bool)
        m[2:-2, 2:-2] = False
        return m | (abs(x-2-r) + abs(y-b) == r)
    if kind == 3:
        d = np.minimum.reduce([x, y, n-x-1, n-y-1])
        return (d < r-1) | (d >= r)
    if kind == 4:
        return ((x+y) % 2 == 0) & (abs(x-a) < min(r, 6)) & (abs(y-b) < min(r, 6))
    return (x < a) | (y >= b)


@pytest.mark.parametrize("iop", [(1,0,0,0,1,0), (1,0,0,0,0,1), (0,1,0,0,0,1), (.8,0,.6,0,1,0)])
def test_random_roundtrip(synthetic_ct, tmp_path, iop):
    rng = np.random.default_rng(127)
    for n in range(8, 49):
        rt, grid, affine = synthetic_rt(synthetic_ct, iop, (1.5, .75))
        for ds in grid.slices:
            ds.Columns = ds.Rows = n
        grid = Grid(grid.slices)
        cases = {}
        for i in range(49):
            mask = np.zeros(grid.shape, bool)
            mask[:, :, i % 12] = pattern(rng, n, i % 6)
            name = f"shape{i}"
            assert add_roi(rt, mask, name, [10,20,30], simple_contours=True)
            cases[name] = mask
        path = tmp_path / "random.dcm"
        rt.save(str(path))
        reader = SuppliedContours(path, grid, affine)
        for name, mask in cases.items():
            np.testing.assert_array_equal(reader.load(name), mask, err_msg=f"{n} {name}")


def test_shortened_notices(synthetic_ct, tmp_path):
    from types import SimpleNamespace
    from build_targets import export

    shape, affine, _ = dicom_grid(synthetic_ct, None)
    mask = np.zeros(shape, bool)
    mask[4:8, 5:10, 3] = True
    annotations = dict(incomplete_targets=[f"Group_{i}" for i in range(120)],
                       manual_evidence=[{}], qualified_distances=[dict(qualifier="minimum")])
    record = dict(evidence_verification="absent", structures=[
        dict(name="Copy", dicom_type="CTV", annotations=annotations,
             truncated_inputs=[], outcome="constructed")])
    export(SimpleNamespace(output_dir=tmp_path, model_input=None, dicom=synthetic_ct),
           record, {"Copy":mask}, affine)
    roi = pydicom.dcmread(tmp_path/"targets.rtstruct.dcm").StructureSetROISequence[0]
    assert roi.ROIDescription == ("Partial: manual editing required; Incomplete target; "
                                  "Unverified (absent); minimum distance; manual evidence")


def test_strict_inside_and_retraced_line():
    from target_engine.contours import _contains, _unique, rasterize
    from test_target_contours import synthetic_box

    outer = np.array(synthetic_box(0, 10), float)
    line = np.array([[2., 3.], [3., 4.], [4., 3.], [3., 4.]])
    assert not _contains(outer, line[:2])
    assert _contains(outer, np.array(synthetic_box(1, 7), float))
    paths = [line, line[::-1], np.roll(line, 1, axis=0)]
    assert len(list(_unique(paths))) == 2
    plane = np.zeros((11, 11), bool)
    rasterize(plane, paths, False)
    np.testing.assert_array_equal(np.argwhere(plane), [[2, 3], [3, 4], [4, 3]])
