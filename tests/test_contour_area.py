"""The area that written contours enclose, as a treatment planning system measures it."""
import cv2
import numpy as np
import pydicom
import pytest

from nv_reason_ct_report import rtstruct_summary
from rtstruct_geometry import _simple_pieces
from test_rtstruct_geometry import convert, inputs
from test_viewer import make_series


def shoelace(xy):
    x, y = np.asarray(xy, dtype=float).T
    return abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def outlined(plane):
    """Area inside lines through the outer pixel centres: whole squares and corner triangles."""
    filled = sum(plane[i:i + plane.shape[0] - 1 or None, j:j + plane.shape[1] - 1 or None].astype(int)
                 for i in (0, 1) for j in (0, 1))
    return np.count_nonzero(filled == 4) + np.count_nonzero(filled == 3) / 2


def ellipse_with_spur():
    x, y = np.mgrid[:48, :32]
    plane = ((x - 22) / 17)**2 + ((y - 17) / 11)**2 <= 1
    plane[22, 3:7] = True  # A spur of single pixels, as small vessels leave on an organ.
    return plane


@pytest.mark.parametrize("independent", [False, True])
def test_spur_of_single_pixels_keeps_the_organ_area(synthetic_ct, tmp_path, independent):
    source = tmp_path / "source"
    make_series(synthetic_ct, source, spacing=(2, .5))
    mask = np.zeros((48, 32, 6), dtype=bool)
    mask[:, :, 2] = ellipse_with_spur()
    image_path, prediction, _ = inputs(source, tmp_path, mask)
    result, output = convert(source, tmp_path, image_path, prediction, independent)
    assert result.returncode == 0, result.stdout + result.stderr
    contours = pydicom.dcmread(output).ROIContourSequence[0].ContourSequence
    area = sum(shoelace(np.reshape(c.ContourData, (-1, 3))[:, :2]) for c in contours)
    assert area == pytest.approx(outlined(mask[:, :, 2]) * 2 * .5, rel=1e-6)


def test_reported_volume_leaves_out_a_hole(synthetic_ct, tmp_path):
    source = tmp_path / "source"
    make_series(synthetic_ct, source, iop=(.8, .6, 0, 0, 0, -1), spacing=(2, .5))
    mask = np.zeros((48, 32, 6), dtype=bool)
    mask[4:40, 4:28, 1:5] = True
    mask[10:34, 8:24, 1:5] = False
    mask[18:26, 12:20, 1:3] = True  # an island in the hole
    image_path, prediction, _ = inputs(source, tmp_path, mask)
    result, output = convert(source, tmp_path, image_path, prediction)
    assert result.returncode == 0, result.stdout + result.stderr
    roi, = rtstruct_summary(output, slice_positions=[0, 2, 4, 6, 8, 10], normal=np.cross((.8, .6, 0), (0, 0, -1)))["rois"]
    expected = sum(outlined(mask[:, :, k]) for k in range(6)) * 2 * .5 * 2 / 1000
    assert roi["approx_volume_ml"] == pytest.approx(expected, abs=1e-3)


def test_pieces_enclose_the_outlined_area():
    # Random masks contain holes with thin walls, islands, single pixels, lines and pinches.
    rng = np.random.default_rng(5)
    split = 0
    for density in (.2, .5, .8, .97):
        for _ in range(60):
            mask = (rng.random((17, 23)) < density).astype(np.uint8)
            whole = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[0]
            pieces = _simple_pieces(mask, whole)
            if pieces is whole:  # Unchanged outlines may hold holes, so their areas do not add up.
                continue
            split += 1
            assert sum(shoelace(p[:, 0]) for p in pieces) == outlined(mask)
            plane = np.zeros_like(mask)
            cv2.fillPoly(plane, pieces, 1)
            np.testing.assert_array_equal(plane, mask)
    assert split > 100
