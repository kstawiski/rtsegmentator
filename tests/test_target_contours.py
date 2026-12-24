"""Synthetic supplied contours and independent voxel-centre expectations."""
from copy import deepcopy
import math

import nibabel as nib
import numpy as np
import pytest
from pydicom.uid import generate_uid

from rtstruct_geometry import add_roi, create_rtstruct, dicom_grid
from target_engine.geometry import Grid
from target_engine.inputs import SuppliedContours


def synthetic_rt(directory, iop=(1, 0, 0, 0, 1, 0), spacing=(1, 1)):
    shape, affine, slices = dicom_grid(directory, None)
    rt = create_rtstruct(directory, nib.Nifti1Image(np.zeros(shape, np.uint8), affine))
    col, row = np.array(iop).reshape(2, 3)
    for k, ds in enumerate(slices):
        ds.ImageOrientationPatient = list(iop)
        ds.ImagePositionPatient = ([12.3, -8.4, 3.1] + 2*k*np.cross(col, row)).tolist()
        ds.PixelSpacing = list(spacing)
    rt.series_data = slices
    return rt, Grid(slices), affine


def synthetic_box(a, b, c=None, d=None):
    c, d = (a, b) if c is None else (c, d)
    return [(a, c), (b, c), (b, d), (a, d)]


def synthetic_polygons(rt, grid, name, polygons, xor=False):
    seed = np.zeros(grid.shape, bool)
    seed[5, 5, 2] = True
    assert add_roi(rt, seed, name, [10, 20, 30])
    roi = rt.ds.ROIContourSequence[-1]
    template = roi.ContourSequence[0]
    roi.ContourSequence = []
    for index, poly in enumerate(polygons):
        contour = deepcopy(template)
        xy = np.asarray(poly)
        points = grid.origins[2] + xy @ np.stack([grid.columns[2], grid.rows[2]])
        contour.ContourData = points.ravel().tolist()
        contour.NumberOfContourPoints = len(poly)
        if xor and index == 0:
            contour.ContourGeometricType = "CLOSEDPLANAR_XOR"
        roi.ContourSequence.append(contour)
    return roi


def synthetic_location(poly, x, y):
    # Scalar winding number. An edge or endpoint overrides all interiors.
    winding = 0
    for (a, b), (c, d) in zip(poly, poly[1:] + poly[:1]):
        cross = (c-a)*(y-b) - (d-b)*(x-a)
        if (abs(cross) <= 1e-10 and min(a, c) <= x <= max(a, c)
                and min(b, d) <= y <= max(b, d)):
            return "edge"
        if b <= y < d and cross > 0:
            winding += 1
        if d <= y < b and cross < 0:
            winding -= 1
    return bool(winding)


@pytest.mark.parametrize("iop,spacing", [
    ((1, 0, 0, 0, 1, 0), (1, 1)), ((-1, 0, 0, 0, 1, 0), (1.5, .75)),
    ((-1, 0, 0, 0, -1, 0), (1.5, .75)), ((.8, .6, 0, -.6, .8, 0), (1.5, .75))])
def test_synthetic_polygon_centres(synthetic_ct, tmp_path, iop, spacing):
    rt, grid, affine = synthetic_rt(synthetic_ct, iop, spacing)
    box = synthetic_box
    overlapping = [box(4, 12), box(8, 16)]
    # Nested cases have alternating interiors. Cases labelled union have no containment.
    cases = {
        "half": [box(4.5, 10.5)], "shift": [box(5.5, 11.5)],
        "small": [box(4.4, 5.6)], "between": [box(4.1, 4.4)],
        "hole": [box(4.5, 14.5), box(7.5, 11.5)],
        "integer": [box(4, 14), box(8, 10)],
        "nested": [box(9.5, 11.5), box(3.5, 17.5), box(6.5, 14.5)],
        "union_overlap": overlapping, "xor": overlapping,
        "union_disjoint": [box(1, 4), box(8, 16)],
        "union_concave": [[(1, 1), (14, 1), (14, 14), (9, 14), (9, 4),
                            (5, 4), (5, 14), (1, 14)], box(2, 13, 6, 10)],
        "point": [[(10, 10)]], "line": [[(10, 10), (15, 10)]],
        "outside": [box(-5, 10)],
        "circle": [[(15+3.4*math.cos(t), 15+3.4*math.sin(t))
                    for t in np.linspace(0, 2*math.pi, 36, endpoint=False)]],
        "narrow": [box(4.5, 16.5), box(6.6, 8.4, 6.6, 14.4)],
        "one": [box(4.5, 16.5), box(7.5, 8.5, 7.5, 13.5)],
        "two": [box(4, 16), box(8, 9, 8, 12)],
        "island": [box(4.5, 16.5), box(7.5, 13.5), box(9.6, 11.4)],
    }
    for key, polygons in cases.items():
        synthetic_polygons(rt, grid, "synthetic_" + key, polygons, key == "xor")
    path = tmp_path / "synthetic_polygons.dcm"
    rt.save(str(path))
    supplied = SuppliedContours(path, grid, affine)
    for key, polygons in cases.items():
        expected = np.zeros(grid.shape, bool)
        for x, y in np.ndindex(grid.shape[:2]):
            hits = [synthetic_location(p, x, y) for p in polygons]
            expected[x, y, 2] = ("edge" in hits or
                                 (any(hits) if key.startswith("union") else sum(hits) % 2))
        np.testing.assert_array_equal(supplied.load("synthetic_" + key), expected, err_msg=key)


@pytest.mark.parametrize("iop", [(1, 0, 0, 0, 1, 0), (-1, 0, 0, 0, 1, 0),
                                  (-1, 0, 0, 0, -1, 0), (.8, .6, 0, -.6, .8, 0)])
def test_synthetic_writer_masks(synthetic_ct, tmp_path, iop):
    rt, grid, affine = synthetic_rt(synthetic_ct, iop, (1.5, .75))
    cases = {}
    for key, intervals in {
        "thick": [(6, 19), (10, 15)], "thin": [(6, 13), (7, 12)],
        "hole": [(6, 11), (8, 9)], "island": [(4, 21), (8, 17), (11, 14)],
        "dot": [(4, 15), (7, 12), (9, 10)],
        "levels": [(2, 25), (5, 22), (8, 19), (12, 15)],
        "centre": [(4, 17), (6, 15), (8, 13), (10, 11)],
        "diagonal": [(4, 16), (7, 10), (10, 13)],
    }.items():
        mask = cases[key] = np.zeros(grid.shape, bool)
        for a, b in intervals:
            mask[a:b, a:b, 2] ^= True
    mask = cases["pieces"] = np.zeros(grid.shape, bool)
    mask[10, 12, 0] = mask[10:16, 12, 1] = mask[10, 12:18, 2] = True
    mask[range(10, 15), range(10, 15), 3] = True
    mask[4:10, 4:10, 4] = mask[20, 20, 4] = True
    mask[4:28, 4:28, 5] = np.random.default_rng(7).random((24, 24)) > .45
    mask[6:12, 6:12, 6] = np.indices((6, 6)).sum(0) % 2 == 0
    mask[:8, 6:14, 7] = True
    mask[2:6, 8:12, 7] = False
    mask[5:12, 4:15, 8] = mask[18, 3, 9] = True
    mask[7:10, 7:11, 8] = False
    mask[[3, 7, 15, 22], [9, 19, 10, 11], 10] = True
    mask[[9, 10, 11, 10], [10, 9, 10, 11], 11] = True
    mask[[19, 20, 21, 20, 20], [20, 19, 20, 21, 22], 11] = True
    # Separate invalid self-touching outlines so all valid slices still round-trip.
    for k in (5, 6, 11):
        individual = cases[f"crossing_{k}"] = np.zeros_like(mask)
        individual[:, :, k] = mask[:, :, k]
        mask[:, :, k] = False
    for key, mask in cases.items():
        assert add_roi(rt, mask, "synthetic_" + key, [10, 20, 30])
    path = tmp_path / "synthetic_masks.dcm"
    rt.save(str(path))
    supplied = SuppliedContours(path, grid, affine)
    for key, mask in cases.items():
        if key.startswith("crossing_"):
            with pytest.raises(ValueError, match=key + ".*slice " + key.split("_")[1] + ".*self-intersecting"):
                supplied.load("synthetic_" + key)
            continue
        if key == "thin":
            # The two rings share edges. CLOSED_PLANAR means union here.
            mask = mask.copy()
            mask[7:12, 7:12, 2] = True
        np.testing.assert_array_equal(supplied.load("synthetic_" + key), mask, err_msg=key)


def test_synthetic_contour_validation(synthetic_ct, tmp_path):
    rt, grid, affine = synthetic_rt(synthetic_ct)
    for name in ("synthetic_first", "synthetic_second"):
        synthetic_polygons(rt, grid, name, [synthetic_box(5, 10)])
    path = tmp_path / "synthetic_validation.dcm"

    def read(ds):
        ds.save_as(path, enforce_file_format=True)
        return SuppliedContours(path, grid, affine)

    ds = deepcopy(rt.ds)
    frame = ds.ReferencedFrameOfReferenceSequence[0]
    frame.RTReferencedStudySequence[0].RTReferencedSeriesSequence[0].ContourImageSequence = []
    other = ds.ROIContourSequence[1]
    point = other.ContourSequence[0]
    del point.ContourImageSequence
    with pytest.raises(ValueError, match="ContourImageSequence"):
        read(ds).load("synthetic_second")
    for kind in ("POINT", "OPEN_PLANAR", "OPEN_NONPLANAR"):
        point.ContourGeometricType = kind
        if kind == "POINT":
            point.NumberOfContourPoints = 1
            point.ContourData = list(point.ContourData[:3])
        supplied = read(ds)
        assert supplied.load("synthetic_first").sum() == 36
        with pytest.raises(ValueError, match="synthetic_second.*" + kind):
            supplied.load("synthetic_second")
    other.ContourSequence = []
    with pytest.raises(ValueError, match="synthetic_second.*no contours"):
        read(ds).load("synthetic_second")

    for key, message in [
        ("Modality", "RT Structure"), ("FrameOfReferenceUID", "foreign"),
        ("second_frame", "foreign"), ("SeriesInstanceUID", "foreign"),
        ("SourceImageSequence", "foreign"), ("ReferencedImageSequence", "foreign"), ("foreign_sop", "foreign"),
        ("ReferencedFrameOfReferenceUID", "foreign"), ("ROIName", "ambiguous"),
        ("ROINumber", "ambiguous"), ("ReferencedROINumber", "duplicate"),
        ("two_images", "ContourImageSequence"), ("zero_images", "ContourImageSequence"),
        ("off_plane", "off referenced"), ("wrong_slice", "off referenced"),
        ("empty", "ContourData"), ("count", "NumberOfContourPoints"),
        ("zero_count", "NumberOfContourPoints"), ("empty_frames", "ReferencedFrameOfReferenceSequence"),
        *[(field, field) for field in (
            "ReferencedFrameOfReferenceSequence", "RTReferencedStudySequence",
            "RTReferencedSeriesSequence", "StructureSetROISequence", "ROIContourSequence",
            "ContourSequence", "ContourImageSequence", "ReferencedSOPInstanceUID",
            "ContourData", "ContourGeometricType", "NumberOfContourPoints")],
    ]:
        ds = deepcopy(rt.ds)
        frame = ds.ReferencedFrameOfReferenceSequence[0]
        study = frame.RTReferencedStudySequence[0]
        series = study.RTReferencedSeriesSequence[0]
        roi = ds.ROIContourSequence[0]
        contour = roi.ContourSequence[0]
        image = contour.ContourImageSequence[0]
        second = ds.StructureSetROISequence[1]
        other_image = ds.ROIContourSequence[1].ContourSequence[0].ContourImageSequence[0]
        if key == "second_frame":
            ds.ReferencedFrameOfReferenceSequence.append(deepcopy(frame))
            ds.ReferencedFrameOfReferenceSequence[-1].FrameOfReferenceUID = generate_uid()
        elif key in ("ReferencedImageSequence", "SourceImageSequence"):
            setattr(ds, key, [deepcopy(image)])
            getattr(ds, key)[0].ReferencedSOPInstanceUID = generate_uid()
        elif key in ("off_plane", "wrong_slice"):
            values = np.array(contour.ContourData, float)
            values[2::3] += .5 if key == "off_plane" else 4
            contour.ContourData = values.tolist()
        else:
            changes = {
                "Modality": (ds, "Modality", "CT"),
                "FrameOfReferenceUID": (ds, key, generate_uid()),
                "SeriesInstanceUID": (series, key, generate_uid()),
                "foreign_sop": (other_image, "ReferencedSOPInstanceUID", generate_uid()),
                "ReferencedFrameOfReferenceUID": (second, key, generate_uid()),
                "ROIName": (second, key, "synthetic_first"), "ROINumber": (second, key, 1),
                "ReferencedROINumber": (ds.ROIContourSequence[1], key, 1),
                "two_images": (contour, "ContourImageSequence", [image, image]),
                "zero_images": (contour, "ContourImageSequence", []),
                "empty": (contour, "ContourData", []),
                "count": (contour, "NumberOfContourPoints", 99),
                "zero_count": (contour, "NumberOfContourPoints", 0),
                "empty_frames": (ds, "ReferencedFrameOfReferenceSequence", []),
            }
            if key in changes:
                setattr(*changes[key])
            else:
                parent = next(obj for obj in (image, contour, roi, study, frame, ds) if key in obj)
                delattr(parent, key)
        with pytest.raises(ValueError, match=message):
            read(ds).load("synthetic_first")


def test_synthetic_supplied_patient_positions(synthetic_ct, tmp_path):
    from target_engine.engine import build
    from test_target_engine import (synthetic_input, synthetic_schema, synthetic_spec,
                                    synthetic_step, synthetic_structure)

    operations = [
        ("contract", dict(left_mm=1.5, right_mm=.75, anterior_mm=0, posterior_mm=1.5,
                          superior_mm=2, inferior_mm=0)),
        ("wall", dict(thickness_mm=1.5)),
        ("split_side", dict(side="left")), ("split_side", dict(side="right")),
        ("slicewise_hull", {}), ("fill_holes", dict(mode="slice")),
        ("fill_holes", dict(mode="3d")), ("keep_components_touching", {})]
    structures = []
    for index, (op, params) in enumerate(operations):
        inputs = ["synthetic_seed"]
        if op in ("split_side", "slicewise_hull", "keep_components_touching"):
            inputs.append("synthetic_ref")
        structures.append(synthetic_structure(f"synthetic_target_{index}",
            synthetic_step("synthetic_apply", op, *inputs, **params)))
    spec = synthetic_spec(*structures)
    spec["inputs"]["synthetic_ref"] = synthetic_input("synthetic_ref")
    for name, entry in spec["inputs"].items():
        entry["source"] = dict(kind="supplied_rtstruct", roi=name)
    synthetic_schema("spec", spec)

    baseline = {}
    for x, y, z in ((1, 1, 1), (-1, 1, -1), (-1, -1, 1), (1, 1, -1)):
        rt, grid, affine = synthetic_rt(synthetic_ct, (x, 0, 0, 0, y, 0), (1.5, .75))
        for k, ds in enumerate(grid.slices):
            ds.ImagePositionPatient = [0 if x == 1 else 31*.75, 0 if y == 1 else 31*1.5,
                                       2*(k if z == 1 else 11-k)]
        grid = Grid(grid.slices)
        seed = np.zeros(grid.shape, bool)
        seed[5:17, 6:15, 2:9] = True
        seed[8:11, 9:12, 5] = False
        seed[22, 20, 4] = True
        ref = np.zeros_like(seed)
        ref[9, 8, 4] = True
        path = tmp_path / "synthetic_position.dcm"
        for name, mask in (("synthetic_seed", seed), ("synthetic_ref", ref)):
            assert add_roi(rt, mask[::x, ::y, ::z], name, [10, 20, 30])
        rt.save(str(path))
        supplied = SuppliedContours(path, grid, affine)
        np.testing.assert_array_equal(supplied.load("synthetic_seed")[::x, ::y, ::z], seed)
        _, masks = build(spec, grid, lambda source: supplied.load(source["roi"]))
        assert len(masks) == len(operations)
        for name, mask in masks.items():
            physical = mask[::x, ::y, ::z]
            np.testing.assert_array_equal(physical, baseline.setdefault(name, physical), err_msg=name)


def test_duplicate_and_crossing_polygons(synthetic_ct, tmp_path):  # M-08
    rt, grid, affine = synthetic_rt(synthetic_ct)
    for shift in (0, .5):
        ring = synthetic_box(4+shift, 14+shift)
        synthetic_polygons(rt, grid, f"dup{shift}", [ring, ring, ring[1:] + ring[:1], ring[::-1]])
    synthetic_polygons(rt, grid, "touch", [synthetic_box(4, 14), synthetic_box(4, 10)])
    synthetic_polygons(rt, grid, "cross", [[(2, 2), (8, 8), (8, 2), (2, 8)]])
    path = tmp_path / "rings.dcm"
    rt.save(str(path))
    supplied = SuppliedContours(path, grid, affine)
    for name, start in (("dup0", 4), ("dup0.5", 5), ("touch", 4)):
        expected = np.zeros(grid.shape, bool)
        expected[start:15, start:15, 2] = True
        np.testing.assert_array_equal(supplied.load(name), expected)
    with pytest.raises(ValueError, match="cross.*slice 2.*self-intersecting"):
        supplied.load("cross")
