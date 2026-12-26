"""Headers with missing, empty or unreadable attributes, on synthetic images.

What an RTSTRUCT may leave empty must not stop the export. What it needs must be asked for before a model runs.
"""
import subprocess
import sys

import nibabel as nib
import numpy as np
import pydicom
from pydicom.datadict import dictionary_VR, tag_for_keyword
from pydicom.dataelem import RawDataElement
from pydicom.tag import Tag
from pydicom.uid import generate_uid
import pytest

from rtstruct_geometry import create_rtstruct
from test_rtstruct_geometry import ROOT, convert, inputs
from test_target_export import synthetic_run, synthetic_targets
from test_viewer import make_series

OPTIONAL = ("StudyDate", "StudyTime", "StudyID", "AccessionNumber", "ReferringPhysicianName", "PatientName", "PatientID",
            "PatientBirthDate", "PatientSex", "PatientWeight", "SpecificCharacterSet", "SeriesNumber", "InstanceNumber")
NEEDED = {"ImagePositionPatient": "Image Position (Patient)", "ImageOrientationPatient": "Image Orientation (Patient)",
          "PixelSpacing": "Pixel Spacing", "FrameOfReferenceUID": "Frame of Reference UID",
          "StudyInstanceUID": "Study Instance UID", "SOPClassUID": "SOP Class UID", "SOPInstanceUID": "SOP Instance UID"}


def without(paths, names, how):
    """Remove attributes from the images, or keep them without a value."""
    for path in paths:
        ds = pydicom.dcmread(path)
        for name in names:
            if how == "empty":
                setattr(ds, name, None)
            elif name in ds:
                delattr(ds, name)
        ds.save_as(path)


def raw(path, name, value):
    """Write a value that pydicom itself would refuse."""
    ds = pydicom.dcmread(path)
    tag = Tag(tag_for_keyword(name))
    ds[tag] = RawDataElement(tag, dictionary_VR(name), len(value), value, 0, False, True)
    ds.save_as(path)


@pytest.mark.parametrize("how", ["removed", "empty"])
def test_both_writers_export_without_the_optional_attributes(synthetic_ct, tmp_path, how):
    source = tmp_path / "source"
    without(make_series(synthetic_ct, source), OPTIONAL, how)
    image_path, prediction, _ = inputs(source, tmp_path)
    for independent in (False, True):
        result, output = convert(source, tmp_path, image_path, prediction, independent)
        assert result.returncode == 0, result.stderr
        structures = pydicom.dcmread(output)
        assert structures.StudyDate == structures.StudyID == structures.PatientID == ""
        assert structures.StudyInstanceUID == pydicom.dcmread(next(source.iterdir())).StudyInstanceUID


def test_targets_are_exported_without_the_optional_attributes(synthetic_ct, tmp_path):
    without(sorted(synthetic_ct.iterdir()), OPTIONAL, "removed")
    output, _, _ = synthetic_run(synthetic_ct, tmp_path, synthetic_targets())
    assert (output / "targets.rtstruct.dcm").exists()


@pytest.mark.parametrize("name,value", [("PatientWeight", b"80,5"), ("PatientSize", b"1,75"), ("NumberOfFrames", b"")])
def test_an_unreadable_optional_value_does_not_stop_the_export(synthetic_ct, name, value):
    for path in synthetic_ct.iterdir():
        raw(path, name, value)
    structures = create_rtstruct(synthetic_ct, nib.Nifti1Image(np.zeros((32, 32, 12)), np.diag([-1., -1., 2., 1.])))
    assert not structures.ds.get(name)


def test_the_export_does_not_need_to_decode_the_pixels(synthetic_ct, monkeypatch):
    # The model has read the pixels already. rt-utils dropped the images that pydicom could not decode.
    def undecodable(ds):
        raise RuntimeError("no decoder for this transfer syntax")
    monkeypatch.setattr(pydicom.Dataset, "pixel_array", property(undecodable))
    structures = create_rtstruct(synthetic_ct, nib.Nifti1Image(np.zeros((32, 32, 12)), np.diag([-1., -1., 2., 1.])))
    assert len(structures.series_data) == 12


@pytest.mark.parametrize("how", ["removed", "empty"])
@pytest.mark.parametrize("name", NEEDED)
def test_a_needed_attribute_is_asked_for_before_a_model_runs(portal, synthetic_ct, name, how):
    without(sorted(synthetic_ct.iterdir())[3:4], [name], how)
    problems = []
    for series in portal.inspect_upload(synthetic_ct)["series"]:
        problems.append(series.get("unavailable_reason") or "")
        with pytest.raises(ValueError):
            portal.validate_job_series(["total"], series)
    if name != "SOPInstanceUID":  # An image without it is already set aside when the upload is read.
        assert any(f"has no {NEEDED[name]}, so contours cannot be saved" in text for text in problems), problems


@pytest.mark.parametrize("name", NEEDED)
def test_the_first_step_of_a_run_refuses_a_series_that_cannot_be_exported(synthetic_ct, tmp_path, name):
    without(sorted(synthetic_ct.iterdir()), [name], "removed")
    result = subprocess.run([sys.executable, str(ROOT / "dicom_series_to_nifti.py"), str(synthetic_ct),
                             str(tmp_path / "input.nii.gz")], capture_output=True, text=True)
    assert result.returncode != 0 and not (tmp_path / "input.nii.gz").exists()
    assert f"has no {NEEDED[name]}" in result.stderr and "Export the original images" in result.stderr


@pytest.mark.parametrize("name,value", [("PixelSpacing", b"0,9\\0,9 "), ("PixelSpacing", b"0\\0 "),
                                        ("ImageOrientationPatient", b"0.92\\0.39\\0\\-0.39\\0.92\\0 ")])
def test_unusable_geometry_is_refused_before_a_model_runs(portal, synthetic_ct, name, value):
    for path in synthetic_ct.iterdir():
        raw(path, name, value)
    series, = portal.inspect_upload(synthetic_ct)["series"]
    assert "invalid position, orientation or pixel spacing" in series["unavailable_reason"]


def test_a_spacing_of_zero_between_slices_is_refused_before_a_model_runs(portal, synthetic_ct):
    # ITK refuses to read such an image, which stopped the job after its start.
    for path in synthetic_ct.iterdir():
        ds = pydicom.dcmread(path)
        ds.SpacingBetweenSlices = 0
        ds.save_as(path)
    series, = portal.inspect_upload(synthetic_ct)["series"]
    assert "spacing between slices of 0" in series["unavailable_reason"]


@pytest.mark.parametrize("count", [1, 12])
def test_a_negative_spacing_between_slices_does_not_turn_the_image_upside_down(synthetic_ct, tmp_path, count):
    # Some Philips CT have SpacingBetweenSlices -1. ITK then turned the slice axis around.
    source = tmp_path / "source"
    make_series(synthetic_ct, source, count=count)
    mask = np.zeros((48, 32, count), np.uint8)
    mask[9:17, 9:17, :max(1, count // 3)] = 1
    expected = nib.load(inputs(source, tmp_path, mask)[0])
    grid, voxels = expected.affine, np.asarray(expected.dataobj).copy()
    for path in source.iterdir():
        ds = pydicom.dcmread(path)
        ds.SpacingBetweenSlices = -2
        ds.save_as(path)
    image_path, prediction, _ = inputs(source, tmp_path, mask)
    image = nib.load(image_path)
    np.testing.assert_allclose(image.affine, grid)
    np.testing.assert_array_equal(np.asarray(image.dataobj), voxels)
    result, _ = convert(source, tmp_path, image_path, prediction)
    assert result.returncode == 0, result.stderr


def test_images_of_two_studies_are_refused_before_a_model_runs(portal, synthetic_ct):
    other = generate_uid()
    for path in sorted(synthetic_ct.iterdir())[6:]:
        ds = pydicom.dcmread(path)
        ds.StudyInstanceUID = other
        ds.save_as(path)
    for series in portal.inspect_upload(synthetic_ct)["series"]:
        assert "frame of reference or study" in series["unavailable_reason"]


def test_a_single_image_without_thickness_is_refused_before_a_model_runs(portal, synthetic_ct, tmp_path):
    source = tmp_path / "source"
    without(make_series(synthetic_ct, source, count=1), ["SliceThickness", "SpacingBetweenSlices"], "removed")
    series, = portal.inspect_upload(source)["series"]
    assert "no slice thickness" in series["unavailable_reason"]


def test_a_single_image_keeps_its_slice_thickness(synthetic_ct, tmp_path):
    # ITK gave the image 1 mm, so the export refused the finished prediction.
    source = tmp_path / "source"
    without(make_series(synthetic_ct, source, count=1), ["SpacingBetweenSlices"], "removed")
    image_path, prediction, _ = inputs(source, tmp_path, np.pad(np.ones((8, 8, 1), np.uint8), ((9, 31), (9, 15), (0, 0))))
    assert nib.load(image_path).header.get_zooms()[2] == 2
    result, _ = convert(source, tmp_path, image_path, prediction)
    assert result.returncode == 0, result.stderr
