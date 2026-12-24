"""Headers with missing, empty or unreadable attributes, on synthetic images.

What an RTSTRUCT may leave empty must not stop the export.
"""
import nibabel as nib
import numpy as np
import pydicom
from pydicom.datadict import dictionary_VR, tag_for_keyword
from pydicom.dataelem import RawDataElement
from pydicom.tag import Tag
import pytest

from rtstruct_geometry import create_rtstruct
from test_rtstruct_geometry import convert, inputs
from test_target_export import synthetic_run, synthetic_targets
from test_viewer import make_series

OPTIONAL = ("StudyDate", "StudyTime", "StudyID", "AccessionNumber", "ReferringPhysicianName", "PatientName", "PatientID",
            "PatientBirthDate", "PatientSex", "PatientWeight", "SpecificCharacterSet", "SeriesNumber", "InstanceNumber")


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
