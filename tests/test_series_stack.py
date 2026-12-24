"""Series whose images do not form one stack must not reach a model."""
import copy
import subprocess
import sys

import pydicom
from pydicom.uid import generate_uid
import pytest

from test_rtstruct_geometry import ROOT
from test_viewer import make_series


def convert(source, target):
    return subprocess.run([sys.executable, str(ROOT / "dicom_series_to_nifti.py"), str(source), str(target)],
                          capture_output=True, text=True)


def repeat(path, name, number):
    ds = copy.deepcopy(pydicom.dcmread(path))
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.InstanceNumber = number
    ds.save_as(path.with_name(name), enforce_file_format=True)


@pytest.mark.parametrize("volumes", [False, True])
def test_repeated_slice_positions_are_refused(synthetic_ct, tmp_path, volumes):
    # The fixture numbers its images from head to foot, so the fallback order mirrored the volume.
    source = tmp_path / "source"
    paths = make_series(synthetic_ct, source)
    for i, path in enumerate(paths if volumes else paths[2:3]):
        repeat(path, f"repeat-{i}.dcm", 20 - i)
    result = convert(source, tmp_path / "input.nii.gz")
    assert result.returncode != 0
    assert (f"The series has {12 if volumes else 7} images but only 6 slice positions" in result.stderr
            and "Upload a series with one image" in result.stderr)
    assert not (tmp_path / "input.nii.gz").exists()


def test_multi_frame_file_is_refused_with_the_next_step(synthetic_ct, tmp_path):
    source = tmp_path / "source"
    path, = make_series(synthetic_ct, source, count=1)
    ds = pydicom.dcmread(path)
    ds.NumberOfFrames, ds.PixelData = 3, ds.PixelData * 3
    ds.save_as(path, enforce_file_format=True)
    result = convert(source, tmp_path / "input.nii.gz")
    assert result.returncode != 0
    assert "Export it with one image per file" in result.stderr
