"""Voxel values against the stored numbers and the rescale tags of each image."""
import nibabel as nib
import numpy as np
import pydicom
import pytest

from pet_to_suvbw import convert_dicom_series_to_suvbw_nifti
from test_series_stack import convert
from test_viewer import make_series

SLOPES = [1, 1.7, 3.3, .001, 1, 2.5]


@pytest.mark.parametrize("target", ["nifti", "suv"])
def test_each_image_keeps_its_own_rescale(synthetic_ct, tmp_path, target):
    source, output = tmp_path / "source", tmp_path / "input.nii.gz"
    stored = np.linspace(0, 30000, 32 * 48).astype(np.int16).reshape(32, 48)
    expected = []
    for slope, path in zip(SLOPES, make_series(synthetic_ct, source)):
        ds = pydicom.dcmread(path)
        ds.Modality, ds.Units, ds.SUVType = "PT", "GML", "BW"
        ds.RescaleSlope, ds.RescaleIntercept, ds.PixelData = slope, 0, stored.tobytes()
        for name in ("SmallestImagePixelValue", "LargestImagePixelValue"):
            if name in ds: delattr(ds, name)
        ds.save_as(path, enforce_file_format=True)
        expected.append(stored * slope)
    if target == "nifti":
        result = convert(source, output)
        assert result.returncode == 0, result.stderr
    else:
        convert_dicom_series_to_suvbw_nifti(source, output)
    np.testing.assert_allclose(nib.load(output).get_fdata(), np.stack(expected).T, rtol=1e-6)
