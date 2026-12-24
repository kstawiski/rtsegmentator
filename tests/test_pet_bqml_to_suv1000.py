"""SUV for the ISRT PET models, against values worked out from the dose, weight and decay time."""
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset

from test_viewer import make_series

ROOT = Path(__file__).resolve().parents[1]
HOUR, HALF_LIFE = 3600, 6586.2
DOSE, WEIGHT = 300e6, 75.0
NO_ACQUISITION = {'AcquisitionDate': None, 'AcquisitionTime': None}


def suv(template, tmp_path, radio, **tags):
    source = tmp_path / 'pet'
    item = Dataset()
    for name, value in {'RadionuclideTotalDose': DOSE, 'RadionuclideHalfLife': HALF_LIFE,
                        'RadiopharmaceuticalStartTime': '110000', **radio}.items():
        setattr(item, name, value)
    values = {'Modality': 'PT', 'Units': 'BQML', 'DecayCorrection': 'START', 'PatientWeight': WEIGHT,
              'StudyDate': '20260105', 'SeriesDate': '20260105', 'SeriesTime': '120000',
              'AcquisitionDate': '20260105',
              'AcquisitionTime': '120000', 'RescaleSlope': 1, 'RescaleIntercept': 0,
              'RadiopharmaceuticalInformationSequence': [item], **tags}
    for path in make_series(template, source):
        ds = pydicom.dcmread(path)
        for name, value in values.items():
            setattr(ds, name, value)
        ds.save_as(path)
    activity = tmp_path / 'activity.nii.gz'
    nib.save(nib.Nifti1Image(np.full((4, 4, 4), 10000, np.float32), np.eye(4)), activity)
    result = subprocess.run([sys.executable, ROOT / 'pet_bqml_to_suv1000.py', activity, source, tmp_path / 'suv.nii.gz'],
                            capture_output=True, text=True)
    if result.returncode:
        return result.stderr
    return float(nib.load(tmp_path / 'suv.nii.gz').get_fdata().mean()) / 1000


def expected(seconds):
    return 10000 * WEIGHT * 1000 / (DOSE * 2 ** (-seconds / HALF_LIFE))


@pytest.mark.parametrize('seconds,radio,tags', [
    (HOUR, {}, {}),
    (HOUR, {'RadiopharmaceuticalStartTime': '233000'}, {'SeriesTime': '003000', 'AcquisitionTime': '003000'}),
    (HOUR, {'RadiopharmaceuticalStartDateTime': '20260104233000'}, {'SeriesTime': '003000', 'AcquisitionTime': '003000'}),
    (HOUR, {}, {'AcquisitionTime': '122000'}),  # a later bed position
    (0, {}, {'DecayCorrection': 'ADMIN'}),
    # The injection time in another zone than the scan times, in the same zone, and without seconds.
    (HOUR, {'RadiopharmaceuticalStartDateTime': '20260105120000+0200'}, {'TimezoneOffsetFromUTC': '+0100'}),
    (HOUR, {'RadiopharmaceuticalStartDateTime': '20260105110000.00+0100'}, {'TimezoneOffsetFromUTC': '+0100'}),
    (HOUR, {'RadiopharmaceuticalStartDateTime': '202601051100+0100'}, {'TimezoneOffsetFromUTC': '+0100'}),
    # Only the injection names its zone, but the time of day beside it uses the clock of the scan times.
    (HOUR, {'RadiopharmaceuticalStartDateTime': '20260105110000+0100'}, {}),
    # The acquisition times in the other forms that DICOM allows.
    (HOUR, {}, {**NO_ACQUISITION, 'AcquisitionTime': '122000'}),
    (HOUR, {'RadiopharmaceuticalStartTime': '225000'},
     {**NO_ACQUISITION, 'SeriesTime': '235000', 'AcquisitionTime': '001000'}),
    (HOUR, {}, {**NO_ACQUISITION, 'AcquisitionDateTime': '20260105130000+0200', 'TimezoneOffsetFromUTC': '+0100'}),
    # A reconstruction made three hours after the scan; the frame times still give the scan start.
    (HOUR, {}, {'SeriesTime': '150000', 'FrameReferenceTime': 59937, 'ActualFrameDuration': 120000}),
])
def test_suv_matches_the_dose_that_is_left_at_the_reference_time(synthetic_ct, tmp_path, seconds, radio, tags):
    assert suv(synthetic_ct, tmp_path, radio, **tags) == pytest.approx(expected(seconds), rel=1e-3)


@pytest.mark.parametrize('message,radio,tags', [
    ('injection time', {'RadiopharmaceuticalStartTime': '120500'}, {}),
    ('injection time', {'RadiopharmaceuticalStartDateTime': '20260105130000'}, {}),
    ('later than its acquisition', {}, {'SeriesTime': '150000'}),
    ('later than its acquisition', {}, {**NO_ACQUISITION, 'SeriesTime': '150000', 'AcquisitionTime': '120000'}),
    ('later than its acquisition', {}, {**NO_ACQUISITION, 'SeriesTime': '150000', 'AcquisitionDateTime': '20260105120000'}),
    ('time zone', {'RadiopharmaceuticalStartDateTime': '20260105100000+0000'}, {}),
    ('time zone', {'RadiopharmaceuticalStartDateTime': '20260105110000+0100', 'RadiopharmaceuticalStartTime': None}, {}),
    ('DecayCorrection=NONE', {}, {'DecayCorrection': 'NONE'}),
    # START and ADMIN images of the same patient differ by the decay during the uptake, 1.46 times after an hour.
    ('DecayCorrection is missing', {}, {'DecayCorrection': None}),
    ('probably in MBq', {'RadionuclideTotalDose': 300}, {}),
    ('no PatientWeight', {}, {'PatientWeight': None}),
    ('no PatientWeight', {}, {'PatientWeight': 0}),
])
def test_series_without_a_reliable_suv_is_refused(synthetic_ct, tmp_path, message, radio, tags):
    result = suv(synthetic_ct, tmp_path, radio, **tags)
    assert isinstance(result, str), f'accepted with SUV {result}'
    assert message in result and 'Traceback' not in result
