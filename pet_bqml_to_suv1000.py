#!/usr/bin/env python3
"""Convert a BQML PET NIfTI to the SUVbw*1000 convention used by ISRT models."""
import argparse
import datetime as dt
import math
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom

from dicom_series import ordered_dicom_files
from pet_to_suvbw import MIN_PLAUSIBLE_DOSE_BQ, compute_suvbw_from_datasets

p = argparse.ArgumentParser()
p.add_argument("input_nifti")
p.add_argument("dicom_dir")
p.add_argument("output_nifti")
a = p.parse_args()

headers = [pydicom.dcmread(path, stop_before_pixels=True) for path in ordered_dicom_files(a.dicom_dir)]
ds = headers[0]
if str(getattr(ds, "Units", "")).upper() != "BQML":
    raise SystemExit(f"Expected PET Units=BQML, got {getattr(ds, 'Units', None)!r}")
radio = (getattr(ds, "RadiopharmaceuticalInformationSequence", None) or [pydicom.Dataset()])[0]


def positive(source, name):
    value = float(getattr(source, name, None) or 0)
    if not value > 0:
        raise SystemExit(f"The PET series has no {name}, so SUV cannot be calculated. "
                         "Export the series again with this value.")
    return value


def parse_datetime(date: str, time: str) -> dt.datetime:
    time = time.split(".")[0].ljust(6, "0")[:6]
    return dt.datetime.strptime(date + time, "%Y%m%d%H%M%S")


def decay_seconds() -> float:
    """Time from the injection to the moment the pixel values are corrected to."""
    correction = str(getattr(ds, "DecayCorrection", "") or "").upper()
    if not correction:
        raise SystemExit("The PET series does not say to which time its values are corrected for decay "
                         "(DecayCorrection is missing), so SUV cannot be calculated. "
                         "Export the original series of the scanner again.")
    if correction == "ADMIN":
        return 0.0
    if correction != "START":
        raise SystemExit(f"The PET series has DecayCorrection={correction}, so SUV cannot be calculated. "
                         "Upload a series that is corrected for decay.")
    # DECY/START pixel values are referenced to series start, not each later bed frame.
    scan = parse_datetime(str(ds.SeriesDate), str(ds.SeriesTime))
    acquired = [parse_datetime(str(x.AcquisitionDate), str(x.AcquisitionTime)) for x in headers
                if getattr(x, "AcquisitionDate", None) and getattr(x, "AcquisitionTime", None)]
    if acquired and (scan - min(acquired)).total_seconds() > half_life_s / 100:
        # A later reconstruction wrote its own time into the series.
        try:
            return compute_suvbw_from_datasets(headers, require_corrected_image=False)["elapsed_seconds"]
        except ValueError as error:
            raise SystemExit("The series time of the PET is later than its acquisition, so SUV cannot be calculated. "
                             f"Upload the original reconstruction. Details: {error}") from error
    start_dt_text = str(getattr(radio, "RadiopharmaceuticalStartDateTime", "") or "")
    if start_dt_text:
        elapsed = (scan - parse_datetime(start_dt_text[:8], start_dt_text[8:])).total_seconds()
        longest = max(86400, 10 * half_life_s)
    else:  # Only the time of day is known, so the injection may be on the evening before.
        injection = parse_datetime(str(ds.SeriesDate), str(radio.RadiopharmaceuticalStartTime))
        elapsed = (scan - injection).total_seconds() % 86400
        longest = 43200
    if not 0 <= elapsed <= longest:
        raise SystemExit("The injection time of the PET series does not fit the time of the scan, so SUV cannot be "
                         "calculated. Correct the injection date and time and export the series again.")
    return elapsed


weight_kg = positive(ds, "PatientWeight")
dose_bq = positive(radio, "RadionuclideTotalDose")
if dose_bq < MIN_PLAUSIBLE_DOSE_BQ:
    raise SystemExit(f"The PET series gives an injected dose of {dose_bq:g} Bq. The value is probably in MBq. "
                     "Correct RadionuclideTotalDose to Bq and export the series again.")
half_life_s = positive(radio, "RadionuclideHalfLife")
elapsed = decay_seconds()
decayed_dose = dose_bq * math.exp(-math.log(2.0) * elapsed / half_life_s)
factor = weight_kg * 1000.0 / decayed_dose

img = nib.load(a.input_nifti)
bqml = np.asarray(img.dataobj, dtype=np.float32)
suv1000 = bqml * factor * 1000.0
target = Path(a.output_nifti)
target.parent.mkdir(parents=True, exist_ok=True)
nib.save(nib.Nifti1Image(suv1000.astype(np.float32), img.affine, img.header), target)
print({"elapsed_s": elapsed, "decayed_dose_bq": decayed_dose,
       "suvbw_factor": factor, "suv_max": float(suv1000.max() / 1000.0),
       "output": str(target)})
