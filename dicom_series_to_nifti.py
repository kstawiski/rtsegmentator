"""Convert a single staged DICOM series to geometry-preserving NIfTI."""
import locale
from pathlib import Path
import sys

import SimpleITK as sitk
from dicom_series import ordered_dicom_files
from orientation_contract import normalize_file

if sys.platform == 'win32':  # Otherwise the NIfTI writer cannot open a path with, for example, Polish letters.
    locale.setlocale(locale.LC_CTYPE, '.UTF8')
source, output = Path(sys.argv[1]), Path(sys.argv[2])
files = ordered_dicom_files(source)
reader = sitk.ImageSeriesReader()
reader.SetFileNames(files)
image = reader.Execute()
output.parent.mkdir(parents=True, exist_ok=True)
sitk.WriteImage(image, str(output), True)
contract = normalize_file(output)
print(f"Orientation contract: {contract['source_axcodes']} -> {contract['target_axcodes']}; changed={contract['changed']}")
print(f"{len(files)} slices -> {image.GetSize()} {image.GetSpacing()}")
