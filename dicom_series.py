"""Source-plane ordering shared by NIfTI conversion and RTSTRUCT writing."""
from pathlib import Path
from functools import lru_cache

import numpy as np
import pydicom
import SimpleITK as sitk

from rtstruct_geometry import image_problem


def ordered_dicom_files(source):
    directory = Path(source).resolve()
    stat = directory.stat()
    count = sum(1 for _ in directory.iterdir())
    # Callers may mutate their result without changing the cached ordering.
    return list(_ordered_dicom_files(str(directory), stat.st_mtime_ns, count))


def series_reader(files):
    """Reader that keeps the rescaled values of every image.

    ITK takes the voxel type from the first image. After a first image with slope 1, as an empty
    PET slice can have, the fractional values of the others were cut and large ones wrapped around.
    The same happens when the images store their pixels differently.
    """
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    names = ["RescaleSlope", "RescaleIntercept", "BitsAllocated", "BitsStored", "PixelRepresentation"]
    headers = (pydicom.dcmread(path, stop_before_pixels=True, specific_tags=names) for path in files)
    if len({tuple(ds.get(name) for name in names) for ds in headers}) > 1:
        reader.SetOutputPixelType(sitk.sitkFloat64)
    return reader


def read_series(files):
    """Read files in the order of ordered_dicom_files, which ascends along the slice normal."""
    image = series_reader(files).Execute()
    direction = np.reshape(image.GetDirection(), (3, 3))
    if np.linalg.det(direction) < 0:
        # ITK turns the slice axis around when SpacingBetweenSlices is negative, as in some Philips CT.
        # The image would then lie upside down in the patient.
        direction[:, 2] *= -1
        image.SetDirection(direction.ravel().tolist())
    return image


@lru_cache(maxsize=32)
def _ordered_dicom_files(source, mtime_ns, entry_count):
    series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(source) or []
    if len(series_ids) != 1:
        raise ValueError(f"expected one DICOM series, found {len(series_ids)}")
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(source, series_ids[0])
    if not files:
        raise ValueError("DICOM series contains no source slices")
    check_stack(files)
    return tuple(files)


def check_stack(files):
    """Require one image per position, in ascending order along the slice normal.

    GDCM falls back to the instance numbers when two images share a position. The NIfTI
    affine would then describe other planes, often a mirrored patient with left and right swapped.
    """
    positions, first = [], None
    for path in files:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        if problem := image_problem(ds, alone=len(files) == 1):
            raise ValueError(problem + ".")
        plane = (np.asarray(ds.ImageOrientationPatient, dtype=float), np.asarray(ds.PixelSpacing, dtype=float),
                 (ds.Rows, ds.Columns))
        first = first or plane
        if (plane[2] != first[2] or not np.allclose(plane[0], first[0], rtol=0, atol=1e-2)
                or not np.allclose(plane[1], first[1], rtol=1e-3, atol=0)):
            raise ValueError("The series mixes images of different size, pixel spacing or orientation. "
                             "Upload one volume as its own series.")
        normal = np.cross(first[0][:3], first[0][3:])
        positions.append(float(normal @ np.asarray(ds.ImagePositionPatient, dtype=float)))
    if (np.diff(positions) > 1e-3).all():
        return
    planes = 1 + int(np.count_nonzero(np.diff(np.sort(positions)) > 1e-3))
    if planes < len(files):
        raise ValueError(f"The series has {len(files)} images but only {planes} slice positions, for example several "
                         "phases, echoes or b-values. Upload a series with one image for each slice position.")
    raise ValueError("The images of the series do not form one stack of parallel slices. Upload one complete volume.")
