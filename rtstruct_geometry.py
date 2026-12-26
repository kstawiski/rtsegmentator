"""RTSTRUCT polygons on each acquired DICOM plane, without a volume affine.

rt-utils supplies the DICOM container. OpenCV uses its existing contour
convention (pixel centres, RETR_TREE, CHAIN_APPROX_SIMPLE). Patient coordinates
and SOP references come from the particular source image, in GDCM array order.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import tempfile
import warnings

import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.dataelem import RawDataElement
from pydicom.tag import Tag
from pydicom.valuerep import format_number_as_ds

from structure_labels import roi_name, side_pairs, unique_roi_names


def slice_geometry(ds):
    orientation = np.asarray(ds.ImageOrientationPatient, dtype=float)
    origin = np.asarray(ds.ImagePositionPatient, dtype=float)
    spacing = np.asarray(ds.PixelSpacing, dtype=float)
    if (orientation.shape != (6,) or origin.shape != (3,) or spacing.shape != (2,)
            or not all(np.isfinite(a).all() for a in (orientation, origin, spacing))
            or np.any(spacing <= 0)):
        raise ValueError("Invalid DICOM slice geometry")
    column, row = orientation[:3], orientation[3:]
    if (not np.isclose(np.linalg.norm(column), 1, atol=1e-4)
            or not np.isclose(np.linalg.norm(row), 1, atol=1e-4)
            or abs(column @ row) > 1e-4):
        raise ValueError("DICOM direction cosines are not orthonormal")
    return origin, column * spacing[1], row * spacing[0]


# An RTSTRUCT is of no use without these. The export reads them from every image.
NEEDED_ATTRIBUTES = {
    "SOPInstanceUID": "SOP Instance UID", "SOPClassUID": "SOP Class UID", "StudyInstanceUID": "Study Instance UID",
    "SeriesInstanceUID": "Series Instance UID", "FrameOfReferenceUID": "Frame of Reference UID",
    "ImagePositionPatient": "Image Position (Patient)", "ImageOrientationPatient": "Image Orientation (Patient)",
    "PixelSpacing": "Pixel Spacing"}


def image_problem(ds, alone=False):
    """Why no contour can be saved for this image, or an empty string. A header is enough to know it before a model runs."""
    if int(ds.get("NumberOfFrames") or 1) != 1 or "PerFrameFunctionalGroupsSequence" in ds:
        return ("The series is stored as multi-frame DICOM, which is not supported. "
                "Export it with one image per file and upload it again")
    try:
        problem = next((f"no {label}" for name, label in NEEDED_ATTRIBUTES.items() if not ds.get(name)), "")
        if not problem:
            slice_geometry(ds)
            if ds.get("SpacingBetweenSlices") is not None and float(ds.SpacingBetweenSlices) == 0:  # ITK refuses it.
                problem = "a spacing between slices of 0"
    except (TypeError, ValueError):
        problem = "an invalid position, orientation or pixel spacing"
    if problem:
        return (f"An image of the series has {problem}, so contours cannot be saved for it. "
                "Export the original images of the scanner again, not screenshots or converted copies")
    if alone and single_plane_step(ds) is None:
        return "The only image of the series has no slice thickness. Upload the whole series, or export the image with it"
    return ""


def dicom_grid(source, reference):
    """Return the original GDCM grid and acquired planes without reading pixels."""
    from dicom_series import ordered_dicom_files
    files = ordered_dicom_files(source)
    slices = [pydicom.dcmread(path, stop_before_pixels=True) for path in files]
    return acquired_grid(slices)


def single_plane_step(ds):
    try:
        step = abs(float(getattr(ds, "SpacingBetweenSlices", None) or getattr(ds, "SliceThickness", 0) or 0))
    except ValueError:
        return None
    return step if np.isfinite(step) and step > 0 else None


def acquired_grid(slices):
    first = slices[0]
    shape = (int(first.Columns), int(first.Rows), len(slices))
    uids = [str(ds.SOPInstanceUID) for ds in slices]
    if len(set(uids)) != len(uids):
        raise ValueError("Duplicate source SOP Instance UIDs")
    for ds in slices:
        if (int(getattr(ds, "NumberOfFrames", None) or 1) != 1
                or hasattr(ds, "PerFrameFunctionalGroupsSequence")
                or (int(ds.Columns), int(ds.Rows)) != shape[:2]
                or ds.FrameOfReferenceUID != first.FrameOfReferenceUID):
            raise ValueError("Inconsistent or multi-frame DICOM source images")
        slice_geometry(ds)

    # Reconstruct the original GDCM source grid. GDCM stores
    # irregular acquired planes at successive array indices, with the mean
    # endpoint distance in the NIfTI affine. That affine must not position RT
    # contours. Only an exact permutation/flip may restore a prediction here.
    origin, column, row = slice_geometry(first)
    normal = np.cross(column, row)
    normal /= np.linalg.norm(normal)
    affine = np.eye(4)
    affine[:3, 0], affine[:3, 1], affine[:3, 3] = column, row, origin
    if len(slices) > 1:
        step = np.linalg.norm(np.asarray(slices[-1].ImagePositionPatient) - origin) / (len(slices) - 1)
        if step <= 0:
            raise ValueError("Coincident DICOM source planes")
        affine[:3, 2] = normal * step
    else:
        step = single_plane_step(first)
        if step is None:
            raise ValueError("Invalid single-plane DICOM spacing")
        affine[:3, 2] = normal * step
    affine[:2] *= -1  # LPS -> RAS
    return shape, affine, slices


# rt_utils.ds_helper copies these from the first image. An RTSTRUCT may have them empty.
COPIED_ATTRIBUTES = ("StudyDate", "SeriesDate", "StudyTime", "SeriesTime", "StudyDescription", "SeriesDescription",
                     "StudyID", "PatientName", "PatientID", "PatientBirthDate", "PatientSex", "PatientAge",
                     "PatientSize", "PatientWeight")


def copy_optional(target, source, name):
    """Copy a value that an RTSTRUCT may have empty. A missing or unreadable one, as a weight of "80,5", becomes empty."""
    try:
        setattr(target, name, getattr(source, name, ""))
    except (TypeError, ValueError):
        setattr(target, name, "")


def create_rtstruct(source, model_input):
    shape, affine, slices = dicom_grid(source, model_input)
    if model_input.shape != shape:
        raise ValueError(f"model input shape {model_input.shape} does not match DICOM {shape}")
    if not np.allclose(model_input.affine, affine, atol=1e-3, rtol=0):
        raise ValueError("model input affine does not match the DICOM/GDCM source grid")

    from rt_utils import ds_helper
    from rt_utils.rtstruct import RTStruct
    # The headers are enough. The reader of rt-utils also decodes the pixels and drops an image that it cannot decode,
    # although the model has already read it.
    header = Dataset()
    for name in (*NEEDED_ATTRIBUTES, *COPIED_ATTRIBUTES):
        copy_optional(header, slices[0], name)
    return RTStruct(slices, ds_helper.create_rtstruct_dataset([header, *slices[1:]]))


RTSTRUCT_STAGING_PREFIX = ".rtstruct-partial-"


@contextmanager
def staged_rtstruct(output):
    """Stage beside output's directory, outside result walks, on the publication filesystem.

    rt-utils appends .dcm, so the private directory contains an explicit .dcm filename.
    A killed writer can leave this directory; neither packaging nor report readers visit it.
    When the job folder is unusable (a mount point, an unwritable parent) staging falls back
    to a hidden folder inside the output directory, which packaging also skips.
    """
    parent = Path(output).resolve().parent
    parent.mkdir(parents=True, exist_ok=True)
    root = parent.parent
    if not os.access(root, os.W_OK | os.X_OK) or root.stat().st_dev != parent.stat().st_dev:
        root = parent
    with tempfile.TemporaryDirectory(prefix=RTSTRUCT_STAGING_PREFIX, dir=root) as work:
        yield Path(work) / "partial.dcm"


def validate_image_reference(reference, source_images):
    """Require a selected source image and either of its recorded SOP classes."""
    uid = str(getattr(reference, "ReferencedSOPInstanceUID", ""))
    if uid not in source_images:
        raise ValueError("RTSTRUCT references missing or foreign source images")
    image = source_images[uid]
    classes = {str(value) for value in (
        getattr(image, "SOPClassUID", ""),
        getattr(getattr(image, "file_meta", None), "MediaStorageSOPClassUID", "")) if value}
    if str(getattr(reference, "ReferencedSOPClassUID", "")) not in classes:
        raise ValueError("RTSTRUCT referenced image SOP class mismatch")
    return uid


def validate_reference_identity(ds, source_slices):
    """Check saved frame, study, series and image references against selected sources."""
    frames = {str(image.FrameOfReferenceUID) for image in source_slices}
    series = {str(image.SeriesInstanceUID) for image in source_slices}
    studies = {str(image.StudyInstanceUID) for image in source_slices}
    # Patient text is not compared. rt-utils always writes ISO_IR 100, so a name outside Latin-1
    # (Polish names, for example) is saved with replacement characters and could never match.
    if str(getattr(ds, "StudyInstanceUID", "") or "") not in studies:
        raise ValueError("RTSTRUCT top-level StudyInstanceUID identity mismatch")
    images = {str(image.SOPInstanceUID): image for image in source_slices}
    if len(frames) != 1 or len(series) != 1 or len(studies) != 1:
        raise ValueError("Inconsistent DICOM source frame, study or series identity")
    frame, = frames
    series_uid, = series
    study_uid, = studies
    hierarchy_images = set()
    # RT Structure Set IOD stores the required frame identity in its sequences;
    # rt-utils does not write the optional top-level FrameOfReferenceUID.
    if hasattr(ds, "FrameOfReferenceUID") and str(ds.FrameOfReferenceUID) != frame:
        raise ValueError("RTSTRUCT frame identity mismatch")
    references = getattr(ds, "ReferencedFrameOfReferenceSequence", [])
    if not references:
        raise ValueError("RTSTRUCT missing frame references")
    for reference in references:
        if str(getattr(reference, "FrameOfReferenceUID", "")) != frame:
            raise ValueError("RTSTRUCT referenced frame identity mismatch")
        studies = getattr(reference, "RTReferencedStudySequence", [])
        if not studies:
            raise ValueError("RTSTRUCT missing referenced study")
        for study in studies:
            if str(getattr(study, "ReferencedSOPInstanceUID", "")) != study_uid:
                raise ValueError("RTSTRUCT referenced study identity mismatch")
            entries = getattr(study, "RTReferencedSeriesSequence", [])
            if not entries:
                raise ValueError("RTSTRUCT missing series references")
            for entry in entries:
                if str(getattr(entry, "SeriesInstanceUID", "")) != series_uid:
                    raise ValueError("RTSTRUCT referenced series identity mismatch")
                image_refs = getattr(entry, "ContourImageSequence", [])
                if not image_refs:
                    raise ValueError("RTSTRUCT missing hierarchy image references")
                for image_ref in image_refs:
                    hierarchy_images.add(validate_image_reference(image_ref, images))
    for roi in getattr(ds, "ROIContourSequence", []):
        for contour in getattr(roi, "ContourSequence", []):
            for image_ref in getattr(contour, "ContourImageSequence", []):
                uid = validate_image_reference(image_ref, images)
                if uid not in hierarchy_images:
                    raise ValueError("RTSTRUCT contour image missing from series hierarchy")
    for roi in getattr(ds, "StructureSetROISequence", []):
        if str(getattr(roi, "ReferencedFrameOfReferenceUID", "")) != frame:
            raise ValueError("RTSTRUCT ROI frame identity mismatch")


def validate_roi_completeness(rois, contours, expected_names):
    """Require exactly one saved ROI and contour set per expected structure."""
    names = {int(roi.ROINumber): str(roi.ROIName) for roi in rois}
    numbers = [int(roi.ReferencedROINumber) for roi in contours]
    if (len(rois) != len(expected_names) or len(contours) != len(expected_names)
            or len(names) != len(rois) or set(names.values()) != set(expected_names)
            or len(set(numbers)) != len(numbers) or set(numbers) != set(names)):
        raise ValueError("RTSTRUCT ROI count or identity does not match non-empty inputs")



def _runs(row):
    return np.flatnonzero(np.diff(row, prepend=0, append=0)).reshape(-1, 2)


def _areas(plane):
    """Cut the outlined area between pixel rows into simple polygons without holes.

    Between two rows the area lies beside each run of pixels set in both of them.
    Strips that continue each other form one polygon. Returns the pixels covered.
    """
    pieces, above = [], []
    covered = np.zeros_like(plane)
    for y in range(len(plane) - 1):
        rows = plane[y:y+2]
        current = []
        for x, stop in _runs(rows[0] & rows[1]):
            left = [x - (x > 0 and row[x-1]) for row in rows]
            right = [stop - 1 + (stop < len(row) and row[stop]) for row in rows]
            if left == right:
                continue
            for k in (0, 1):
                covered[y+k, left[k]:right[k]+1] = 1
            i = next((i for i, (a, b) in enumerate(above)
                      if max(a[-1][0], left[0]) < min(b[-1][0], right[0])), None)
            if i is None:
                piece = [], []
                pieces.append(piece)
            else:
                piece = above.pop(i)
            for side, ends in zip(piece, (left, right)):
                side.extend([(ends[0], y), (ends[1], y+1)])
            current.append(piece)
        above = current
    polygons = []
    for left, right in pieces:
        points = np.array(left + right[::-1], dtype=np.int32)
        points = points[np.any(points != np.roll(points, 1, axis=0), axis=1)]
        before, after = (np.sign(step) for step in (points - np.roll(points, 1, axis=0),
                                                    np.roll(points, -1, axis=0) - points))
        polygons.append(points[np.any(before != after, axis=1)][:, None, :])
    return polygons, covered


def _simple_pieces(plane, polygons):
    """Split pinches and shared walls into simple pieces that enclose the same area.

    OpenCV may visit a boundary pixel twice, even on a straight segment
    compressed by CHAIN_APPROX_SIMPLE. Such outlines are ambiguous under
    CLOSED_PLANAR union with strict containment.
    """
    import cv2
    if all(len(p) <= 2 for p in polygons):
        return polygons
    full, _ = cv2.findContours(plane, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    points = []
    for path, simple in zip(full, polygons):
        # Lines run back along themselves. A three-pixel bend is two
        # such segments. Neither has an enclosed region to split.
        if len(simple) <= 2:
            continue
        if len(path) == 4 and (np.array_equal(path[1], path[3]) or np.array_equal(path[0], path[2])):
            continue
        points.append(path[:, 0, :])
    if not points:
        return polygons
    points = np.concatenate(points)
    if len(np.unique(points[:, 1] * plane.shape[1] + points[:, 0])) == len(points):
        return polygons
    pieces, covered = _areas(plane)
    # The other pixels enclose nothing. They remain points and straight lines.
    boxes = []
    previous = {}
    for y, row in enumerate(plane & ~covered & 1):
        current = {}
        for x, stop in _runs(row):
            key = (x, stop)
            if key in previous:
                box = previous[key]
                box[3] = y
            else:
                box = [x, y, stop-1, y]
                boxes.append(box)
            current[key] = box
        previous = current
    return pieces + [np.array(list(dict.fromkeys([(x, y), (u, y), (u, v), (x, v)])), dtype=np.int32)[:, None, :]
                     for x, y, u, v in boxes]


def add_roi(rt, mask, name, color, *, offset=(0, 0, 0), bounds_out=None, plane_geometry=None,
            interpreted_type=None, simple_contours=False):
    """Add a [column,row,slice] box at its source offset; False if no contour exists."""
    import cv2
    contours = []
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    ox, oy, oz = offset
    for k in range(mask.shape[2]):
        ds = rt.series_data[k + oz]
        plane = mask[:, :, k].T.astype(np.uint8)
        polygons, _ = cv2.findContours(plane, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if simple_contours:
            polygons = _simple_pieces(plane, polygons)
        origin, column, row = (slice_geometry(ds) if plane_geometry is None
                               else plane_geometry[k + oz])
        for polygon in polygons:
            xy = polygon[:, 0, :] + np.array([ox, oy])
            # Match rt-utils' complete pixel-centre contour set, including
            # single points and zero-area lines. Removing these pieces loses
            # source voxels and can shrink an ROI's physical bounds.
            contour = Dataset()
            syntax = rt.ds.file_meta.TransferSyntaxUID
            contour.set_original_encoding(syntax.is_implicit_VR, syntax.is_little_endian,
                                          contour._character_set)
            contour.ContourGeometricType = "CLOSED_PLANAR"
            contour.NumberOfContourPoints = len(xy)
            points = origin + xy[:, :1] * column + xy[:, 1:] * row
            # Store exactly the original DS strings as an unconverted element.
            # pydicom writes raw elements directly; callers inspecting this
            # dataset still get the usual lazy DS conversion on first access.
            # No global validation settings are changed.
            encoded = "\\".join(format_number_as_ds(float(value))
                                for value in points.ravel()).encode("ascii")
            if len(encoded) % 2:
                encoded += b" "
            tag = Tag(0x3006, 0x0050)
            contour[tag] = RawDataElement(tag, "DS", len(encoded), encoded,
                                          0, syntax.is_implicit_VR, syntax.is_little_endian)
            lower = np.minimum(lower, points.min(0))
            upper = np.maximum(upper, points.max(0))
            reference = Dataset()
            reference.ReferencedSOPClassUID = ds.SOPClassUID
            reference.ReferencedSOPInstanceUID = ds.SOPInstanceUID
            contour.ContourImageSequence = [reference]
            contours.append(contour)
    if not contours:
        return False

    number = len(rt.ds.StructureSetROISequence) + 1
    from rt_utils import ds_helper
    from rt_utils.utils import ROIData
    roi_data = ROIData(mask.transpose(1, 0, 2), color, number, str(name),
                       rt.series_data[0].FrameOfReferenceUID)
    rt.ds.StructureSetROISequence.append(ds_helper.create_structure_set_roi(roi_data))
    geometry = Dataset()
    geometry.ReferencedROINumber = number
    geometry.ROIDisplayColor = color
    geometry.ContourSequence = contours
    rt.ds.ROIContourSequence.append(geometry)
    observation = ds_helper.create_rtroi_observation(roi_data)
    if interpreted_type is not None:
        observation.RTROIInterpretedType = interpreted_type
    rt.ds.RTROIObservationsSequence.append(observation)
    if bounds_out is not None:
        # Every linear-coordinate extremum of foreground pixels lies on its
        # contour, including points/lines and interior/exterior boundaries.
        bounds_out.extend((lower, upper))
    return True


def mask_bounds(mask, slices, *, offset=(0, 0, 0)):
    """Physical bounds of a voxel box using its source offset and acquired planes."""
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    ox, oy, oz = offset
    for k in range(mask.shape[2]):
        ds = slices[k + oz]
        xy = np.argwhere(mask[:, :, k])
        if not len(xy):
            continue
        xy += np.array([ox, oy])
        origin, column, row = slice_geometry(ds)
        points = origin + xy[:, :1] * column + xy[:, 1:] * row
        lower = np.minimum(lower, points.min(0))
        upper = np.maximum(upper, points.max(0))
    return lower, upper


# Whole-body models draw tiny false structures, but a small one can also be real or the cut end of an organ that
# continues outside the scan. It stays in the RTSTRUCT, and the person is asked to look. 0.05 mL is a ball of 4.6 mm,
# or 17 voxels of a CT with 1 x 1 x 3 mm. In 15 public CT and MR series (docs/validation.md) 23 of 1288 structures
# were smaller, 13 of them on the first or last slice.
SMALL_STRUCTURE_ML = 0.05


# A model can exchange left and right although every contour lies exactly on its mask. The two centres then lie on the
# wrong sides of each other. Two halves that touch the midline, or lie one in front of the other, can do that by a few
# millimetres without a fault. So the distance along the left-right axis has to be 5 mm and the direction within 60 degrees of the left-right axis.
EXCHANGED_SIDES_MM = 5


def contour_areas(pieces):
    """Area in square mm of each contour, given as an array of points in patient coordinates."""
    return np.array([np.linalg.norm(np.cross(points - points[0], np.roll(points, -1, 0) - points[0]).sum(0)) / 2
                     for points in pieces])


def contour_centre(pieces):
    """Centre of an ROI in patient coordinates from its contours, weighted by their area."""
    return np.average([(points.min(0) + points.max(0)) / 2 for points in pieces], axis=0,
                      weights=contour_areas(pieces) + 1e-3)  # A line or a single point has no area.


def exchanged_sides(centres):
    """(pairs with exchanged sides, number of pairs). In DICOM +x is the patient's left in every patient position."""
    pairs = side_pairs(centres)
    apart = [centres[left] - centres[right] for left, right in pairs]
    return [pair for pair, d in zip(pairs, apart) if d[0] <= -max(EXCHANGED_SIDES_MM, np.linalg.norm(d) / 2)], len(pairs)


def report_doubts(output, written, centres, affine, slices):
    """Log very small structures and exchanged sides. written maps each name to its voxel count and range of slices."""
    voxel_ml = abs(float(np.linalg.det(np.asarray(affine)[:3, :3]))) / 1000
    small = [{"name": name, "volume_ml": float(f"{count * voxel_ml:.3g}"),
              "at_scan_end": planes.start == 0 or planes.stop == slices}
             for name, (count, planes) in written.items() if count * voxel_ml < SMALL_STRUCTURE_ML]
    # A false speck can lie anywhere, so it says nothing about the sides.
    exchanged, _ = exchanged_sides({name: centre for name, centre in centres.items()
                                    if name not in {roi["name"] for roi in small}})
    if small or exchanged:
        print("RTSTRUCT_DOUBTS " + json.dumps({"output": Path(output).name, "small": small, "exchanged": exchanged}),
              file=sys.stderr, flush=True)


def report_omissions(output, omitted):
    if omitted:
        # Both local and SSH workers retain stderr in the job log. The portal
        # publishes these structured notes in metadata and the result ZIP.
        print("RTSTRUCT_CONVERSION_NOTE " + json.dumps({
            "output": Path(output).name, "omitted_rois": omitted}), file=sys.stderr, flush=True)
        for roi in omitted:
            if roi["voxels"] == 0:
                warnings.warn(f"RTSTRUCT empty structure: {roi['name']} (0 voxels)",
                              UserWarning, stacklevel=2)
