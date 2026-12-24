"""Copies of a DICOM image series without identity, and the way back for the structure set drawn on them.

The copies are built from an allowlist. An attribute that is not listed here never leaves the computer.
"""
from __future__ import annotations

import datetime
import io
import os
from pathlib import Path

import pydicom
from pydicom.datadict import dictionary_VR
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import generate_uid

# What dicom_series_to_nifti.py, rt-utils and convert_validate_rtstruct.py read: geometry, pixel coding, classes.
KEPT = (
    "SOPClassUID", "Modality", "InstanceNumber", "ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing",
    "SliceThickness", "SpacingBetweenSlices", "SamplesPerPixel", "PhotometricInterpretation", "PlanarConfiguration",
    "NumberOfFrames", "Rows", "Columns", "BitsAllocated", "BitsStored", "HighBit", "PixelRepresentation",
    "RescaleIntercept", "RescaleSlope", "PixelData",
)
REPLACED = ("SOPInstanceUID", "StudyInstanceUID", "SeriesInstanceUID", "FrameOfReferenceUID")
# rt-utils reads these three without a default.
EMPTY = ("StudyDate", "StudyTime", "StudyID")
NEEDED = (*REPLACED, "SOPClassUID", "Modality", "Rows", "Columns", "ImagePositionPatient", "ImageOrientationPatient",
          "PixelSpacing", "PixelData")
MODALITIES = ("CT", "MR")
# rt_utils.ds_helper copies these from the first image of the series into a new structure set.
RESTORED = ("StudyDate", "SeriesDate", "StudyTime", "SeriesTime", "StudyDescription", "StudyInstanceUID", "StudyID",
            "PatientName", "PatientID", "PatientBirthDate", "PatientSex", "PatientAge", "PatientSize", "PatientWeight")


class DeidentificationError(ValueError):
    """The series cannot be sent or its result cannot be restored. The message names no patient and no UID."""


class SeriesIdentity:
    """Random UID for each original UID, and the original files. It stays on this computer."""

    def __init__(self):
        self.replacements = {}
        self.files = {}

    def replacement(self, uid):
        return self.replacements.setdefault(str(uid), generate_uid(prefix=None))

    def restore_text(self, text):
        for original, replacement in self.replacements.items():
            text = text.replace(replacement, original)
        return text

    def restore_rtstruct(self, source, target):
        """Give a structure set the identity that a run on the original images writes."""
        from rtstruct_geometry import copy_optional, validate_reference_identity
        dataset = pydicom.dcmread(source)
        try:
            study = dataset.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0]
            first = str(study.RTReferencedSeriesSequence[0].ContourImageSequence[0].ReferencedSOPInstanceUID)
        except (AttributeError, IndexError):
            raise DeidentificationError("The structure set refers to no image.") from None
        originals = {replacement: original for original, replacement in self.replacements.items()}
        restore_uids(dataset, originals)
        if originals.get(first) not in self.files:
            raise DeidentificationError("The structure set refers to an image that was not sent.")
        images = {uid: pydicom.dcmread(path, stop_before_pixels=True) for uid, path in self.files.items()}
        for name in RESTORED:
            copy_optional(dataset, images[originals[first]], name)
        # The other computer has another clock and time zone.
        now = datetime.datetime.now()
        dataset.InstanceCreationDate = dataset.StructureSetDate = now.strftime("%Y%m%d")
        dataset.InstanceCreationTime = dataset.StructureSetTime = now.strftime("%H%M%S.%f")
        try:
            validate_reference_identity(dataset, list(images.values()))
        except ValueError as exc:
            raise DeidentificationError(f"The structure set does not match the images: {exc}") from None
        dataset.save_as(target, enforce_file_format=True)


def restore_uids(dataset, originals):
    for tag in list(dataset.keys()):
        element = dataset.get_item(tag)  # Raw elements stay raw: only UIDs and sequences are decoded.
        try:
            vr = element.VR or dictionary_VR(tag)
        except KeyError:
            continue
        if vr == "SQ":
            for item in dataset[tag].value:
                restore_uids(item, originals)
        elif vr == "UI":
            value = dataset[tag].value
            if isinstance(value, str) and value in originals:
                dataset[tag].value = originals[value]


def deidentified_copy(source, identity):
    dataset = pydicom.dcmread(source)
    missing = [name for name in NEEDED if name not in dataset]
    if missing:
        raise DeidentificationError(f"An image of this series has no {', '.join(missing)}.")
    if dataset.Modality not in MODALITIES:
        raise DeidentificationError("Only CT and MR series can be sent.")
    if int(getattr(dataset, "NumberOfFrames", None) or 1) != 1 or "PerFrameFunctionalGroupsSequence" in dataset:
        raise DeidentificationError("Multi-frame images are not supported.")
    if str(getattr(dataset, "BurnedInAnnotation", "")).strip().upper() == "YES":
        raise DeidentificationError("The series is marked as having text burned into the images. "
                                    "The text can name the patient and cannot be removed.")
    meta = FileMetaDataset()
    meta.TransferSyntaxUID = dataset.file_meta.TransferSyntaxUID
    meta.MediaStorageSOPClassUID = dataset.SOPClassUID
    meta.MediaStorageSOPInstanceUID = identity.replacement(dataset.SOPInstanceUID)
    copy = FileDataset(None, Dataset(), file_meta=meta, preamble=b"\0" * 128)
    for name in KEPT:
        if name in dataset:
            copy[name] = dataset[name]
    for name in REPLACED:
        setattr(copy, name, identity.replacement(dataset[name].value))
    for name in EMPTY:
        setattr(copy, name, "")
    buffer = io.BytesIO()
    copy.save_as(buffer, enforce_file_format=True)
    return str(dataset.SOPInstanceUID), str(dataset.SeriesInstanceUID), buffer.getvalue()


def is_image(path):
    """Converters pass over files that are not DICOM, such as a licence text next to the images."""
    try:
        pydicom.dcmread(path, stop_before_pixels=True, specific_tags=["SOPInstanceUID"])
    except pydicom.errors.InvalidDicomError:
        return "SOPInstanceUID" in pydicom.dcmread(path, stop_before_pixels=True, force=True)
    return True


def deidentify_series(source, write, cancelled=lambda: False):
    """Pass every image of the folder to write(name, content) and return its SeriesIdentity.

    Neutral names keep the alphabetical order of the originals, which readers fall back on.
    """
    identity, series = SeriesIdentity(), set()
    for path in sorted(entry for entry in Path(source).iterdir() if entry.is_file()):
        if cancelled():
            break
        try:
            if not is_image(path):
                continue
            uid, series_uid, content = deidentified_copy(path, identity)
        except DeidentificationError:
            raise
        except Exception:  # A parser message can quote the file.
            raise DeidentificationError("One file of this series is not a readable DICOM image.") from None
        if uid in identity.files:
            raise DeidentificationError("Two images of this series have the same SOP Instance UID.")
        identity.files[uid] = path
        series.add(series_uid)
        write(f"{len(identity.files):06d}.dcm", content)
    if not cancelled() and len(series) != 1:
        raise DeidentificationError(f"One image series was expected and {len(series)} were found.")
    return identity
