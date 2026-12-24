"""Resolve only declared sources. Keep unavailable inputs distinct from masks."""
from collections import defaultdict
from pathlib import Path
from result_manifest import sha256_file

import numpy as np
from pydicom.uid import RTStructureSetStorage

from rtstruct_roundtrip import read_rtstruct, source_plane_geometry

from .contours import ROUNDING_MM, plane_pixels, rasterize
from .models import model_for

DECLARATIONS = ("outside_field_of_view", "anatomically_absent", "not_supported", "failed")


def mask_status(mask):
    if mask is None or not mask.any():
        return "not_found"
    for axis in range(3):
        planes = np.moveaxis(mask, axis, 0)
        if planes[0].any() or planes[-1].any():
            return "truncated_at_field_edge"
    return "segmented"


def resolve_inputs(inputs, load, declarations):
    if not isinstance(declarations, dict) or declarations.keys() - inputs.keys():
        raise ValueError("declarations must map input names to statuses")
    masks, records = {}, {}
    for name, entry in inputs.items():
        if name in declarations:
            if declarations[name] not in DECLARATIONS:
                raise ValueError(f"invalid declaration for {name}")
            records[name] = {"status": declarations[name], "source": None}
            continue
        record = {"source": None, "status": "not_found"}
        for source in [entry["source"], *entry.get("alternatives", [])]:
            if isinstance(load, MaskLoader):
                source = load.current(source)
            mask = load(source)
            if mask is None:
                continue
            status = mask_status(mask)
            if status == "segmented" and isinstance(load, MaskLoader) and load.clipped:
                status = "truncated_at_field_edge"
            if record["source"] is None or status != "not_found":
                record = {"source": source, "status": status}
            if status != "not_found":
                masks[name] = mask
                break
        if record["source"] and isinstance(load, MaskLoader):
            record.update(load.provenance(record["source"]))
        records[name] = record
    return masks, records


def _required(ds, key):
    value = getattr(ds, key, None)
    if value is None or (isinstance(value, str) and not value):
        raise ValueError(f"missing {key}")
    return value


class ContourReferenceError(ValueError):
    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


class SuppliedContours:
    """Check references across the whole object, then rasterize named ROIs on demand."""

    def __init__(self, path, grid, affine):
        self.path = path
        ds = read_rtstruct(path)
        self.clipped = set()
        source = grid.slices[0]
        self.shape = grid.shape
        self.geometry = source_plane_geometry(grid.slices)
        self.step = np.linalg.norm(affine[:3, 2])
        if _required(ds, "SOPClassUID") != RTStructureSetStorage or _required(ds, "Modality") != "RTSTRUCT":
            raise ValueError("expected an RT Structure Set")
        frames = _required(ds, "ReferencedFrameOfReferenceSequence")
        if not frames or getattr(ds, "FrameOfReferenceUID", source.FrameOfReferenceUID) != source.FrameOfReferenceUID:
            raise ContourReferenceError("frame_mismatch", "empty ReferencedFrameOfReferenceSequence or foreign frame of reference")
        for frame in frames:
            if _required(frame, "FrameOfReferenceUID") != source.FrameOfReferenceUID:
                raise ContourReferenceError("frame_mismatch", "foreign frame of reference")
            series = [s for study in _required(frame, "RTReferencedStudySequence") for s in _required(study, "RTReferencedSeriesSequence")]
            if not series or any(_required(s, "SeriesInstanceUID") != source.SeriesInstanceUID for s in series):
                raise ContourReferenceError("series_mismatch", "empty RTReferencedStudySequence or RTReferencedSeriesSequence or foreign referenced series")
        # Check both series-level and individual contour references, including
        # ROIs the caller did not request. The study SOP is not an image.
        for element in ds.iterall():
            if element.keyword in ("ContourImageSequence", "ReferencedImageSequence", "SourceImageSequence"):
                if any(str(_required(image, "ReferencedSOPInstanceUID")) not in self.geometry for image in element.value):
                    raise ContourReferenceError("image_mismatch", "foreign source SOP Instance UID")
        self.names = {}
        self.contours = {}
        for roi in _required(ds, "StructureSetROISequence"):
            if _required(roi, "ReferencedFrameOfReferenceUID") != source.FrameOfReferenceUID:
                raise ContourReferenceError("frame_mismatch", "foreign ROI frame of reference")
            name, number = _required(roi, "ROIName"), _required(roi, "ROINumber")
            if name in self.names or number in self.names.values():
                raise ContourReferenceError("invalid_roi", "ambiguous supplied ROI")
            self.names[name] = number
        for roi in _required(ds, "ROIContourSequence"):
            number = _required(roi, "ReferencedROINumber")
            if number in self.contours:
                raise ContourReferenceError("invalid_roi", f"duplicate ReferencedROINumber {number}")
            self.contours[number] = getattr(roi, "ContourSequence", [])

    def load(self, name):
        if name not in self.names:
            return None
        contours = self.contours.get(self.names[name])
        if not contours:
            raise ValueError(f"{name}: no contours (missing or empty ContourSequence)")
        polygons = defaultdict(list)
        xor = set()
        for contour in contours:
            kind = _required(contour, "ContourGeometricType")
            if kind not in ("CLOSED_PLANAR", "CLOSEDPLANAR_XOR"):
                raise ValueError(f"{name}: unsupported ContourGeometricType {kind}")
            images = _required(contour, "ContourImageSequence")
            if len(images) != 1:
                raise ValueError(f"{name}: expected one ContourImageSequence item")
            uid = str(_required(images[0], "ReferencedSOPInstanceUID"))
            k, origin, column, row, normal, dx, dy, gap = self.geometry[uid]
            points = np.asarray(_required(contour, "ContourData"), dtype=float).reshape(-1, 3)
            if (not len(points) or len(points) != _required(contour, "NumberOfContourPoints")
                    or not np.isfinite(points).all()):
                raise ValueError(f"{name}: invalid ContourData or NumberOfContourPoints")
            delta = points - origin
            if np.max(np.abs(delta @ normal)) > max(ROUNDING_MM, .05 * min(self.step, gap)):
                raise ValueError("contour off referenced plane")
            basis = np.stack([column * dx, row * dy])
            xy = plane_pixels(delta, basis, np.linalg.pinv(basis))
            if not np.isfinite(xy).all() or np.abs(xy).max() > np.iinfo(np.int32).max:
                raise ValueError("invalid contour coordinates")
            if (xy < -.5).any() or (xy > np.asarray(self.shape[:2]) - .5).any():
                self.clipped.add(name)
            polygons[k, dx, dy].append(xy)
            if kind == "CLOSEDPLANAR_XOR":
                xor.add(k)
        mask = np.zeros(self.shape, dtype=bool, order="F")
        for (k, dx, dy), pieces in polygons.items():
            try:
                rasterize(mask[:, :, k], pieces, k in xor, (dx, dy))
            except ValueError as exc:
                raise ValueError(f"{name}: slice {k}: {exc}") from exc
        return mask


class MaskLoader:
    def __init__(self, mapping, directory, model, grid, affine, supplied=None, models=None):
        if not isinstance(mapping, dict) or any(not isinstance(rois, dict)
                or any(not isinstance(path, str) for path in rois.values()) for rois in mapping.values()):
            raise ValueError("expected task to ROI to NIfTI path mapping")
        self.mapping = mapping
        self.directory = directory
        self.model = model
        self.grid = grid
        self.affine = affine
        self.supplied = supplied
        self.models = models or {}
        self.failed_input = None
        self.hashes = {}
        self.unchecked = {directory / path for rois in mapping.values() for path in rois.values()}
        for path in sorted(self.unchecked):
            if not path.resolve().is_relative_to(directory.resolve()):
                raise ValueError("mask outside mask directory")
            if not path.is_file():
                raise ValueError(f"missing mask file: {path}")

    def current(self, source):
        """Name the model that supplies a source. The portal's plan already does; a plan made without a job cannot."""
        if source["kind"] != "model":
            return source
        drawn = {task for task, rois in self.mapping.items() if source["roi"] in rois}
        drawn |= {task for task, model in self.models.items() if source["roi"] in model.names}
        return dict(source, task=model_for(source, drawn))

    def _check_values(self, path, image):
        data = np.asanyarray(image.dataobj)
        if not np.isfinite(data).all():
            raise ValueError(f"non-finite mask values: {path}")
        self.unchecked.discard(path)
        return data

    def check_remaining(self):
        """Validate mapped files skipped by declarations or source selection."""
        import nibabel as nib
        for path in sorted(self.unchecked):
            self._check_values(path, nib.load(path))

    def provenance(self, source):
        if source["kind"] == "supplied_rtstruct":
            kind, path = "supplied_rtstruct", self.supplied.path
        else:
            task = source["task"]
            filename = self.mapping.get(task, {}).get(source["roi"])
            if filename is None:
                kind, path = "model_rtstruct", self.models[task].path
            else:
                kind, path = "nifti_mask", self.directory / filename
        if path not in self.hashes:
            self.hashes[path] = sha256_file(path)
        return {"source_kind": kind, "sha256": self.hashes[path]}

    def __call__(self, source):
        try:
            return self._load(source)
        except Exception:
            if source["kind"] == "supplied_rtstruct":
                self.failed_input = ("supplied_rtstruct", "supplied")
            elif source["task"] in self.models:
                self.failed_input = ("model_rtstruct", source["task"])
            raise

    def _contour(self, reader, roi):
        if reader is None:
            return None
        mask = reader.load(roi)
        self.clipped = roi in reader.clipped
        return mask

    def _load(self, source):
        self.clipped = False
        if source["kind"] == "supplied_rtstruct":
            return self._contour(self.supplied, source["roi"])
        filename = self.mapping.get(source["task"], {}).get(source["roi"])
        if filename is None:
            reader = self.models.get(source["task"])
            return self._contour(reader, source["roi"])
        path = self.directory / Path(filename)
        import nibabel as nib
        from orientation_contract import exact_orientation, restore_image
        image = nib.load(path)
        exact_orientation(image.shape, image.affine, self.model.shape, self.model.affine)
        restored, _ = restore_image(image, self.grid.shape, self.affine)
        return self._check_values(path, restored) > 0
