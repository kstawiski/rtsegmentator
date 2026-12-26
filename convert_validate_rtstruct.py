#!/usr/bin/env python3
import argparse, hashlib, json, os, sys
from pathlib import Path
import nibabel as nib
import numpy as np
import pydicom
from pydicom.uid import RTStructureSetStorage
from rtstruct_geometry import add_roi, slice_geometry, create_rtstruct, contour_centre, report_doubts, report_omissions, dicom_grid, unique_roi_names, validate_reference_identity, validate_roi_completeness, staged_rtstruct
from orientation_contract import exact_orientation, restore_image, write_export_record, sidecar_path
from rtstruct_roundtrip import CroppedMask, has_coordinates, label_boxes, read_rtstruct, source_plane_geometry, validate_roi_roundtrip, validate_rtstruct_extent
from task_progress import Progress


def deterministic_color(name: str) -> list[int]:
    """Return a stable, visible RGB color without relying on global RNG state."""
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    return [64 + value % 192 for value in digest[:3]]

def main():
    p=argparse.ArgumentParser(); p.add_argument("--prediction",required=True); p.add_argument("--model-input",required=True)
    p.add_argument("--dicom",required=True); p.add_argument("--output",required=True); p.add_argument("--labels",required=True)
    a=p.parse_args()
    Path(a.output).unlink(missing_ok=True)
    sidecar_path(a.output).unlink(missing_ok=True)
    pred=nib.load(a.prediction); inp=nib.load(a.model_input)
    exact_orientation(pred.shape, pred.affine, inp.shape, inp.affine)
    shape, affine, _ = dicom_grid(a.dicom, inp)
    inp, _ = restore_image(inp, shape, affine)
    pred, inverse = restore_image(pred, shape, affine)
    data=np.rint(np.asanyarray(pred.dataobj))
    limits=np.iinfo(np.int16)
    # A comparison with NaN is false.
    if not (data.min() >= limits.min and data.max() <= limits.max):
        raise SystemExit("prediction labels must be finite 16-bit integers")
    data=data.astype(np.int16)
    raw=json.loads(Path(a.labels).read_text(),object_pairs_hook=list)
    items=[(int(k),v) for k,v in raw if int(k)>0]
    if len(dict(items)) != len(items): raise SystemExit("two keys of the label map mean the same label")
    labels=dict(zip((k for k,_ in items),unique_roi_names(v for _,v in items)))
    boxes = label_boxes(data)
    # Preserve NumPy scalar formatting in the original unmapped-label error.
    present = {data.dtype.type(label) for label in boxes}
    if data.min() < 0:
        present.update(np.unique(data[data < 0]))
    unknown=present-set(labels)
    if unknown: raise SystemExit(f"unmapped prediction labels: {sorted(unknown)}")
    omitted = [{"name": name, "voxels": 0, "reason": "empty input label"}
               for label, name in labels.items() if label not in present]
    if not present:
        report_omissions(a.output, omitted)
        raise SystemExit("empty prediction: no RTSTRUCT created")
    # Restore [DICOM column, DICOM row, acquired slice] array indices. The
    # shared writer transposes each plane for OpenCV without reversing rows.
    rtstruct = create_rtstruct(a.dicom, inp)
    plane_geometry = [slice_geometry(ds) for ds in rtstruct.series_data]
    expected_bounds = {}
    expected_boxes = {}
    written = {}
    progress = Progress()
    progress.emit("rtstruct_contours", 0, len(present))
    done = 0
    for class_idx, class_name in labels.items():
        if class_idx not in present:
            continue
        box = boxes[class_idx]
        offset = tuple(s.start for s in box)
        binary = data[box] == class_idx
        bounds = []
        if not add_roi(rtstruct, binary, class_name, deterministic_color(class_name), offset=offset, bounds_out=bounds, simple_contours=True,
                       plane_geometry=plane_geometry):
            omitted.append({"name": class_name, "voxels": int(binary.sum()),
                            "reason": "no contour returned for nonempty mask"})
            del binary
            continue
        expected_bounds[class_name] = bounds
        expected_boxes[class_name] = (class_idx, box)
        written[class_name] = int(np.count_nonzero(binary)), box[2]
        del binary
        done += 1
        progress.emit("rtstruct_contours", done, len(present))
    report_omissions(a.output, omitted)
    if not expected_boxes:
        raise SystemExit("no contourable structures: no RTSTRUCT created")
    progress.emit("rtstruct_writing")
    try:
        with staged_rtstruct(a.output) as partial:
            rtstruct.save(str(partial))
            progress.emit("rtstruct_validation", 0, len(expected_boxes))
            ds=read_rtstruct(partial)
            if ds.SOPClassUID != RTStructureSetStorage or ds.Modality != "RTSTRUCT": raise SystemExit("output is not DICOM RT Structure Set Storage")
            rois=getattr(ds,"StructureSetROISequence",[]); contours=getattr(ds,"ROIContourSequence",[])
            if not rois or not contours: raise SystemExit("RTSTRUCT contains no ROIs/contours")
            validate_reference_identity(ds, rtstruct.series_data)
            validate_roi_completeness(rois, contours, {labels[int(label)] for label in present})
            source=set()
            for f in Path(a.dicom).iterdir():
                try: source.add(str(pydicom.dcmread(f,stop_before_pixels=True,specific_tags=["SOPInstanceUID"]).SOPInstanceUID))
                except Exception: pass
            refs=set()
            for roi in contours:
                for c in getattr(roi,"ContourSequence",[]):
                    for im in getattr(c,"ContourImageSequence",[]): refs.add(str(im.ReferencedSOPInstanceUID))
            if not refs or not refs.issubset(source): raise SystemExit("RTSTRUCT references missing or foreign source images")
            validate_rtstruct_extent(ds, rtstruct.series_data)
            roi_names={int(roi.ROINumber):str(roi.ROIName) for roi in rois}
            # Compare each contour's physical LPS extent with the source-grid label
            # extent. This catches LR/AP/SI reflection and permutation errors that can
            # remain inside a broad patient-space envelope.
            spacing=np.asarray(inp.header.get_zooms()[:3],dtype=float)
            tolerance=max(2.1,float(spacing.max())*2.1)
            source_geometry = source_plane_geometry(rtstruct.series_data)
            max_delta=0.0; roundtrip={}; centres={}
            for done, roi in enumerate(contours, 1):
                name=roi_names[int(roi.ReferencedROINumber)]
                pieces=[np.asarray(c.ContourData,dtype=float).reshape(-1,3)
                        for c in getattr(roi,"ContourSequence",[]) if has_coordinates(getattr(c,"ContourData",None))]
                if not pieces or name not in expected_bounds: raise SystemExit(f"missing contour geometry for {name}")
                points=np.concatenate(pieces); centres[name]=contour_centre(pieces); expected_min,expected_max=expected_bounds[name]
                delta=float(np.max(np.maximum(np.abs(points.min(0)-expected_min),
                                              np.abs(points.max(0)-expected_max))))
                max_delta=max(max_delta,delta)
                if delta>tolerance:
                    raise SystemExit(f"RTSTRUCT geometry mismatch for {name}: {delta:.3f} mm > {tolerance:.3f} mm")
                try:
                    class_idx, box = expected_boxes[name]
                    expected = CroppedMask(data[box] == class_idx, tuple(s.start for s in box), data.shape)
                    roundtrip[name]=validate_roi_roundtrip(roi,pred,expected,
                                                          source_geometry=source_geometry)
                except ValueError as exc:
                    raise SystemExit(f"RTSTRUCT physical round-trip mismatch for {name}: {exc}") from exc
                del expected
                progress.emit("rtstruct_validation", done, len(contours))
            progress.emit("export")
            write_export_record(a.output, a.model_input, inverse)
            summary = json.dumps({"valid":True,"rois":len(rois),"contour_sets":len(contours),
                "referenced_images":len(refs),"geometry_bbox_max_delta_mm":round(max_delta,4),
                "geometry_tolerance_mm":round(tolerance,4),"physical_roundtrip":roundtrip,
                "omitted_rois":omitted,"bytes":partial.stat().st_size})
            os.replace(partial, a.output)
            report_doubts(a.output, written, centres, inp.affine, data.shape[2])
            print(summary)
    except (Exception, SystemExit):
        Path(a.output).unlink(missing_ok=True)
        sidecar_path(a.output).unlink(missing_ok=True)
        raise

if __name__=="__main__": main()
