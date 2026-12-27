#!/usr/bin/env python3
"""Record strict post-fix RTSTRUCT geometry and identity evidence."""
import argparse, hashlib, json
from pathlib import Path

import cv2
import numpy as np
import pydicom

from rtstruct_geometry import SMALL_STRUCTURE_ML, contour_centre, exchanged_sides, single_plane_step

p=argparse.ArgumentParser()
p.add_argument("--task",required=True); p.add_argument("--dicom",required=True)
p.add_argument("--rtstruct",required=True); p.add_argument("--output",required=True)
a=p.parse_args(); source=Path(a.dicom); result=Path(a.rtstruct)

images={}; positions=[]
for f in source.iterdir():
    try:
        ds=pydicom.dcmread(f,stop_before_pixels=True)
        uid=str(ds.SOPInstanceUID); images[uid]=f
        if hasattr(ds,"ImagePositionPatient"):
            positions.append([float(x) for x in ds.ImagePositionPatient]); axes=np.asarray(ds.ImageOrientationPatient,float)
            row_mm,column_mm=map(float,ds.PixelSpacing); alone=single_plane_step(ds)
    except Exception: pass
if not images or not positions: raise SystemExit("source DICOM geometry is unavailable")
ds=pydicom.dcmread(result)
expected=f"RTSEG: {a.task}"[:64]
if str(getattr(ds,"StructureSetLabel","")) != a.task[:16]: raise SystemExit("wrong StructureSetLabel")
if str(getattr(ds,"StructureSetName","")) != expected: raise SystemExit("wrong StructureSetName")
if str(getattr(ds,"SeriesDescription","")) != expected: raise SystemExit("wrong SeriesDescription")

origins=np.asarray(positions)
heights=origins@np.cross(axes[:3],axes[3:])
planes=len(np.unique(heights.round(2)))
# The distance that acquired_grid gives the exporter.
slice_mm=np.linalg.norm(origins[heights.argmax()]-origins[heights.argmin()])/(planes-1) if planes>1 else alone or np.inf
names={int(roi.ROINumber):str(roi.ROIName) for roi in getattr(ds,"StructureSetROISequence",[])}


def count_voxels(planes):
    """Voxels in and on the contours, filled on the pixels of each image as the round-trip check of the exporter does."""
    grid=np.stack([axes[:3]/column_mm,axes[3:]/row_mm],1); count=0
    for pieces in planes.values():
        pixels=[np.rint((piece-pieces[0][0])@grid).astype(np.int32) for piece in pieces]
        low=np.concatenate(pixels).min(0); size=np.concatenate(pixels).max(0)-low+1
        count+=cv2.fillPoly(np.zeros(size[::-1],np.uint8),[piece-low for piece in pixels],1).sum()
    return int(count)


refs=set(); points=[]; centres={}
for roi in getattr(ds,"ROIContourSequence",[]):
    first=len(points); filled={}
    for contour in getattr(roi,"ContourSequence",[]):
        values=np.asarray(contour.ContourData,dtype=float).reshape(-1,3); points.append(values)
        used=[str(image.ReferencedSOPInstanceUID) for image in getattr(contour,"ContourImageSequence",[])]
        refs.update(used); filled.setdefault(tuple(used),[]).append(values)
    pieces=points[first:]
    volume=count_voxels(filled)*row_mm*column_mm*slice_mm/1000
    # A false speck can lie anywhere, so it says nothing about the sides.
    if pieces and volume>=SMALL_STRUCTURE_ML:
        centres[names[int(roi.ReferencedROINumber)]]=contour_centre(pieces)
if not points or not refs or not refs.issubset(images): raise SystemExit("empty or foreign contour references")
points=np.concatenate(points)
# A generous patient-space envelope catches axis/sign catastrophes without
# assuming anatomy or requiring contours to touch the DICOM volume boundary.
lo=origins.min(0)-1000; hi=origins.max(0)+1000
if np.any(points.min(0)<lo) or np.any(points.max(0)>hi): raise SystemExit("contours lie outside source patient-space envelope")
exchanged,pairs=exchanged_sides(centres)
if exchanged: raise SystemExit("left and right are exchanged: "+", ".join(" and ".join(pair) for pair in exchanged))
payload={"task":a.task,"result":"passed","orientation_fix":"direct_column_row_slice_mapping",
         "structure_set_label":str(ds.StructureSetLabel),"structure_set_name":str(ds.StructureSetName),
         "series_description":str(ds.SeriesDescription),"rois":len(getattr(ds,"StructureSetROISequence",[])),
         "side_pairs_checked":pairs,"referenced_images":len(refs),"contour_min_lps":points.min(0).tolist(),
         "contour_max_lps":points.max(0).tolist(),"source_origin_min_lps":origins.min(0).tolist(),
         "source_origin_max_lps":origins.max(0).tolist(),"artifact_bytes":result.stat().st_size,
         "artifact_sha256":hashlib.sha256(result.read_bytes()).hexdigest()}
target=Path(a.output); target.parent.mkdir(parents=True,exist_ok=True)
target.write_text(json.dumps(payload,indent=2)+"\n"); print(json.dumps(payload))
