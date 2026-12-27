"""Run the official FastSurferVINN three-view segmentation pipeline."""
import argparse
import os
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

p = argparse.ArgumentParser()
p.add_argument("--input", required=True)
p.add_argument("--output", required=True)
p.add_argument("--source", required=True)
p.add_argument("--runtime", required=True)
p.add_argument("--overlay", required=True)
p.add_argument("--work", required=True)
a = p.parse_args()

source, runtime, overlay, work = map(Path, (a.source, a.runtime, a.overlay, a.work))
subjects = work / "subjects"
env = os.environ.copy()
env["PYTHONPATH"] = os.pathsep.join((str(overlay), str(source), env.get("PYTHONPATH", "")))


def segment(image, subject):
    command = [
        str(runtime / "bin/python"), str(source / "FastSurferCNN/run_prediction.py"),
        "--t1", str(image), "--sd", str(subjects), "--sid", subject,
        "--device", "cuda", "--viewagg_device", "cuda", "--batch_size", "8",
        # The publisher makes the image isotropic at its smallest voxel size, and 1 mm above 0.95 mm. "any" gave the
        # three view models the thick slices of a clinical series as they are. "fov" keeps the whole image; at 1 mm
        # the default "auto" keeps only its middle 256 mm.
        "--orientation", "native", "--vox_size", "min", "--image_size", "fov", "--threads", "8",
        "--ckpt_ax", str(source / "checkpoints/aparc_vinn_axial_v2.0.0.pkl"),
        "--ckpt_cor", str(source / "checkpoints/aparc_vinn_coronal_v2.0.0.pkl"),
        "--ckpt_sag", str(source / "checkpoints/aparc_vinn_sagittal_v2.0.0.pkl"),
    ]
    subprocess.run(command, env=env, cwd=source, check=True)
    prediction = subjects / subject / "mri/aparc.DKTatlas+aseg.deep.mgz"
    if not prediction.is_file():
        raise SystemExit(f"FastSurfer did not create {prediction}")
    return nib.load(prediction)


def brain_box(labels, reference):
    """First and last voxel of the largest connected group of labels, in voxels of the reference image."""
    groups, count = ndimage.label(np.asarray(labels.dataobj) > 0)
    if not count:
        raise SystemExit("FastSurfer found no brain in the middle 256 mm of this image. Use a series of the head.")
    # A false label in the neck must not move the window.
    box = ndimage.find_objects(groups)[np.bincount(groups.ravel())[1:].argmax()]
    corners = [[(axis.start, axis.stop - 1)[i] for axis, i in zip(box, corner)] for corner in np.ndindex(2, 2, 2)]
    corners = nib.affines.apply_affine(np.linalg.inv(reference.affine) @ labels.affine, corners)
    return corners.min(0), corners.max(0)


# The deep layers of each view model see only the first 256 mm of their plane (interpol1 in networks.py, crop position
# "top_left"). A longer image is cut to a window of 256 mm, first in its middle. If the brain comes closer than 20 mm
# to a cut, the window moves to the middle of the brain and the model runs again.
original = nib.load(a.input)
spacing, shape = np.array(original.header.get_zooms()[:3]), np.array(original.shape[:3])
size = np.minimum(shape, (256 / spacing + 0.001).astype(int))
start = (shape - size) // 2
for run in range(1, 6):
    if (size == shape).all():
        image = segment(a.input, "case")
        break
    print(f"The image is longer than 256 mm. Run {run} uses the voxels from {start} to {start + size - 1}.", flush=True)
    window = work / f"window{run}.nii.gz"
    window.parent.mkdir(parents=True, exist_ok=True)
    nib.save(original.slicer[tuple(slice(i, i + n) for i, n in zip(start, size))], window)
    image = segment(window, f"case{run}")
    first, last = brain_box(image, original)
    room_before = np.where(start > 0, (first - start) * spacing, np.inf)
    room_after = np.where(start + size < shape, (start + size - 1 - last) * spacing, np.inf)
    centred = np.clip(np.round((first + last + 1 - size) / 2).astype(int), 0, shape - size)
    room = min(room_before.min(), room_after.min())
    if room >= 20 or (centred == start).all():
        break
    start = centred
if (size < shape).any() and room < min(image.header.get_zooms()[:3]):  # The labels reach a cut.
    raise SystemExit("FastSurfer could not find a window of 256 mm that holds the whole brain.")
# SimpleITK does not ship MGZ ImageIO in the portal environment. Nibabel
# preserves FastSurfer's affine and discrete values while writing portable NIfTI.
nib.save(nib.Nifti1Image(image.get_fdata(dtype="float32"), image.affine), a.output)
