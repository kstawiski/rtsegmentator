#!/usr/bin/env python3
"""Install the desktop app's model environment for real and segment a small public CT with it.

For CI runners (.github/workflows/local-runtime.yml). The CT is TotalSegmentator's own test image. It is written as a
DICOM series with a synthetic identity, segmented by run_task.py and checked as an RTSTRUCT."""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
IMAGE = "https://raw.githubusercontent.com/wasserth/TotalSegmentator/v2.17.0/tests/reference_files/example_ct_sm.nii.gz"
FAKE_CARD = "NVIDIA GeForce {name}, 12288, 591.86, GPU-00000000-0000-0000-0000-000000000000, {compute}"


def write_series(nifti, folder):
    import nibabel as nib
    import numpy as np
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
    image = nib.as_closest_canonical(nib.load(nifti))
    pixels = np.rint(image.get_fdata()).clip(-32768, 32767).astype(np.int16)[::-1, ::-1]     # to left, posterior, superior
    spacing = image.affine[:3, :3]
    assert np.allclose(spacing, np.diag(np.diag(spacing)), atol=1e-3), "the test image is oblique"
    dx, dy, dz = (float(value) for value in np.diag(spacing))
    corner = image.affine @ [pixels.shape[0] - 1, pixels.shape[1] - 1, 0, 1]
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    folder.mkdir(parents=True)
    for k in range(pixels.shape[2]):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = CTImageStorage, generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        path = folder / f"slice-{k:03d}.dcm"
        ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, frame
        ds.Modality, ds.PatientName, ds.PatientID = "CT", "SYNTHETIC^TEST", "SYNTHETIC"
        ds.StudyDate, ds.StudyTime, ds.StudyID = "20000101", "120000", "SYNTHETIC"
        ds.SeriesNumber, ds.InstanceNumber, ds.SeriesDescription = 1, k + 1, "Public test image"
        ds.SpecificCharacterSet = "ISO_IR 100"
        ds.Rows, ds.Columns = pixels.shape[1], pixels.shape[0]
        ds.ImagePositionPatient = [f"{-corner[0]:.4f}", f"{-corner[1]:.4f}", f"{corner[2] + k * dz:.4f}"]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing, ds.SliceThickness = [f"{dy:.5f}", f"{dx:.5f}"], f"{dz:.5f}"
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit, ds.PixelRepresentation, ds.RescaleIntercept, ds.RescaleSlope = 15, 1, 0, 1
        ds.PixelData = pixels[:, :, k].T.tobytes()
        ds.save_as(path, enforce_file_format=True)
    print(f"{pixels.shape} voxels of {dx:.2f} x {dy:.2f} x {dz:.2f} mm")


def read_result(path):
    import pydicom
    ds = pydicom.dcmread(path)
    contours = {roi.ReferencedROINumber: len(getattr(roi, "ContourSequence", [])) for roi in ds.ROIContourSequence}
    print(json.dumps({roi.ROIName: contours.get(roi.ROINumber, 0) for roi in ds.StructureSetROISequence}))


def note(text):
    print(text, flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
            stream.write(text + "\n\n")


def follow(runtime, cancel_at=None):
    """Wait for the installation and print its progress. Returns the final status and the seconds."""
    started, last = time.monotonic(), None
    while (status := runtime.status())["state"] == "installing":
        if status["detail"] != last and (last is None or status["detail"].split()[0] != last.split()[0]
                                         or int(time.monotonic() - started) % 15 == 0):
            print(f"{time.monotonic() - started:6.0f} s {status['progress']:3d} % {status['detail']}", flush=True)
            last = status["detail"]
        if cancel_at is not None and status["progress"] >= cancel_at:
            asked = time.monotonic()
            runtime.cancel()
            while runtime.status()["state"] == "installing":
                time.sleep(0.1)
            note(f"Cancelled at {cancel_at} %, stopped after {time.monotonic() - asked:.1f} s: {runtime.status()['detail']}")
            break
        time.sleep(0.5)
    return runtime.status(), time.monotonic() - started


def outside(runtime):
    """Names in the user's folders where uv, Python, TotalSegmentator or matplotlib could leave something."""
    home = Path.home()
    folders = [home, home / ".local", home / ".local/bin", home / ".cache", home / ".config", home / "Library/Caches",
               home / "Library/Application Support", home / "AppData/Local", home / "AppData/Roaming"]
    names = {str(path) for folder in folders if folder.is_dir() for path in folder.iterdir()}
    if sys.platform == "win32":
        import winreg
        for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            try:
                with winreg.OpenKey(hive, r"Software\Python") as key:
                    names |= {f"registry {hive} {winreg.EnumKey(key, i)}" for i in range(winreg.QueryInfoKey(key)[0])}
            except OSError:
                pass
    return {name for name in names if not str(runtime.root).startswith(name)}


def segment(runtime, work, task):
    python, environment = str(runtime.python()), {**os.environ, **runtime.environment(), "RTSEG_APP_ROOT": str(ROOT)}
    job = work / f"job {task}"
    (job / "output").mkdir(parents=True)
    nifti = work / "example_ct.nii.gz"
    if not nifti.exists():
        with urllib.request.urlopen(IMAGE) as response:
            nifti.write_bytes(response.read())
    subprocess.run([python, __file__, "--write-series", str(nifti), str(job / "input")], env=environment, check=True)
    result = job / "output" / f"{task}_RTSTRUCT.dcm"
    started = time.monotonic()
    run = subprocess.run([python, str(ROOT / "run_task.py"), str(job), task], env=environment, stderr=subprocess.PIPE,
                         text=True, encoding="utf-8", errors="replace")
    print(run.stderr[-6000:], flush=True)
    way = "run_task.py"
    if run.returncode and sys.platform == "win32" and "fcntl" in run.stderr:
        # Until run_task.py works on Windows, its four steps for a TotalSegmentator task are called directly.
        way = "the direct steps (run_task.py needs POSIX)"
        model_input, prediction, labels = job / "input.nii.gz", job / "prediction.nii.gz", job / "labels.json"
        class_map = ("import json,sys; from totalsegmentator.map_to_binary import class_map; "
                     "open(sys.argv[2],'w').write(json.dumps({str(k): v for k, v in class_map[sys.argv[1]].items()}))")
        for command in (
                [python, "-c", class_map, task, labels],
                [python, ROOT / "dicom_series_to_nifti.py", job / "input", model_input],
                [Path(python).with_name("TotalSegmentator.exe"), "-i", model_input, "-o", prediction, "--task", task,
                 "--ml", "--device", environment["RTSEG_DEVICE"], "--nr_thr_saving", "1"],
                [python, ROOT / "keep_labels.py", prediction, labels],
                [python, ROOT / "convert_validate_rtstruct.py", "--prediction", prediction, "--model-input", model_input,
                 "--dicom", job / "input", "--output", result, "--labels", labels]):
            subprocess.run([str(part) for part in command], env=environment, check=True)
    elif run.returncode:
        raise SystemExit(f"run_task.py failed for {task}")
    seconds = time.monotonic() - started
    names = subprocess.run([python, __file__, "--read-result", str(result)], env=environment, check=True,
                           capture_output=True, text=True).stdout.strip()
    counts = json.loads(names)
    assert counts and any(counts.values()), "the RTSTRUCT has no contour"
    peak = ""
    if sys.platform != "win32":
        import resource
        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * (1 if sys.platform == "darwin" else 1024) / 1e9
        peak = f", largest process {peak:.1f} GB"
    note(f"`{task}` through {way} on `{environment['RTSEG_DEVICE']}`: validated RTSTRUCT in {seconds:.0f} s"
         f" with the weight download{peak}. Contours per structure: {names}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--task", action="append", default=[])
    parser.add_argument("--cancel-at", type=int, help="cancel once at this progress, then continue")
    parser.add_argument("--expect-failure", help="the installation must fail with this text")
    parser.add_argument("--fake-card", choices=("cu128", "cu126"), help="pretend that this computer has an NVIDIA card")
    parser.add_argument("--emulated", action="store_true", help="try the x64 packages on a Windows computer with ARM")
    parser.add_argument("--remove", action="store_true")
    parser.add_argument("--write-series", nargs=2, type=Path)
    parser.add_argument("--read-result", type=Path)
    options = parser.parse_args()
    if options.write_series:
        return write_series(*options.write_series)
    if options.read_result:
        return read_result(options.read_result)

    import local_runtime
    if options.fake_card:
        name, compute = {"cu128": ("RTX 5070", "12.0"), "cu126": ("GTX 1080 Ti", "6.1")}[options.fake_card]
        local_runtime.nvidia_programs = lambda: ["nvidia-smi"]
        original = local_runtime.output_of
        local_runtime.output_of = lambda command, *rest: (FAKE_CARD.format(name=name, compute=compute)
                                                          if command[0] == "nvidia-smi" else original(command, *rest))
    root = options.root.expanduser()
    runtime = local_runtime.LocalRuntime(root, ROOT)
    started = time.monotonic()
    hardware = runtime.hardware()
    note(f"### {sys.platform}, `{options.device or 'default'}`\n`{json.dumps(hardware)}` in {time.monotonic() - started:.1f} s")
    if options.emulated:
        assert not hardware["installable"]
        runtime._hardware.update(installable=True)
    before = outside(runtime)
    print(runtime.status())
    if runtime.python() is None:
        runtime.install(options.device)
        if options.cancel_at is not None:
            status, _ = follow(runtime, options.cancel_at)
            assert status["state"] == "absent" and runtime.python() is None, status
            assert not list((root / "env").glob("*")), "a half-installed environment is left"
            runtime.install(options.device)
        status, seconds = follow(runtime)
        print((root / "install.log").read_text(encoding="utf-8")[-6000:])
        if options.expect_failure:
            assert status["state"] == "failed" and options.expect_failure in status["error"], status
            assert not list((root / "env").glob("*")), "a half-installed environment is left"
            return note(f"Failed as it should after {seconds:.0f} s: {status['error']}")
        assert status["state"] == "ready", status
        size = subprocess.run([str(runtime.python()), "-c", "import sys; print(sys.version)"], capture_output=True, text=True)
        note(f"Installed in {seconds:.0f} s, {status['size_bytes'] / 1e9:.2f} GB on disk, device `{status['device']}`. "
             f"{status['detail']} Python {size.stdout.split()[0]}.")
    work = root.parent / "check"
    work.mkdir(exist_ok=True)
    for task in options.task:
        segment(runtime, work, task)
    settings = json.loads((root / "totalsegmentator" / "config.json").read_text(encoding="utf-8"))
    assert settings["send_usage_stats"] is False and settings["prediction_counter"] >= len(options.task), settings
    left = sorted(name for name in outside(runtime) - before if not name.startswith(str(work.parent)))
    note(f"New names in the user's own folders: {left or 'none'}")
    if options.remove:
        started = time.monotonic()
        runtime.remove()
        assert runtime.status()["state"] == "absent" and not list(root.iterdir()), list(root.iterdir())
        note(f"Removed completely in {time.monotonic() - started:.0f} s.")


if __name__ == "__main__":
    main()
