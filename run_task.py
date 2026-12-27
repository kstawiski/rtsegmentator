# Restart held MRI dispatch before importing conversion/export dependencies.
# os and sys are frozen/builtin modules on the supported CPython runtimes.
import os
import sys
if len(sys.argv) > 2 and sys.argv[2] in {
        'nci_monai_prostate_lesion_bpmri', 'umambamtl_cspca_bpmri'}:
    if not (sys.flags.ignore_environment and sys.flags.no_user_site
            and sys.dont_write_bytecode and sys.pycache_prefix):
        cache = os.path.join(os.path.abspath(sys.argv[1]), '.held-pycache-' + os.urandom(16).hex())
        os.mkdir(cache, 0o700)
        os.execv(sys.executable, [sys.executable, '-E', '-s', '-B', '-X',
                                 'pycache_prefix=' + cache, *sys.argv])
    if (sys.flags.optimize or sys.flags.isolated or getattr(sys.flags, 'safe_path', 0)
            or sys._xoptions != {'pycache_prefix': sys.pycache_prefix}
            or not os.path.isdir(sys.pycache_prefix) or os.path.islink(sys.pycache_prefix)
            or os.stat(sys.pycache_prefix).st_uid != os.getuid()
            or os.stat(sys.pycache_prefix).st_mode & 0o077 or any(os.scandir(sys.pycache_prefix))):
        raise SystemExit('Held MRI requires an empty private bytecode cache at startup')

import re
import atexit
import logging
import tempfile
import os
import json
import signal
import shutil
import subprocess
import sys
from pathlib import Path

if len(sys.argv) > 2 and sys.argv[2] in {
        'nci_monai_prostate_lesion_bpmri', 'umambamtl_cspca_bpmri'}:
    from held_mri_runtime import check_python_policy
    check_python_policy()
    if Path(sys.pycache_prefix).parent == Path(sys.argv[1]).absolute() and Path(sys.pycache_prefix).name.startswith('.held-pycache-'):
        atexit.register(shutil.rmtree, sys.pycache_prefix, ignore_errors=True)

import pydicom
from nv_segment_logic import MODES as NV_SEGMENT_MODES
import lnctvseg_bundle
from cads_variants import TASK_IDS as CADS_RESEARCH_IDS
from prostate_models import TASKS as PROSTATE_TASKS, run_task as run_prostate_task
from gtrc_models import TASKS as GTRC_TASKS, run_task as run_gtrc_task
from structure_labels import spec_labels, repo_label_path, INLINE_LABELS, sct_matched_name, sct_output_name
from monai_bundle import compatible_config, bundle_command, center_crop_bounds
from task_progress import Progress, command_stage
from platform_support import WINDOWS, replace_file, stop_group
from ct_padding import CT_PADDING_TASKS, CT_AIR_HU, acquired_ct_model_input
progress = Progress()

job=Path(sys.argv[1]); task=sys.argv[2]
if not re.fullmatch(r"[A-Za-z0-9_]+",task): raise SystemExit("Invalid task")
output=job/"output"/f"{task}_RTSTRUCT.dcm"
HELD_MRI_AUDIT = sys.argv[3:] == ['--held-mri-acceptance-audit']
if HELD_MRI_AUDIT and task not in {'nci_monai_prostate_lesion_bpmri', 'umambamtl_cspca_bpmri'}:
    raise SystemExit('Held MRI acceptance audit accepts only NCI and U-MambaMTL')
NODAL_AUDIT = '--nodal-acceptance-audit' in sys.argv[3:]
if NODAL_AUDIT and task not in {lnctvseg_bundle.TASK, 'hnlnl_2d3d'}:
    raise SystemExit('Nodal acceptance audit accepts only LNCTVSeg and HNLNL')
CADS_RESEARCH_AUDIT = sys.argv[3:] == ['--cads-research-acceptance-audit']
if CADS_RESEARCH_AUDIT and task not in CADS_RESEARCH_IDS:
    raise SystemExit('CADS research acceptance audit accepts only the nine CADS research tasks')
child = None
APP_ROOT = Path(os.environ.get("RTSEG_APP_ROOT", Path(__file__).resolve().parent))
MODEL_ROOT = Path(os.environ.get("RTSEG_MODEL_ROOT", "/models")).absolute()  # Links to it lie in other folders.
RUNTIME_ROOT = Path(os.environ.get("RTSEG_RUNTIME_ROOT", MODEL_ROOT))
_venv_totalsegmentator = Path(sys.executable).parent / ("TotalSegmentator.exe" if WINDOWS else "TotalSegmentator")
TOTAL_SEGMENTATOR = ([sys.executable, str(APP_ROOT / "run_totalsegmentator.py")] if _venv_totalsegmentator.is_file()
                     else [shutil.which("TotalSegmentator") or str(_venv_totalsegmentator)])
DEVICE = os.environ.get("RTSEG_DEVICE") or "gpu"  # Used by the TotalSegmentator tasks.
if DEVICE not in {"gpu", "mps", "cpu"}: raise SystemExit("RTSEG_DEVICE must be gpu, mps or cpu")
logger = logging.getLogger(__name__)
_owned_scratch = []


def cleanup_scratch():
    for path in _owned_scratch:
        shutil.rmtree(path, ignore_errors=True)
    _owned_scratch.clear()


def short_job_temp():
    if WINDOWS:
        # Stopping a task there kills this process before it can clean up. In the job's work folder the rest is
        # removed by the next attempt or with the job.
        path = job.absolute() / "external" / task / "tmp"
        path.mkdir(parents=True, exist_ok=True)
        _owned_scratch.append(path)
        return path
    # Leave room for multiprocessing's pymp-*/listener-* Unix socket names.
    for base in dict.fromkeys([tempfile.gettempdir(), "/tmp", "/var/tmp"]):
        if len(os.fsencode(str(Path(base).absolute()))) + len("/rtseg-") + 8 > 60:
            continue
        try:
            path = Path(tempfile.mkdtemp(prefix="rtseg-", dir=base)).absolute()
        except OSError:
            continue
        _owned_scratch.append(path)
        return path
    raise RuntimeError("No writable system temporary directory with a short enough path for inference")


def scratch_directories():
    configured = os.environ.get("RTSEG_SCRATCH_ROOT")
    if not configured:
        path = short_job_temp()
        return path, path
    root = Path(configured).absolute()
    try:
        root.mkdir(parents=True, exist_ok=True)
        # Check real write access, including read-only mounts and ACLs.
        with tempfile.TemporaryFile(dir=root):
            pass
    except OSError:
        logger.warning("RTSEG_SCRATCH_ROOT is not writable; using a short per-job temporary directory")
        path = short_job_temp()
        return path, path
    if not WINDOWS and len(os.fsencode(str(root))) > 60:
        logger.warning("RTSEG_SCRATCH_ROOT exceeds 60 bytes; using a short per-job TMPDIR/TEMP/TMP")
        return root, short_job_temp()
    return root, root


atexit.register(cleanup_scratch)
SCRATCH_ROOT, TEMP_ROOT = scratch_directories()
NNUNET_V2_TASKS = json.loads((APP_ROOT / "catalog/nnunet-v2.json").read_text(encoding="utf-8"))
MULTITALENT_V1_TASKS = json.loads((APP_ROOT / "catalog/multitalent-v1.json").read_text(encoding="utf-8"))
NNUNET_V1_TASKS = json.loads((APP_ROOT / "catalog/nnunet-v1.json").read_text(encoding="utf-8"))
MONAI_BUNDLE_TASKS = json.loads((APP_ROOT / "catalog/monai-bundles.json").read_text(encoding="utf-8"))
CADS_OPEN_TASKS = json.loads((APP_ROOT / "catalog/cads-open.json").read_text(encoding="utf-8"))
CADS_RESEARCH_TASKS = json.loads((APP_ROOT / "catalog/cads-research.json").read_text(encoding="utf-8"))
UNIVERSAL_MODEL_TASKS = json.loads((APP_ROOT / "catalog/universal-model.json").read_text(encoding="utf-8"))
MRANNOTATOR_TASKS = json.loads((APP_ROOT / "catalog/mrannotator.json").read_text(encoding="utf-8"))
PYCAD_TASKS = json.loads((APP_ROOT / "catalog/pycad-model-zoo.json").read_text(encoding="utf-8"))
ANTSPYNET_TASKS = json.loads((APP_ROOT / "catalog/antspynet.json").read_text(encoding="utf-8"))
SCT_TASKS = json.loads((APP_ROOT / "catalog/sct.json").read_text(encoding="utf-8"))
GOUHFI_TASKS = json.loads((APP_ROOT / "catalog/gouhfi.json").read_text(encoding="utf-8"))
FASTSURFER_TASKS = json.loads((APP_ROOT / "catalog/fastsurfer.json").read_text(encoding="utf-8"))
CERR_TASKS = json.loads((APP_ROOT / "catalog/cerr.json").read_text(encoding="utf-8"))

def run(cmd, env=None, cwd=None):
    global child
    env = os.environ.copy() if env is None else env.copy()
    for name in ("TMPDIR", "TEMP", "TMP"):
        env[name] = str(TEMP_ROOT)
    stage = command_stage(cmd)
    progress.emit(stage, 0, 1, force=True)
    child = subprocess.Popen(cmd, start_new_session=True, env=env, cwd=cwd)
    code = child.wait()
    child = None
    if code:
        raise SystemExit(code)
    # All selected CT runners consume this job-local conversion, before any image-derived statistics.
    if (task in CT_PADDING_TASKS and len(cmd) == 4
            and cmd[1] == str(APP_ROOT / "dicom_series_to_nifti.py")):
        from dicom_series import ordered_dicom_files
        modalities = {str(pydicom.dcmread(path, stop_before_pixels=True,
                                         specific_tags=["Modality"]).Modality)
                      for path in ordered_dicom_files(cmd[2])}
        if modalities == {"CT"}:
            import nibabel as nib
            replaced, residual = acquired_ct_model_input(nib.load(cmd[3]), cmd[3], slice_axis=2)
            print(json.dumps({"task": task, "ct_padding_replaced_voxels": replaced,
                              "ct_padding_residual_low_voxels": residual,
                              "ct_padding_fill_hu": CT_AIR_HU}), flush=True)
            if residual:
                print(f"WARNING: ct_padding_residual_low_voxels={residual}: recognised exterior low values remain",
                      file=sys.stderr, flush=True)
    if stage != "rtstruct_contours":
        progress.emit(stage, 1, 1, force=True)

def stop_child(*_):
    if child is not None and child.poll() is None:
        stop_group(child, 20)
    raise SystemExit(143)

def link_checkpoint(link: Path, checkpoint: Path) -> None:
    """Point the program of ISRT to the weights of the next fold. Without the file it would go on with an untrained network."""
    if not checkpoint.is_file():
        raise SystemExit(f"The model file {checkpoint.relative_to(MODEL_ROOT)} is missing. Please download the model again.")
    link.unlink(missing_ok=True)
    link.symlink_to(checkpoint)

def writable_mirror(source: Path, target: Path) -> Path:
    """Mirror immutable files with symlinks, but materialize every directory.

    The target must be fresh. Expand directory aliases without linking writable
    paths back to the bundle, and reject cycles, overlaps and special files.
    Existing files remain read-only through the bundle mount, not this helper.
    """
    source = source.resolve(strict=True)
    target = target.absolute()
    if target.resolve() != target:
        raise ValueError(f"Mirror target has a symlink ancestor: {target}")

    def populate(src, dst, ancestors):
        src = src.resolve(strict=True)
        if src in ancestors or target == src or target.is_relative_to(src):
            raise ValueError(f"Cyclic or overlapping mirror source: {src}")
        dst.mkdir(parents=True)
        for entry in src.iterdir():
            original = entry.resolve(strict=True)
            if original.is_dir():
                populate(original, dst / entry.name, ancestors | {src})
            elif original.is_file():
                (dst / entry.name).symlink_to(original)
            else:
                raise ValueError(f"Not a regular mirror file: {entry}")

    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    try:
        populate(source, target, set())
    except Exception:
        if target.is_dir(): shutil.rmtree(target)
        raise
    return target


def identify_rtstruct(path: Path, model_name: str):
    """Give every result a model-specific identity in common TPS displays."""
    ds = pydicom.dcmread(path)
    display = f"RTSEG: {model_name}"[:64]
    ds.StructureSetLabel = model_name[:16]
    ds.StructureSetName = display
    ds.StructureSetDescription = f"RTsegmentator model {model_name}"[:64]
    ds.SeriesDescription = display
    # Publish atomically: a kill during this rewrite must leave the validated file in place.
    root = path.parent.parent
    if not os.access(root, os.W_OK | os.X_OK) or root.stat().st_dev != path.parent.stat().st_dev:
        root = path.parent
    with tempfile.TemporaryDirectory(prefix=".rtstruct-partial-", dir=root) as work:
        partial = Path(work) / "partial.dcm"
        ds.save_as(partial, enforce_file_format=True)
        replace_file(partial, path)

signal.signal(signal.SIGTERM, stop_child)
signal.signal(signal.SIGINT, stop_child)
try:
    progress.emit("staging")
    isrt_tasks = {
        "isrt_ct_resunet": ("resunet", "ResUNet"),
        "isrt_ct_segresnet": ("segresnet", "SegResNet"),
        "isrt_ct_swinunetr": ("swinunetr", "SwinUNTER"),
    }
    pet_tasks = {
        "isrt_pet1_early_deform": ("Early_fusion", "PET_1_deform", "early-deform"),
        "isrt_pet1_early_rigid": ("Early_fusion", "PET_1_rigid", "early-rigid"),
        "isrt_pet1_late_deform": ("Late_fusion", "PET_1_deform", "late-deform"),
        "isrt_pet1_late_rigid": ("Late_fusion", "PET_1_rigid", "late-rigid"),
    }
    lnsegfm_tasks = {
        "lnsegfm_nnunet": "nnUNetTrainer__nnUNetPlans__3d_fullres",
        "lnsegfm_resenc_m": "nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres",
        "lnsegfm_resenc_l": "nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres",
        "lnsegfm_swinunetr": "nnUNetTrainer_SwinUNETR__nnUNetPlans__3d_swinunetr",
    }
    lnq_tasks = {
        "lnq_inguinal_v1": ("inguinal-v1", "inguinal", ["0"]),
        "lnq_abdominopelvic_v1": ("abdominopelvic-v1", "abdominopelvic", ["0"]),
        "lnq_axillary_v1": ("axillary-v1", "axillary", ["0"]),
        "lnq_mediastinal_v1": ("mediastinal-v1", "mediastinal", None),
    }
    lungmask_tasks = {
        "lungmask_r231": ("R231", "labels/lungmask-lungs.json"),
        "lungmask_ltrc_lobes": ("LTRCLobes", "labels/lungmask-lobes.json"),
        "lungmask_ltrc_lobes_r231": ("LTRCLobes_R231", "labels/lungmask-lobes.json"),
    }
    hippunfold_tasks = {
        "hippunfold_adni_t1_subfields_mr": "ADNI_T1w_v1",
        "hippunfold_maguire_t2_subfields_mr": "maguire_T2w",
    }
    if task in PROSTATE_TASKS:
        run_prostate_task(task, job, APP_ROOT, MODEL_ROOT, sys.executable, run, acceptance_audit=HELD_MRI_AUDIT)
    elif task in GTRC_TASKS:
        # Only the explicit acceptance harness CLI can bootstrap acceptance.
        # Normal portal and SSH dispatch never supply this argument.
        gtrc_bootstrap = False
        if sys.argv[3:] == ["--gtrc-acceptance-bootstrap"]:
            gtrc_bootstrap = True
        elif sys.argv[3:]:
            raise SystemExit("Unexpected GTRC dispatcher arguments")
        run_gtrc_task(
            task,
            job,
            APP_ROOT,
            MODEL_ROOT,
            sys.executable,
            run,
            _acceptance_bootstrap=gtrc_bootstrap,
        )
    elif task == "nv_reason_ct_report":
        from model_preflight import nv_reason_python, NV_REASON_REVISION
        env = os.environ.copy()
        cache = Path(os.environ.get("RTSEG_NV_REASON_CT_CACHE", SCRATCH_ROOT / "nv-reason-ct-cache"))
        cache.mkdir(parents=True, exist_ok=True)
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HOME=str(cache / "huggingface"), TRITON_CACHE_DIR=str(cache / "triton"),
                   TORCHINDUCTOR_CACHE_DIR=str(cache / "torchinductor"))
        run([str(nv_reason_python()), str(APP_ROOT / "run_nv_reason_ct.py"),
             "--job", str(job), "--model-dir", str(MODEL_ROOT / "weights/nv-reason-ct" / NV_REASON_REVISION),
             "--worker-python", sys.executable], env=env)
        if not (job / "output/report/nv_reason_ct_report.json").is_file():
            raise SystemExit("Report worker did not create its expected JSON")
    elif task in NV_SEGMENT_MODES:
        from nv_segment_logic import check_modality, validate_acceptance
        # Only the explicit operator audit CLI can bootstrap acceptance. The
        # portal and generic SSH route never supply this argument.
        if sys.argv[3:] != ["--nv-segment-acceptance-audit"]:
            if sys.argv[3:]:
                raise SystemExit("Unexpected NV-Segment dispatcher arguments")
            validate_acceptance(json.loads((MODEL_ROOT / "validation" / f"{task}.json").read_text()), task)
        modalities = set()
        for source_file in (job / "input").iterdir():
            if not source_file.is_file():
                continue
            try:
                ds = pydicom.dcmread(source_file, stop_before_pixels=True,
                                    specific_tags=["Modality", "SOPInstanceUID"])
            except pydicom.errors.InvalidDicomError:
                continue
            if getattr(ds, "SOPInstanceUID", None):
                modalities.add(str(getattr(ds, "Modality", "")))
        if len(modalities) != 1:
            raise SystemExit(f"Expected one input modality, found {sorted(modalities)}")
        modality = modalities.pop()
        check_modality(task, modality)
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti, prediction, labels = work / "input.nii.gz", work / "prediction.nii.gz", work / "labels.json"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        run([str(RUNTIME_ROOT / "envs/lnq/bin/python"), str(APP_ROOT / "run_nv_segment.py"),
             "--mode", task, "--input", str(nifti), "--output", str(prediction),
             "--labels-out", str(labels), "--input-modality", modality,
             "--model-root", str(MODEL_ROOT),
             "--runtime-python", str(RUNTIME_ROOT / "envs/lnq/bin/python"),
             "--brain-python", str(MODEL_ROOT / "runtime-envs/nv-segment/bin/python"),
             "--work", str(work / "pipeline"), "--device", "cuda"])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output), "--labels", str(labels)])
    elif task in CERR_TASKS:
        spec = CERR_TASKS[task]
        if spec.get("runner") not in {"smit", "legacy_mrrn", "legacy_prostate"}:
            raise SystemExit(f"{task} has no accepted CERR runner: {spec.get('blocked_status', spec.get('runner'))}")
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        model_input, prediction, labels = work / "input.nii.gz", work / "prediction.nii.gz", work / "labels.json"
        labels.write_text(json.dumps(spec_labels(spec, APP_ROOT, MODEL_ROOT), indent=2, sort_keys=True) + "\n")
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(model_input)])
        if spec["runner"] == "smit":
            environment = os.environ.copy()
            overlay = MODEL_ROOT / "runtime-homes/cerr/monai08-overlay"
            environment["PYTHONPATH"] = f"{overlay}:{environment.get('PYTHONPATH', '')}"
            run([str(RUNTIME_ROOT / "envs/segmentation-modern/bin/python"),
                 str(APP_ROOT / "run_cerr_smit.py"), "--model", spec["upstream_model"],
                 "--source", str(MODEL_ROOT / "sources/cerr" / spec["upstream_model"]),
                 "--checkpoint", str(MODEL_ROOT / spec["checkpoint"]),
                 "--input", str(model_input), "--output", str(prediction),
                 "--work", str(work / "pipeline")], env=environment)
        else:
            legacy_input, legacy_output = work / "legacy-input", work / "legacy-output"
            legacy_input.mkdir(); legacy_output.mkdir()
            shutil.copy2(model_input, legacy_input / "case.nii.gz")
            legacy_env = os.environ.copy()
            if spec["runner"] == "legacy_prostate":
                legacy_env["CUDA_VISIBLE_DEVICES"] = ""
            run([str(RUNTIME_ROOT / "envs/segmentation-modern/bin/python"),
                 str(APP_ROOT / "run_cerr_legacy.py"), "--model", spec["upstream_model"],
                 "--source", str(MODEL_ROOT / "sources/cerr" / spec["upstream_model"]),
                 "--weights", str(MODEL_ROOT / spec["checkpoint"]),
                 "--input", str(legacy_input), "--output", str(legacy_output),
                 "--work", str(work / "pipeline")], env=legacy_env)
            generated = list(legacy_output.glob("*.nii.gz"))
            if len(generated) != 1:
                raise SystemExit(f"Expected one CERR legacy prediction, found {len(generated)}")
            shutil.copy2(generated[0], prediction)
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(model_input),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(labels)])
        shutil.rmtree(work, ignore_errors=True)
    elif task in hippunfold_tasks:
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti, prediction = work / "input.nii.gz", work / "prediction.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        hippunfold_image = MODEL_ROOT / "images/hippunfold/hippunfold-dev-v2.0.0.sif"
        if task == "hippunfold_adni_t1_subfields_mr":
            hippunfold_image = MODEL_ROOT / "images/hippunfold/hippunfold-v1.5.3.sif"
        hippunfold_command = [sys.executable, str(APP_ROOT / "run_hippunfold.py"),
             "--input", str(nifti), "--output", str(prediction),
             "--work-dir", str(work / "pipeline"),
             "--image", str(hippunfold_image),
             "--cache", str(MODEL_ROOT / "runtime-homes/hippunfold-cache"),
             "--model", hippunfold_tasks[task], "--app-root", str(APP_ROOT)]
        if task == "hippunfold_adni_t1_subfields_mr":
            hippunfold_command.append("--cpu")
        run(hippunfold_command)
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(repo_label_path(task, APP_ROOT))])
        shutil.rmtree(work, ignore_errors=True)
    elif task == "siam_v3_head_mr_ct":
        work=job/"external"/task; input_dir,output_dir=work/"input",work/"output"
        input_dir.mkdir(parents=True,exist_ok=True); output_dir.mkdir(parents=True,exist_ok=True)
        nifti=input_dir/"case.nii.gz"
        run([sys.executable,str(APP_ROOT/"dicom_series_to_nifti.py"),str(job/"input"),str(nifti)])
        source=MODEL_ROOT/"sources/SIAM"; env=os.environ.copy()
        env.update(SIAM_MODEL_DIR=str(MODEL_ROOT/"weights/siam"),PYTHONPATH=str(source),
                   TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
        run([str(RUNTIME_ROOT/"envs/segmentation-modern/bin/python"),"-m","SIAMpred.entry_point",
             "-i",str(input_dir),"-o",str(output_dir),"-m","0","-device","cuda","-nbthread","1"],env=env,cwd=source)
        prediction=output_dir/"siamV03_case.nii.gz"
        if not prediction.is_file(): raise SystemExit(f"SIAM did not create {prediction}")
        run([sys.executable,str(APP_ROOT/"convert_validate_rtstruct.py"),"--prediction",str(prediction),
             "--model-input",str(nifti),"--dicom",str(job/"input"),"--output",str(output),
             "--labels",str(repo_label_path(task, APP_ROOT))])
        shutil.rmtree(work,ignore_errors=True)
    elif task in FASTSURFER_TASKS:
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        original, prediction = work / "input.nii.gz", work / "prediction.nii.gz"
        restored, labels = work / "restored.nii.gz", work / "labels.json"
        source = MODEL_ROOT / "sources/FastSurfer"
        runtime = RUNTIME_ROOT / "envs/segmentation-modern"
        overlay = MODEL_ROOT / "runtime-homes/fastsurfer-python"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"), str(job / "input"), str(original)])
        run([str(runtime / "bin/python"), str(APP_ROOT / "run_fastsurfer.py"),
             "--input", str(original), "--output", str(prediction),
             "--source", str(source), "--runtime", str(runtime), "--overlay", str(overlay),
             "--work", str(work / "pipeline")])
        run([sys.executable, str(APP_ROOT / "resample_label_to_reference.py"),
             str(prediction), str(original), str(restored)])
        run([sys.executable, str(APP_ROOT / "labels_from_segmentation_lut.py"), str(restored),
             str(source / "FastSurferCNN/config/FreeSurferColorLUT.txt"), str(labels)])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(restored), "--model-input", str(original),
             "--dicom", str(job / "input"), "--output", str(output), "--labels", str(labels)])
        shutil.rmtree(work, ignore_errors=True)
    elif task in GOUHFI_TASKS:
        spec=GOUHFI_TASKS[task]; work=job/"external"/task
        raw_dir, brain_dir, conformed_dir = work/"raw", work/"brain", work/"conformed"
        for directory in (raw_dir,brain_dir,conformed_dir): directory.mkdir(parents=True,exist_ok=True)
        original=raw_dir/"case_0000.nii.gz"; brain=brain_dir/"case_0000.nii.gz"
        prediction=work/"prediction.nii.gz"; restored=work/"restored.nii.gz"; labels=work/"labels.json"
        source=MODEL_ROOT/"sources/GOUHFI"; runtime=RUNTIME_ROOT/"envs/segmentation-modern"
        run([sys.executable,str(APP_ROOT/"dicom_series_to_nifti.py"),str(job/"input"),str(original)])
        env=os.environ.copy(); env["HOME"]=str(MODEL_ROOT/"runtime-homes/hd-bet")
        run([str(runtime/"bin/hd-bet"),"-i",str(original),"-o",str(brain),"--save_bet_mask"],env=env)
        run([str(runtime/"bin/python"),str(source/"data_utils/conform_images.py"),
             "-i",str(brain_dir),"-o",str(conformed_dir)],cwd=source)
        run([str(runtime/"bin/python"),str(APP_ROOT/"run_gouhfi.py"),
             "--input",str(conformed_dir/"case_0000.nii.gz"),"--output",str(prediction),
             "--source",str(source),"--runtime",str(runtime),"--mode",spec["mode"],"--work",str(work/"pipeline")])
        run([sys.executable,str(APP_ROOT/"resample_label_to_reference.py"),str(prediction),str(original),str(restored)])
        run([sys.executable,str(APP_ROOT/"lut_to_labels.py"),str(source/spec["lut"]),str(labels)])
        run([sys.executable,str(APP_ROOT/"convert_validate_rtstruct.py"),"--prediction",str(restored),
             "--model-input",str(original),"--dicom",str(job/"input"),"--output",str(output),"--labels",str(labels)])
        shutil.rmtree(work,ignore_errors=True)
    elif task in SCT_TASKS:
        spec = SCT_TASKS[task]
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti, prediction, labels = work / "input.nii.gz", work / "combined.nii.gz", work / "labels.json"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"), str(job / "input"), str(nifti)])
        sct_root = Path(os.environ.get("RTSEG_SCT_ROOT", MODEL_ROOT / "runtime-homes/sct/sct_7.4"))
        # SCT's relocatable install leaves console-script shebangs pointing at
        # the staging prefix. Invoke the bundled interpreter explicitly and
        # provide its relocated package/binary roots.
        sct_python = sct_root / "python/envs/venv_sct/bin/python3.11"
        command = [str(sct_python), str(sct_root / "bin/sct_deepseg"),
                   spec["sct_task"], "-i", str(nifti),
                   "-o", str(work / "prediction.nii.gz")]
        if spec.get("label_vert"): command += ["-label-vert", "1"]
        env = os.environ.copy()
        env.update(SCT_USE_GPU="1", SCT_DIR=str(sct_root),
                   PYTHONPATH=str(sct_root),
                   PATH=f"{sct_root / 'bin'}:{sct_root / 'python/envs/venv_sct/bin'}:{env.get('PATH', '')}")
        run(command, env=env)
        # SCT 7.4 writes the box that it cropped beside the masks. It is not a structure.
        (work / "prediction_cropbox.nii.gz").unlink(missing_ok=True)
        written = list(work.glob(spec.get("output_glob", "prediction*.nii.gz")))
        if written and not (spec.get("multiclass_labels") or spec.get("labels_file")):
            names = spec["output_names"]
            found = {sct_output_name(path.name, names, single=len(written) == 1) for path in written}
            if missing := sorted(set(names.values()) - found):
                from rtstruct_geometry import report_omissions
                report_omissions(output, [{"name": name, "voxels": 0, "reason": "the model wrote no mask"}
                                          for name in missing])
        if spec.get("preserve_overlaps"):
            masks = {}
            for native in sorted(work.glob(spec.get("output_glob", "prediction*.nii.gz"))):
                name = sct_matched_name(native.name, spec.get("output_names", {}))
                if name and native.is_file():
                    masks[name] = str(native)
            if not masks:
                raise SystemExit(f"{task} produced no named native masks")
            masks_json = work / "masks.json"
            masks_json.write_text(json.dumps(masks, indent=2, sort_keys=True) + "\n")
            run([sys.executable, str(APP_ROOT / "convert_masks_validate_rtstruct.py"),
                 "--masks-json", str(masks_json), "--model-input", str(nifti),
                 "--dicom", str(job / "input"), "--output", str(output),
                 "--threshold", str(spec.get("mask_threshold", 0.0))])
        else:
            multiclass_labels = spec.get("multiclass_labels", {})
            if spec.get("labels_file"):
                multiclass_labels = spec_labels(spec, APP_ROOT, MODEL_ROOT)
            native_glob = spec.get("output_glob", "prediction*.nii.gz")
            run([sys.executable, str(APP_ROOT / "combine_sct_outputs.py"),
                 "--glob", str(work / native_glob), "--output", str(prediction),
                 "--labels", str(labels), "--output-names", json.dumps(spec.get("output_names", {})),
                 "--multiclass-labels", json.dumps(multiclass_labels)])
            run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
                 "--prediction", str(prediction), "--model-input", str(nifti),
                 "--dicom", str(job / "input"), "--output", str(output), "--labels", str(labels)])
        shutil.rmtree(work, ignore_errors=True)
    elif task in ANTSPYNET_TASKS:
        spec = ANTSPYNET_TASKS[task]
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        model_input = work / "input.nii.gz"
        prediction = work / "prediction.nii.gz"
        labels = work / "labels.json"
        label_map = spec_labels(spec, APP_ROOT, MODEL_ROOT)
        labels.write_text(json.dumps(label_map, indent=2, sort_keys=True) + "\n")
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"), str(job / "input"), str(model_input)])
        run([str(RUNTIME_ROOT / "envs/antspynet/bin/python"), str(APP_ROOT / "run_antspynet.py"),
             "--task", spec["runner_task"], "--input", str(model_input), "--output", str(prediction),
             "--cache", str(MODEL_ROOT / "weights/antspynet/cache")])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(model_input),
             "--dicom", str(job / "input"), "--output", str(output), "--labels", str(labels)])
        shutil.rmtree(work, ignore_errors=True)
    elif task == "lungtumormask_ct":
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti = work / "input.nii.gz"
        lungs = work / "lungs.nii.gz"
        prediction = work / "prediction.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        env = os.environ.copy()
        env["TORCH_HOME"] = str(MODEL_ROOT / "weights/torch")
        run([str(RUNTIME_ROOT / "envs/segmentation-modern/bin/lungmask"),
             str(nifti), str(lungs), "--modelname", "R231", "--batchsize", "8",
             "--noprogress"], env=env)
        run([str(RUNTIME_ROOT / "envs/lnq/bin/python"),
             str(APP_ROOT / "run_lungtumormask.py"), "--input", str(nifti),
             "--lung-mask", str(lungs), "--checkpoint",
             str(MODEL_ROOT / "weights/lungtumormask/dc_student.pth"),
             "--source", str(MODEL_ROOT / "sources/LungTumorMask"), "--output", str(prediction)])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(repo_label_path(task, APP_ROOT))])
        shutil.rmtree(work, ignore_errors=True)
    elif task == "synthseg_v1_brain":
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        model_input = work / "input.nii.gz"
        prediction = work / "prediction.nii.gz"
        restored = work / "restored.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"), str(job / "input"), str(model_input)])
        source = MODEL_ROOT / "sources/SynthSeg"
        run([str(RUNTIME_ROOT / "envs/synthseg/bin/python"),
             str(source / "scripts/commands/SynthSeg_predict.py"),
             "--i", str(model_input), "--o", str(prediction), "--v1", "--cpu", "--threads", "8"],
            cwd=source)
        run([sys.executable, str(APP_ROOT / "resample_label_to_reference.py"),
             str(prediction), str(model_input), str(restored)])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(restored), "--model-input", str(model_input),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(repo_label_path(task, APP_ROOT))])
        shutil.rmtree(work, ignore_errors=True)
    elif task in PYCAD_TASKS:
        spec = PYCAD_TASKS[task]
        work = job / "external" / task
        input_dir, prediction_dir = work / "input", work / "prediction"
        input_dir.mkdir(parents=True, exist_ok=True)
        prediction_dir.mkdir(parents=True, exist_ok=True)
        model_input = input_dir / "case_0000.nii.gz"
        labels = work / "labels.json"
        labels.write_text(json.dumps(spec_labels(spec, APP_ROOT, MODEL_ROOT), indent=2, sort_keys=True) + "\n")
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"), str(job / "input"), str(model_input)])
        run([str(RUNTIME_ROOT / "envs/cads/bin/nnUNetv2_predict_from_modelfolder"),
             "-i", str(input_dir), "-o", str(prediction_dir),
             "-m", str(MODEL_ROOT / spec["model_folder"]), "-f", "0",
             "-chk", "checkpoint_final.pth", "-npp", "1", "-nps", "1"])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction_dir / "case.nii.gz"), "--model-input", str(model_input),
             "--dicom", str(job / "input"), "--output", str(output), "--labels", str(labels)])
        shutil.rmtree(work, ignore_errors=True)
    elif task in MRANNOTATOR_TASKS:
        spec = MRANNOTATOR_TASKS[task]
        work = job / "external" / task
        input_dir, prediction_dir = work / "input", work / "prediction"
        input_dir.mkdir(parents=True, exist_ok=True)
        prediction_dir.mkdir(parents=True, exist_ok=True)
        original = work / "original.nii.gz"
        model_input = input_dir / "case_0000.nii.gz"
        labels = work / "labels.json"
        restored = work / "restored.nii.gz"
        labels.write_text(json.dumps(spec_labels(spec, APP_ROOT, MODEL_ROOT), indent=2, sort_keys=True) + "\n")
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"), str(job / "input"), str(original)])
        run([sys.executable, str(APP_ROOT / "reorient_nifti.py"), str(original), str(model_input), "LAS"])
        run([str(RUNTIME_ROOT / "envs/cads/bin/nnUNetv2_predict_from_modelfolder"),
             "-i", str(input_dir), "-o", str(prediction_dir),
             "-m", str(MODEL_ROOT / spec["model_folder"]), "-f", "0",
             "-chk", "checkpoint_final.pth", "-npp", "1", "-nps", "1"])
        prediction = prediction_dir / "case.nii.gz"
        run([sys.executable, str(APP_ROOT / "resample_label_to_reference.py"),
             str(prediction), str(original), str(restored)])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(restored), "--model-input", str(original),
             "--dicom", str(job / "input"), "--output", str(output), "--labels", str(labels)])
        shutil.rmtree(work, ignore_errors=True)
    elif task in UNIVERSAL_MODEL_TASKS:
        spec = UNIVERSAL_MODEL_TASKS[task]
        work = job / "external" / task
        input_dir, mask_dir = work / "input", work / "masks"
        input_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        nifti = input_dir / "case.nii.gz"
        prediction = work / "prediction.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        source = MODEL_ROOT / "sources/UniversalModel"
        run([str(RUNTIME_ROOT / "envs/universal-model/bin/python"),
             str(source / "pred_pseudo.py"), "--data_root_path", str(input_dir),
             "--result_save_path", str(mask_dir), "--resume", str(MODEL_ROOT / spec["checkpoint"]),
             "--backbone", spec["backbone"], "--num_workers", "1", "--log_name", str(work / "log")],
            cwd=source)
        run([sys.executable, str(APP_ROOT / "combine_universal_model.py"),
             str(mask_dir / "case"), str(nifti), str(prediction)])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(repo_label_path(task, APP_ROOT))])
        shutil.rmtree(work, ignore_errors=True)
    elif task in CADS_OPEN_TASKS or task in CADS_RESEARCH_TASKS:
        from cads_variants import (
            gpu_preflight, require_installed, validate_orientation, validate_research_acceptance,
        )
        research = task in CADS_RESEARCH_TASKS
        spec = (CADS_RESEARCH_TASKS if research else CADS_OPEN_TASKS)[task]
        license_name = "research" if research else "open"
        require_installed(MODEL_ROOT, license_name, spec["task_id"], APP_ROOT)
        if research:
            gpu = gpu_preflight(RUNTIME_ROOT, model_root=MODEL_ROOT)
            if not CADS_RESEARCH_AUDIT:
                if sys.argv[3:]:
                    raise SystemExit("Unexpected CADS research dispatcher arguments")
                validate_research_acceptance(
                    json.loads((MODEL_ROOT / "validation" / f"{task}.json").read_text()),
                    task, MODEL_ROOT, APP_ROOT, gpu=gpu, runtime_root=RUNTIME_ROOT,
                )
                validate_orientation(
                    json.loads((MODEL_ROOT / "orientation-validation" / f"{task}.json").read_text()),
                    task, MODEL_ROOT, APP_ROOT, gpu=gpu, runtime_root=RUNTIME_ROOT,
                )
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti = work / "input.nii.gz"
        segmentation_dir = work / "segmentation"
        labels = work / "labels.json"
        labels.write_text(json.dumps(spec_labels(spec, APP_ROOT, MODEL_ROOT), indent=2, sort_keys=True) + "\n")
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        env = os.environ.copy()
        # A retry reuses this job directory; clear this job's previous mirror (dirs + file links only) first.
        shutil.rmtree(work / "cads-source", ignore_errors=True)
        source = writable_mirror(MODEL_ROOT / "sources/CADS", work / "cads-source")
        env["PYTHONPATH"] = os.pathsep.join([str(source), env.get("PYTHONPATH", "")])
        env["CADS_WEIGHTS_PATH"] = str(MODEL_ROOT / "weights/cads")
        run([str(RUNTIME_ROOT / "envs/cads/bin/python"), "-m", "cads.scripts.predict_images",
             "-in", str(nifti), "-out", str(segmentation_dir),
             "-task", str(spec["task_id"]), "-license", license_name, "-np", "2", "-ns", "2"], env=env, cwd=source)
        prediction = segmentation_dir / "input" / f"input_part_{spec['task_id']}.nii.gz"
        if not prediction.exists():
            raise SystemExit("CADS did not create its expected task segmentation")
        print(f"CADS {license_name} output {prediction.name}", flush=True)
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(labels)])
        shutil.rmtree(work, ignore_errors=True)
    elif task in lungmask_tasks:
        model, labels = lungmask_tasks[task]
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti, prediction = work / "input.nii.gz", work / "prediction.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        env = os.environ.copy()
        env["TORCH_HOME"] = str(MODEL_ROOT / "weights/torch")
        run([str(RUNTIME_ROOT / "envs/segmentation-modern/bin/lungmask"),
             str(nifti), str(prediction), "--modelname", model,
             "--batchsize", "8", "--noprogress"], env=env)
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(repo_label_path(task, APP_ROOT))])
        shutil.rmtree(work, ignore_errors=True)
    elif task == lnctvseg_bundle.TASK:
        if not NODAL_AUDIT:
            lnctvseg_bundle.validate_acceptance(json.loads(
                (MODEL_ROOT / 'validation' / f'{task}.json').read_text()))
        modalities = {str(pydicom.dcmread(path, stop_before_pixels=True).Modality)
                      for path in (job / 'input').iterdir() if path.is_file()}
        if modalities != {'CT'}:
            raise ValueError('LNCTVSeg requires one CT series')
        work = job / 'external' / task
        input_dir, prediction_dir = work / 'input', work / 'prediction'
        input_dir.mkdir(parents=True, exist_ok=True)
        prediction_dir.mkdir(parents=True, exist_ok=True)
        nifti = input_dir / 'case_0000.nii.gz'
        run([sys.executable, str(APP_ROOT / 'dicom_series_to_nifti.py'),
             str(job / 'input'), str(nifti)])
        run([str(RUNTIME_ROOT / 'envs/nnunet-v1/bin/python'), str(APP_ROOT / 'run_lnctvseg.py'),
             '--input', str(input_dir), '--output', str(prediction_dir),
             '--work', str(work / 'inference'), '--model-root', str(MODEL_ROOT)])
        # Preserve every raw checkpoint class for Dice; export only documented IDs.
        exported = work / 'export' / 'case.nii.gz'
        progress.emit("postprocessing")
        lnctvseg_bundle.prepare_export(prediction_dir / 'case.nii.gz', exported,
                                      job / 'output' / task)
        run([sys.executable, str(APP_ROOT / 'convert_validate_rtstruct.py'),
             '--prediction', str(exported), '--model-input', str(nifti),
             '--dicom', str(job / 'input'), '--output', str(output),
             '--labels', str(repo_label_path(task, APP_ROOT))])
        if not NODAL_AUDIT:
            shutil.rmtree(work, ignore_errors=True)
    elif task in NNUNET_V1_TASKS:
        spec = NNUNET_V1_TASKS[task]
        work = job / "external" / task
        input_dir, prediction_dir = work / "input", work / "prediction"
        input_dir.mkdir(parents=True, exist_ok=True)
        prediction_dir.mkdir(parents=True, exist_ok=True)
        model_input = input_dir / "case_0000.nii.gz"
        # nnU-Net v1 sees the stored array, so a model that needs one axis order gets it here.
        nifti = work / "original.nii.gz" if spec.get("input_axcodes") else model_input
        labels = work / "labels.json"
        labels.write_text(json.dumps(spec_labels(spec, APP_ROOT, MODEL_ROOT), indent=2, sort_keys=True) + "\n")
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        if spec.get("input_axcodes"):
            run([sys.executable, str(APP_ROOT / "reorient_nifti.py"), str(nifti), str(model_input),
                 spec["input_axcodes"]])
        env = os.environ.copy()
        results = work / "nnunet-results"
        source = MODEL_ROOT / "weights/nnunet-v1/model-zoo" / spec["configuration"]
        task_name = str(spec["task"])
        if task_name.isdigit():
            candidates = [p.name for p in source.iterdir()
                          if p.is_dir() and p.name.startswith(f"Task{int(task_name):03d}")]
            if len(candidates) != 1:
                raise ValueError(f"Expected one nnU-Net task for {task_name}: {candidates}")
            task_name = candidates[0]
        shutil.rmtree(results, ignore_errors=True)
        configurations = spec.get("ensemble", [spec["configuration"]])
        for configuration in configurations:
            writable_mirror(source.parent / configuration / task_name,
                            results / "nnUNet" / configuration / task_name)
        env["RESULTS_FOLDER"] = str(results)
        command = [str(RUNTIME_ROOT / "envs/nnunet-v1/bin/nnUNet_predict"),
                   "-i", str(input_dir), "-t", spec["task"],
                   "-tr", spec["trainer"], "-p", spec["plans"],
                   "-chk", "model_final_checkpoint", "--num_threads_preprocessing", "1",
                   "--num_threads_nifti_save", "1"]
        if spec.get("disable_tta"):
            command.append("--disable_tta")
        if len(configurations) == 1:
            run([*command, "-m", *configurations, "-o", str(prediction_dir)], env=env)
        else:
            # The publisher averages the probabilities of these configurations.
            members = [work / configuration for configuration in configurations]
            for member in members:
                run([*command, "-m", member.name, "-o", str(member), "--save_npz"], env=env)
            run([str(RUNTIME_ROOT / "envs/nnunet-v1/bin/nnUNet_ensemble"),
                 "-f", *map(str, members), "-o", str(prediction_dir)], env=env)
        prediction = prediction_dir / "case.nii.gz"
        if spec.get("input_axcodes"):
            restored = work / "prediction-on-input.nii.gz"
            run([sys.executable, str(APP_ROOT / "resample_label_to_reference.py"),
                 str(prediction), str(nifti), str(restored)])
            prediction = restored
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(labels)])
        shutil.rmtree(work, ignore_errors=True)
    elif task in MONAI_BUNDLE_TASKS:
        spec = MONAI_BUNDLE_TASKS[task]
        work = job / "external" / task
        inference_output = work / "inference"
        work.mkdir(parents=True, exist_ok=True)
        inference_output.mkdir(parents=True, exist_ok=True)
        nifti = work / "input.nii.gz"
        labels = work / "labels.json"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        bundle = MODEL_ROOT / "weights/monai-bundles" / spec["bundle"]
        label_map = spec_labels(spec, APP_ROOT, MODEL_ROOT)
        labels.write_text(json.dumps(label_map, indent=2, sort_keys=True) + "\n")
        bundle_config = compatible_config(bundle, spec, work)
        model_input = nifti
        if spec.get("input_axcodes"):
            # Bundles without their own Orientationd see the stored array; give them the
            # storage they were trained on and map the labels back exactly afterwards.
            model_input = work / "model" / "input.nii.gz"
            run([sys.executable, str(APP_ROOT / "reorient_nifti.py"), str(nifti), str(model_input),
                 spec["input_axcodes"]])
        if spec.get("center_crop"):
            # The publisher trained on images without their outer part and asks for the same crop.
            model_input = work / "model" / "input.nii.gz"
            run([sys.executable, str(APP_ROOT / "crop_nifti_indices.py"), str(nifti), str(model_input),
                 *map(str, center_crop_bounds(nifti, spec["center_crop"]))])
        run(bundle_command(RUNTIME_ROOT / "envs/lnq/bin/python", bundle, spec,
                           bundle_config, model_input, inference_output))
        prediction = inference_output / spec.get("output_relative", "input/input_trans.nii.gz")
        if not prediction.exists():
            raise SystemExit(f"MONAI bundle did not create {prediction}")
        if model_input != nifti:
            restored = work / "prediction-on-input.nii.gz"
            run([sys.executable, str(APP_ROOT / "resample_label_to_reference.py"),
                 str(prediction), str(nifti), str(restored)])
            prediction = restored
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(labels)])
        shutil.rmtree(work, ignore_errors=True)
    elif task == "hd_bet_mr":
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti = work / "input.nii.gz"
        prediction = work / "brain_bet.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        env = os.environ.copy()
        env["HOME"] = str(MODEL_ROOT / "runtime-homes/hd-bet")
        run([str(RUNTIME_ROOT / "envs/segmentation-modern/bin/hd-bet"),
             "-i", str(nifti), "-o", str(work / "brain.nii.gz"),
             "--save_bet_mask", "--no_bet_image"], env=env)
        if not prediction.exists():
            raise SystemExit(f"HD-BET did not create {prediction}")
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(repo_label_path(task, APP_ROOT))])
        shutil.rmtree(work, ignore_errors=True)
    elif task == "hd_ctbet_ct":
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti = work / "input.nii.gz"
        prediction = work / "brain_mask.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        env = os.environ.copy()
        # Failed jobs retain work directories for diagnosis. Rebuild only our
        # own writable mirror on retry; immutable bundle files remain linked.
        model_home = work / "hd-ctbet-home"
        if model_home.exists():
            shutil.rmtree(model_home)
        env["HOME"] = str(writable_mirror(MODEL_ROOT / "runtime-homes/hd-ctbet",
                                          model_home))
        run([str(RUNTIME_ROOT / "envs/nnunet-v1/bin/hd-ctbet"),
             "-i", str(nifti), "-o", str(work / "brain.nii.gz"),
             "-device", "0", "-mode", "fast", "-tta", "0"], env=env)
        if not prediction.exists():
            raise SystemExit(f"HD-CTBET did not create {prediction}")
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(repo_label_path(task, APP_ROOT))])
        shutil.rmtree(work, ignore_errors=True)
    elif task == "rano2_assist_t1c_mr":
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti = work / "input.nii.gz"
        prediction = work / "prediction.nii.gz"
        labels = work / "labels.json"
        labels.write_text(json.dumps(INLINE_LABELS[task], indent=2) + "\n")
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"), str(job / "input"), str(nifti)])
        source = MODEL_ROOT / "sources/rano2.0-assist/dynunet_pipeline"
        task_dir = MODEL_ROOT / "weights/rano2-assist/rano2.0-assist/dynunet_pipeline/data/tasks/task4000_brats24"
        run([str(RUNTIME_ROOT / "envs/rano2/bin/python"), str(APP_ROOT / "run_rano2.py"),
             "--input", str(nifti), "--work", str(work / "pipeline"), "--output", str(prediction),
             "--source", str(source), "--task-dir", str(task_dir),
             "--hd-bet", str(RUNTIME_ROOT / "envs/segmentation-modern/bin/hd-bet")],
            env={**os.environ, "HOME": str(MODEL_ROOT / "runtime-homes/hd-bet")})
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output), "--labels", str(labels)])
        shutil.rmtree(work, ignore_errors=True)
    elif task == "dotatate_pet_lesions":
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti = work / "input.nii.gz"
        prediction = work / "prediction.nii.gz"
        labels = work / "labels.json"
        labels.write_text(json.dumps(INLINE_LABELS[task], indent=2) + "\n")
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"), str(job / "input"), str(nifti)])
        run([str(RUNTIME_ROOT / "envs/dotatate/bin/python"), str(APP_ROOT / "run_dotatate_onnx.py"),
             "--input", str(nifti), "--output", str(prediction),
             "--model", str(MODEL_ROOT / "weights/dotatate-onnx/onnx_pretrained_models/Task521_PET_5foldEnsemble_nnunet.onnx"),
             "--source", str(MODEL_ROOT / "sources/dotatate-nnunet/infer_on_onnx_models")])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output), "--labels", str(labels)])
        shutil.rmtree(work, ignore_errors=True)
    elif task in MULTITALENT_V1_TASKS:
        spec = MULTITALENT_V1_TASKS[task]
        work = job / "external" / task
        input_dir, prediction_dir = work / "input", work / "prediction"
        input_dir.mkdir(parents=True, exist_ok=True)
        prediction_dir.mkdir(parents=True, exist_ok=True)
        nifti = input_dir / "case_0000.nii.gz"
        masks_json = work / "masks.json"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        run([sys.executable, str(APP_ROOT / "run_multitalent_v1.py"),
             "--python", str(RUNTIME_ROOT / "envs/nnunet-v1/bin/python"),
             "--source", str(MODEL_ROOT / "sources/MultiTalentV1"),
             "--model-folder", str(MODEL_ROOT / spec["model_folder"]),
             "--input-dir", str(input_dir), "--output-dir", str(prediction_dir),
             "--labels", str(APP_ROOT / "labels/multitalent-v1-masks.json"),
             "--masks-json", str(masks_json), "--fold", "all"])
        run([sys.executable, str(APP_ROOT / "convert_masks_validate_rtstruct.py"),
             "--masks-json", str(masks_json), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output)])
        shutil.rmtree(work, ignore_errors=True)
    elif task in NNUNET_V2_TASKS:
        spec = NNUNET_V2_TASKS[task]
        if spec.get("channels") != 1:
            raise SystemExit(f"{task} requires an unsupported multi-series input contract")
        work = job / "external" / task
        input_dir, prediction_dir = work / "input", work / "prediction"
        input_dir.mkdir(parents=True, exist_ok=True)
        prediction_dir.mkdir(parents=True, exist_ok=True)
        nifti = input_dir / "case_0000.nii.gz"
        original_nifti = work / "original.nii.gz"
        labels = work / "labels.json"
        reference_nifti = original_nifti if spec.get("preprocessing") or spec.get("input_axcodes") else nifti
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(reference_nifti)])
        if spec.get("input_axcodes"):
            # nnU-Net predicts on the stored array. Give the model the storage of its training images.
            run([sys.executable, str(APP_ROOT / "reorient_nifti.py"), str(original_nifti), str(nifti),
                 spec["input_axcodes"]])
        if spec.get("preprocessing") == "hd_bet_percentile":
            bet = work / "brain.nii.gz"
            env = os.environ.copy()
            env["HOME"] = str(MODEL_ROOT / "runtime-homes/hd-bet")
            run([str(RUNTIME_ROOT / "envs/segmentation-modern/bin/hd-bet"),
                 "-i", str(original_nifti), "-o", str(work / "brain.nii.gz"),
                 "--save_bet_mask"], env=env)
            if not bet.exists():
                raise SystemExit("HD-BET did not create MATTO preprocessing image")
            run([sys.executable, str(APP_ROOT / "normalize_masked_nifti.py"),
                 str(bet), str(nifti)])
        run([str(RUNTIME_ROOT / "envs/segmentation-modern/bin/python"),
             str(APP_ROOT / "run_nnunet_v2.py"), "--input-dir", str(input_dir),
             "--output-dir", str(prediction_dir), "--labels", str(labels),
             "--model-folder", str(MODEL_ROOT / spec["model_folder"]),
             "--checkpoint", spec.get("checkpoint", "checkpoint_final.pth"),
             *(["--keep-label", str(spec["keep_label"]), "--keep-name", spec["keep_name"]]
               if "keep_label" in spec else []),
             *(["--masks", json.dumps(spec["masks"])] if "masks" in spec else []),
             *(["--lowres-model-folder", str(MODEL_ROOT / spec["lowres_model_folder"])]
               if "lowres_model_folder" in spec else [])])
        prediction = prediction_dir / "case.nii.gz"
        if not prediction.is_file():
            raise SystemExit(f"{task} did not create case.nii.gz")
        if reference_nifti != nifti:
            restored = work / "restored.nii.gz"
            run([sys.executable, str(APP_ROOT / "resample_label_to_reference.py"),
                 str(prediction), str(reference_nifti), str(restored)])
            prediction = restored
        if "masks" in spec:
            run([sys.executable, str(APP_ROOT / "convert_masks_validate_rtstruct.py"),
                 "--masks-json", str(labels), "--model-input", str(reference_nifti),
                 "--dicom", str(job / "input"), "--output", str(output)])
        else:
            run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
                 "--prediction", str(prediction), "--model-input", str(reference_nifti),
                 "--dicom", str(job / "input"), "--output", str(output),
                 "--labels", str(labels)])
        shutil.rmtree(work, ignore_errors=True)
    elif task.startswith("moose_") or task == "dentalsegmentator":
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti = work / "input.nii.gz"
        prediction = work / "prediction.nii.gz"
        labels = work / "labels.json"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        moose_model = "clin_ct_dental" if task == "dentalsegmentator" else task.removeprefix("moose_")
        run([str(RUNTIME_ROOT / "envs/moose/bin/python"), str(APP_ROOT / "run_moose.py"),
             "--input", str(nifti), "--output", str(prediction),
             "--labels", str(labels), "--model", moose_model,
             "--model-root", str(MODEL_ROOT / "weights/moose")])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(labels)])
        shutil.rmtree(work, ignore_errors=True)
    elif task == "totalspineseg":
        work = job / "external" / task
        prediction_dir = work / "prediction"
        prediction_dir.mkdir(parents=True, exist_ok=True)
        nifti = work / "input.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        run([str(RUNTIME_ROOT / "envs/totalspineseg/bin/totalspineseg"),
             str(nifti), str(prediction_dir),
             "--data-dir", str(MODEL_ROOT / "weights/totalspineseg"),
             "--keep-only", "step2_output", "--max-workers", "2",
             "--max-workers-nnunet", "2", "--device", "cuda", "--quiet"])
        predictions = list((prediction_dir / "step2_output").glob("*.nii.gz"))
        if len(predictions) != 1:
            raise SystemExit(f"TotalSpineSeg created {len(predictions)} final prediction files; expected one")
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(predictions[0]), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(repo_label_path(task, APP_ROOT))])
        shutil.rmtree(work, ignore_errors=True)
    elif task == "vibesegmentator":
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti, prediction = work / "input.nii.gz", work / "prediction.nii.gz"
        labels = work / "labels.json"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        run([str(RUNTIME_ROOT / "envs/segmentation-modern/bin/python"),
             str(APP_ROOT / "run_vibesegmentator.py"), "--input", str(nifti),
             "--output", str(prediction), "--labels", str(labels),
             "--model-root", str(MODEL_ROOT / "weights/vibesegmentator")])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(labels)])
        shutil.rmtree(work, ignore_errors=True)
    elif task == "mrisegmentator":
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti, prediction = work / "input.nii.gz", work / "prediction.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        env = os.environ.copy()
        env["MRISEGMENTATOR_DIR"] = str(MODEL_ROOT / "weights/mrisegmentator")
        run([str(RUNTIME_ROOT / "envs/segmentation-modern/bin/MRISegmentator"),
             "-i", str(nifti), "-o", str(prediction), "-d", "gpu"], env=env)
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(repo_label_path(task, APP_ROOT))])
        shutil.rmtree(work, ignore_errors=True)
    elif task in {"mrsegmentator", "mrsegmentator_body_comp"}:
        work = job / "external" / task
        prediction_dir = work / "prediction"
        prediction_dir.mkdir(parents=True, exist_ok=True)
        nifti = work / "input.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        env = os.environ.copy()
        env["MRSEG_WEIGHTS_PATH"] = str(MODEL_ROOT / "weights/mrsegmentator")
        command = [str(RUNTIME_ROOT / "envs/mrsegmentator/bin/mrsegmentator"),
                   "--input", str(nifti), "--outdir", str(prediction_dir),
                   "--fast", "--batchsize", "1", "--nproc", "1", "--nproc_export", "1"]
        if task == "mrsegmentator_body_comp":
            command.append("--body_comp")
        run(command, env=env)
        predictions = list(prediction_dir.glob("*.nii")) + list(prediction_dir.glob("*.nii.gz"))
        if len(predictions) != 1:
            raise SystemExit(f"MRSegmentator created {len(predictions)} prediction files; expected one")
        labels = repo_label_path(task, APP_ROOT)
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(predictions[0]), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(labels)])
        shutil.rmtree(work, ignore_errors=True)
    elif task == "medlsam_structseg_han_oars":
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti, prediction = work / "input.nii.gz", work / "prediction.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        run([str(RUNTIME_ROOT / "envs/pam/bin/python"), str(APP_ROOT / "run_medlsam.py"),
             "--input", str(nifti), "--output", str(prediction),
             "--source", str(MODEL_ROOT / "sources/MedLSAM"),
             "--medlam", str(MODEL_ROOT / "weights/medlsam/medlam.pth"),
             "--medsam", str(MODEL_ROOT / "weights/medlsam/medsam_vit_b.pth"),
             "--support-root", str(MODEL_ROOT / "testdata/medlsam-structseg-han/HaN_OAR"),
             "--work", str(work / "pipeline")])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(repo_label_path(task, APP_ROOT))])
        shutil.rmtree(work, ignore_errors=True)
    elif task == "biomedparse_prompted":
        from biomedparse import CHECKPOINT, ENV, SOURCE, TOKENIZER, artifact_names, roi_name
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti, prediction = work / "input.nii.gz", work / "prediction.nii.gz"
        sidecar = job / "output" / artifact_names(task)[0]
        # Modality comes from the staged DICOM, never browser-supplied metadata.
        from dicom_series import ordered_dicom_files
        modality = str(pydicom.dcmread(ordered_dicom_files(job / "input")[0], stop_before_pixels=True).Modality)
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"), str(job / "input"), str(nifti)])
        # Apply the exporter's source-grid checks before any model result,
        # including a valid empty prediction, can be accepted.
        import nibabel as nib
        from orientation_contract import exact_orientation
        from rtstruct_geometry import dicom_grid
        reference = nib.load(nifti)
        shape, affine, _ = dicom_grid(job / "input", reference)
        # The converter may store the grid as an exact flip/permutation (e.g. RAS -> LPS);
        # accept only that relation, as the exporter does, and reject shifts or resampling.
        exact_orientation(reference.shape, reference.affine, shape, affine)
        run([str(MODEL_ROOT / ENV / "bin/python"), str(APP_ROOT / "run_biomedparse.py"),
             "--input", str(nifti), "--output", str(prediction), "--sidecar", str(sidecar),
             "--prompt", str(job / "prompt.json"), "--modality", modality,
             "--source", str(MODEL_ROOT / SOURCE), "--checkpoint", str(MODEL_ROOT / CHECKPOINT),
             "--tokenizer", str(MODEL_ROOT / TOKENIZER), "--bundle-root", str(MODEL_ROOT)])
        result = json.loads(sidecar.read_text())
        if result["empty"]:
            # The portal recognizes this declared empty result and retains its sidecar.
            message = result["message"]
            shutil.rmtree(work, ignore_errors=True)
            raise SystemExit(message + ": empty prediction: no RTSTRUCT created")
        labels = work / "labels.json"
        labels.write_text(json.dumps({"1": roi_name(result["prompt"])}))
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output), "--labels", str(labels)])
        if os.environ.get("RTSEG_BIOMEDPARSE_ACCEPTANCE_AUDIT") != "1":
            shutil.rmtree(work, ignore_errors=True)
    elif task in {"pam_prompted", "sam_med2d_prompted", "sam_med3d_turbo_prompted", "medsam_vit_b_box_2d", "medical_sam3_3d_prompted", "medsam2_ct_lesion_prompted", "medical_sam2_prompted_ct", "sat3d_prompted", "nninteractive_v1_prompted", "nninteractive_v2_prompted", "vista3d_prompted_ct", "voxtell_v1_1_text_prompted", "segvol_prompted_ct"}:
        root = MODEL_ROOT
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti = work / "input.nii.gz"
        prediction = work / "prediction.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"), str(job / "input"), str(nifti)])
        from dicom_series import ordered_dicom_files
        # Modality comes from the staged DICOM, never browser-supplied metadata.
        modality = str(pydicom.dcmread(ordered_dicom_files(job / "input")[0], stop_before_pixels=True).Modality)
        model_prompt = work / "prompt.json"
        run([sys.executable, str(APP_ROOT / "orientation_contract.py"),
             "--prompt", str(job / "prompt.json"), "--model-input", str(nifti),
             "--output", str(model_prompt)])
        if task == "medical_sam3_3d_prompted":
            env = os.environ.copy()
            env["PYTORCH_CUDA_ALLOC_CONF"] = ""
            run([str(RUNTIME_ROOT / "envs/segmentation-modern/bin/python"),
                 str(APP_ROOT / "run_medical_sam3.py"),
                 "--input", str(nifti), "--output", str(prediction),
                 "--prompt", str(model_prompt),
                 "--source", str(MODEL_ROOT / "sources/Medical-SAM3"),
                 "--checkpoint", str(MODEL_ROOT / "weights/medical-sam3/checkpoint_3D.pt"),
                 "--site-packages", str(MODEL_ROOT / "runtime-homes/medical-sam3-site")], env=env)
        elif task == "medsam_vit_b_box_2d":
            run([str(RUNTIME_ROOT / "envs/pam/bin/python"),
                 str(APP_ROOT / "run_medsam.py"),
                 "--input", str(nifti), "--output", str(prediction), "--modality", modality,
                 "--prompt", str(model_prompt),
                 "--source", str(MODEL_ROOT / "sources/MedSAM"),
                 "--checkpoint", str(MODEL_ROOT / "weights/medlsam/medsam_vit_b.pth")])
        elif task == "sam_med3d_turbo_prompted":
            run([str(RUNTIME_ROOT / "envs/pam/bin/python"),
                 str(APP_ROOT / "run_sam_med3d.py"),
                 "--input", str(nifti), "--output", str(prediction),
                 "--prompt", str(model_prompt),
                 "--source", str(MODEL_ROOT / "sources/SAM-Med3D"),
                 "--checkpoint", str(MODEL_ROOT / "weights/sam-med3d/sam_med3d_turbo.pth")])
        elif task in {"medsam2_ct_lesion_prompted", "medical_sam2_prompted_ct"}:
            imprint = task == "medical_sam2_prompted_ct"
            run([str(RUNTIME_ROOT / "envs/pam/bin/python"),
                 str(APP_ROOT / "run_medsam2.py"),
                 "--implementation", "imprintlab" if imprint else "wanglab",
                 "--input", str(nifti), "--output", str(prediction),
                 "--prompt", str(model_prompt),
                 "--source", str(MODEL_ROOT / ("sources/Medical-SAM2" if imprint else "sources/MedSAM2")),
                 "--checkpoint", str(MODEL_ROOT / ("weights/medical-sam2/MedSAM2_pretrain.pth" if imprint else "weights/medsam2/medsam2_FLARE25_RECIST_baseline.pt")),
                 "--site-packages", str(MODEL_ROOT / "runtime-homes/medsam2-site")])
        elif task == "segvol_prompted_ct":
            run([str(RUNTIME_ROOT / "envs/lnq/bin/python"),
                 str(APP_ROOT / "run_segvol.py"),
                 "--input", str(nifti), "--output", str(prediction),
                 "--prompt", str(model_prompt),
                 "--model-dir", str(MODEL_ROOT / "weights/segvol"),
                 "--monai-site", str(MODEL_ROOT / "runtime-homes/segvol-site"),
                 "--transformers-site", str(MODEL_ROOT / "runtime-homes/voxtell-env/lib/python3.11/site-packages")])
        elif task == "voxtell_v1_1_text_prompted":
            run([str(RUNTIME_ROOT / "envs/segmentation-modern/bin/python"),
                 str(APP_ROOT / "run_voxtell.py"),
                 "--input", str(nifti), "--output", str(prediction),
                 "--prompt", str(model_prompt),
                 "--model-dir", str(MODEL_ROOT / "weights/voxtell/voxtell_v1.1"),
                 "--embeddings", str(MODEL_ROOT / "weights/voxtell/embeddings/voxtell_v1.1/text_embeddings.npz"),
                 "--text-model", str(MODEL_ROOT / "weights/voxtell/qwen3-embedding-4b"),
                 "--site-packages", str(MODEL_ROOT / "runtime-homes/voxtell-env/lib/python3.11/site-packages"),
                 "--source", str(MODEL_ROOT / "sources/VoxTell"),
                 "--work", str(work / "prediction")])
        elif task == "vista3d_prompted_ct":
            run([str(RUNTIME_ROOT / "envs/lnq/bin/python"), str(APP_ROOT / "run_vista3d.py"),
                 "--input", str(nifti), "--output", str(prediction),
                 "--prompt", str(model_prompt),
                 "--source", str(MODEL_ROOT / "sources/NV-Segment-CTMR/NV-Segment-CT"),
                 "--checkpoint", str(MODEL_ROOT / "weights/vista3d/NV-Segment-CT/model.pt"),
                 "--runtime-python", str(RUNTIME_ROOT / "envs/lnq/bin/python"),
                 "--work", str(work / "pipeline")])
        elif task in {"nninteractive_v1_prompted", "nninteractive_v2_prompted"}:
            latest = task == "nninteractive_v2_prompted"
            run([str(RUNTIME_ROOT / "envs/segmentation-modern/bin/python"),
                 str(APP_ROOT / "run_nninteractive.py"),
                 "--input", str(nifti), "--output", str(prediction),
                 "--prompt", str(model_prompt),
                 "--model-dir", str(MODEL_ROOT / ("weights/nninteractive/nnInteractive_v2.0" if latest else "weights/nninteractive/nnInteractive_v1.0")),
                 "--source", str(MODEL_ROOT / ("sources/nnInteractive-2.9.0" if latest else "sources/nnInteractive")),
                 "--site-packages", str(MODEL_ROOT / ("runtime-homes/nninteractive-2.9.0-site" if latest else "runtime-homes/nninteractive-site")),
                 *(["--slice-first", "--predict-each"] if latest else [])])
        elif task == "pam_prompted":
            modality = json.loads(model_prompt.read_text()).get("modality")
            if modality not in {"CT", "MR", "PT"}:
                # Read modality from the selected DICOM rather than trusting browser input.
                import pydicom
                modality = str(pydicom.dcmread(next((job / "input").iterdir()), stop_before_pixels=True).Modality)
            run([str(RUNTIME_ROOT / "envs/pam/bin/python"), str(APP_ROOT / "run_pam.py"),
                 "--input", str(nifti), "--output", str(prediction),
                 "--prompt", str(model_prompt), "--modality", modality])
        elif task == "sam_med2d_prompted":
            run([str(RUNTIME_ROOT / "envs/pam/bin/python"), str(APP_ROOT / "run_sam_med2d.py"),
                 "--input", str(nifti), "--output", str(prediction),
                 "--prompt", str(model_prompt)])
        else:
            run([str(RUNTIME_ROOT / "envs/pam/bin/python"), str(APP_ROOT / "run_sat3d.py"),
                 "--input", str(nifti), "--output", str(prediction), "--modality", modality,
                 "--prompt", str(model_prompt)])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(repo_label_path(task, APP_ROOT))])
        shutil.rmtree(work, ignore_errors=True)
    elif task == "lnq_atlas":
        from run_lnq_atlas import lnq_python, total_python as lnq_total_python, total_weights_root
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti, prediction = work / "input.nii.gz", work / "prediction.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        run([str(lnq_python(MODEL_ROOT)), str(APP_ROOT / "run_lnq_atlas.py"),
             "--input", str(nifti), "--output", str(prediction), "--work", str(work / "inference"),
             "--source", str(MODEL_ROOT / "sources/LNQ2023"),
             "--weights", str(MODEL_ROOT / "weights/lnq-atlas-20261015/weights"),
             "--manifest", str(MODEL_ROOT / "weights/lnq-atlas-20261015/provenance.json"),
             "--total-python", str(lnq_total_python(MODEL_ROOT)),
             "--total-weights", str(total_weights_root(MODEL_ROOT))])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(repo_label_path(task, APP_ROOT))])
        # Default off. The acceptance harness keeps the CT-grid mask it compares.
        if os.environ.get("RTSEG_RETAIN_LNQ_PREDICTION") != "1":
            shutil.rmtree(work, ignore_errors=True)
    elif task == "choi_tmli":
        from choi_ontology import confirmed_labels
        labels_map = confirmed_labels(APP_ROOT / "labels/choi-tmli.json")
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti, prediction = work / "input.nii.gz", work / "prediction.nii.gz"
        labels = work / "labels.json"
        labels.write_text(json.dumps(labels_map, indent=2) + "\n")
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        run([str(RUNTIME_ROOT / "envs/nnunet-v1/bin/python"), str(APP_ROOT / "run_choi_tmli.py"),
             "--input", str(nifti), "--output", str(prediction), "--work", str(work / "inference"),
             "--model", str(MODEL_ROOT / "weights/tmlI-choi/results/nnUNet/3d_fullres/Task001_LN/nnUNetTrainerV2_noMirroring__nnUNetPlansv2.1")])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output), "--labels", str(labels)])
        shutil.rmtree(work, ignore_errors=True)
    elif task == "hnlnl_2d3d":
        root = MODEL_ROOT
        work = job / "external" / task
        input_dir, output_2d, output_3d, ensemble = (
            work / "input", work / "2d", work / "3d", work / "ensemble")
        for directory in (input_dir, output_2d, output_3d, ensemble):
            directory.mkdir(parents=True, exist_ok=True)
        nifti = input_dir / "case_0000.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        env = os.environ.copy()
        results = work / "nnunet-results"
        shutil.rmtree(results, ignore_errors=True)
        for configuration in ("2d", "3d_fullres"):
            relative = Path("nnUNet") / configuration / "Task110_HNLNFixed_MirrorBest"
            writable_mirror(root / "weights/hnlnl/model" / relative, results / relative)
        env["RESULTS_FOLDER"] = str(results)
        # Mirror test-time augmentation averages left/right-flipped predictions of
        # side-specific levels and splits them across both sides (GPU audit
        # 2026-10-15: 14/22 sided 2D components on the wrong side with mirroring,
        # 1/17 without), so HNLNL always runs without it.
        common = ["-i", str(input_dir), "-t", "Task110_HNLNFixed_MirrorBest",
                  "-tr", "nnUNetTrainerV2", "-p", "nnUNetPlansv2.1",
                  "-chk", "model_final_checkpoint", "-z", "--disable_tta"]
        predict = str(RUNTIME_ROOT / "envs/nnunet-v1/bin/nnUNet_predict")
        run([predict, *common, "-o", str(output_2d), "-m", "2d"], env=env)
        run([predict, *common, "-o", str(output_3d), "-m", "3d_fullres"], env=env)
        postprocessing = root / "weights/hnlnl/model/ensembles/Task110_HNLNFixed_MirrorBest/ensemble_3d_fullres__nnUNetTrainerV2__nnUNetPlansv2.1--2d__nnUNetTrainerV2__nnUNetPlansv2.1/postprocessing.json"
        run([str(RUNTIME_ROOT / "envs/nnunet-v1/bin/nnUNet_ensemble"),
             "-f", str(output_3d), str(output_2d), "-o", str(ensemble),
             "-pp", str(postprocessing)], env=env)
        prediction = ensemble / "case.nii.gz"
        if not prediction.exists():
            raise SystemExit("HNLNL ensemble did not create its expected mask")
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(repo_label_path(task, APP_ROOT))])
        if not NODAL_AUDIT:
            shutil.rmtree(work, ignore_errors=True)
    elif task == "dbdmp_lnq":
        root = MODEL_ROOT
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti = work / "input.nii.gz"
        prediction = work / "prediction.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        run([str(RUNTIME_ROOT / "envs/lnq/bin/python"), str(APP_ROOT / "run_dbdmp.py"),
             "--source", str(root / "sources/LNQ2023_training_code/nnUNet"),
             "--model", str(root / "results/dbdmp/model/Dataset081_LNQ2023/nnUNetPreTrainerVNetv2__nnUNetPlans__3d_fullres"),
             "--input", str(nifti), "--output", str(prediction)])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(repo_label_path(task, APP_ROOT))])
        shutil.rmtree(work, ignore_errors=True)
    elif task == "compai_lnq":
        root = MODEL_ROOT
        source = root / "sources/CompAI_MediastinalLymphNodeSegmentation/lnq_segmentation/nnunet"
        model = source / "nnUNet_results/Dataset050_LNQ_Bouget_NSCLC/nnUNetTrainer__nnUNetPlans__3d_fullres"
        work = job / "external" / task
        input_dir, prediction_dir, lung_dir = work / "input", work / "prediction", work / "lungs"
        input_dir.mkdir(parents=True, exist_ok=True)
        prediction_dir.mkdir(parents=True, exist_ok=True)
        lung_dir.mkdir(parents=True, exist_ok=True)
        full_nifti = work / "full.nii.gz"
        nifti = input_dir / "case_0000.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(full_nifti)])
        run([*TOTAL_SEGMENTATOR,
             "-i", str(full_nifti), "-o", str(lung_dir), "--roi_subset",
             "lung_lower_lobe_left", "lung_upper_lobe_left", "lung_lower_lobe_right",
             "lung_upper_lobe_right", "lung_middle_lobe_right"])
        lung_mask = work / "lung.nii.gz"
        run([str(Path(sys.executable).parent / "totalseg_combine_masks"),
             "-i", str(lung_dir), "-o", str(lung_mask), "-m", "lung"])
        run([sys.executable, str(APP_ROOT / "crop_to_mask.py"),
             str(full_nifti), str(lung_mask), str(nifti), "0", "0", "0"])
        env = os.environ.copy()
        env["PYTHONPATH"] = ":".join([str(source / "nnunet_code_changes"), env.get("PYTHONPATH", "")])
        run([str(RUNTIME_ROOT / "envs/lnq/bin/python"), str(APP_ROOT / "run_compai_predict.py"),
             "-i", str(input_dir), "-o", str(prediction_dir), "-m", str(model),
             "-f", "all", "-chk", "checkpoint_final.pth", "-npp", "1", "-nps", "1"], env=env)
        cropped_prediction = prediction_dir / "case.nii.gz"
        if not cropped_prediction.exists():
            raise SystemExit("CompAI Model 7 did not create its expected mask")
        prediction = work / "prediction-full.nii.gz"
        run([sys.executable, str(APP_ROOT / "resample_label_to_reference.py"),
             str(cropped_prediction), str(full_nifti), str(prediction)])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(full_nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(repo_label_path(task, APP_ROOT))])
        shutil.rmtree(work, ignore_errors=True)
    elif task in lnq_tasks:
        root = MODEL_ROOT
        spec, region, folds = lnq_tasks[task]
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti = work / "input.nii.gz"
        prediction_nrrd = work / "prediction.nrrd"
        prediction = work / "prediction.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"), str(job / "input"), str(nifti)])
        command = [str(RUNTIME_ROOT / "envs/lnq/bin/lnq-segmenter"), "predict", spec,
                   "--input", str(nifti), "--output", str(prediction_nrrd),
                   "--device", "cuda", "--yes"]
        if folds: command += ["--folds", *folds]
        run(command)
        run([sys.executable, str(APP_ROOT / "nrrd_to_nifti.py"),
             str(prediction_nrrd), str(prediction)])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(repo_label_path(task, APP_ROOT))])
        shutil.rmtree(work, ignore_errors=True)
    elif task in pet_tasks:
        root = MODEL_ROOT
        fusion, weight_family, variant = pet_tasks[task]
        work = job / "external" / task
        data_dir = work / "data"
        bundle = work / "bundle"
        checkpoint_dir = bundle / "ckpt_f1"
        for directory in (data_dir, checkpoint_dir):
            directory.mkdir(parents=True, exist_ok=True)
        ct = data_dir / "planning-ct.nii.gz"
        pet_bqml = data_dir / "pet1-bqml.nii.gz"
        pet_suv = data_dir / "pet1-suv1000.nii.gz"
        pet_on_ct = data_dir / "pet1-suv1000-on-ct.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"), str(job / "input_ct"), str(ct)])
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"), str(job / "input"), str(pet_bqml)])
        run([sys.executable, str(APP_ROOT / "pet_bqml_to_suv1000.py"),
             str(pet_bqml), str(job / "input"), str(pet_suv)])
        run([sys.executable, str(APP_ROOT / "resample_image_to_reference.py"),
             str(pet_suv), str(ct), str(pet_on_ct)])
        datalist = work / "datalist.json"
        datalist.write_text(json.dumps({
            "labels": {"0": "background", "1": "CTV"},
            "modality": {"image": "PET", "image1": "CT", "image0": "CT"},
            "testing": [{"image": pet_on_ct.name, "image1": ct.name, "image0": ct.name}],
            "training": [],
        }))
        source = root / "sources/ISRT-CTV-AutoSeg" / fusion / "SwinUNETR"
        config = work / "config.yaml"
        run([sys.executable, str(APP_ROOT / "prepare_isrt_pet_config.py"),
             str(source / "configs/hyper_parameters.yaml"), str(data_dir),
             str(datalist), str(bundle), str(config),
             # Late fusion runs two Swin encoders; one window at a time keeps it on a 24 GiB GPU.
             *(["--sw-batch-size", "1"] if fusion == "Late_fusion" else [])])
        probabilities = []
        checkpoint_link = checkpoint_dir / "model.pt"
        for fold in range(1, 4):
            link_checkpoint(checkpoint_link, root / "weights/isrt" / weight_family / fusion / f"model_{fold}.pt")
            shutil.rmtree(bundle / "prediction_f1", ignore_errors=True)
            run([str(RUNTIME_ROOT / "envs/lnq/bin/python"), "run.py",
                 f"--config_file={config}"], cwd=str(source))
            generated = bundle / "prediction_f1" / pet_on_ct.name
            if not generated.exists():
                raise SystemExit(f"ISRT PET1 {variant} fold {fold} did not create its probability map")
            saved = work / f"fold-{fold}-prob.nii.gz"
            shutil.copy2(generated, saved)
            probabilities.append(saved)
        probability = work / "ensemble-prob.nii.gz"
        run([sys.executable, str(APP_ROOT / "average_probabilities.py"), str(probability),
             *map(str, probabilities)])
        prediction = work / "ensemble-label.nii.gz"
        run([sys.executable, str(APP_ROOT / "threshold_probability.py"),
             str(probability), str(prediction), "0.5"])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(ct),
             "--dicom", str(job / "input_ct"), "--output", str(output),
             "--labels", str(repo_label_path(task, APP_ROOT))])
        shutil.rmtree(work, ignore_errors=True)
    elif task == "uwlair_hntsmrg_pre_t2":
        root = MODEL_ROOT
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti = work / "input.nii.gz"
        prediction = work / "prediction.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"), str(job / "input"), str(nifti)])
        run([str(RUNTIME_ROOT / "envs/lnq/bin/python"),
             str(APP_ROOT / "run_uwlair_pre.py"), str(nifti), str(prediction)])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(repo_label_path(task, APP_ROOT))])
        shutil.rmtree(work, ignore_errors=True)
    elif task in lnsegfm_tasks:
        root = MODEL_ROOT
        work = job / "external" / task
        input_dir = work / "input"
        prediction_dir = work / "prediction"
        input_dir.mkdir(parents=True, exist_ok=True)
        prediction_dir.mkdir(parents=True, exist_ok=True)
        nifti = input_dir / "case_0000.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"), str(job / "input"), str(nifti)])
        model = root / "weights/ln-seg-fm" / lnsegfm_tasks[task]
        env = os.environ.copy()
        if task == "lnsegfm_swinunetr":
            env["PYTHONPATH"] = ":".join([
                str(root / "results/ln-seg-fm/monai130"),
                str(root / "results/ln-seg-fm/nnunet251"),
                env.get("PYTHONPATH", ""),
            ])
            # nnU-Net 2.5.1 opens its own checkpoint without this option, which PyTorch 2.6 or later refuses.
            env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        run([str(RUNTIME_ROOT / "envs/lnq/bin/nnUNetv2_predict_from_modelfolder"),
             "-i", str(input_dir), "-o", str(prediction_dir), "-m", str(model),
             "-f", "0", "-chk", "checkpoint_final.pth", "-npp", "1", "-nps", "1"], env=env)
        prediction = prediction_dir / "case.nii.gz"
        if not prediction.exists():
            raise SystemExit("LN-Seg-FM did not create its expected mask")
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(repo_label_path(task, APP_ROOT))])
        shutil.rmtree(work, ignore_errors=True)
    elif task == "raidionics_mediastinal_lymphnodes":
        root = MODEL_ROOT
        work = job / "external" / task
        nifti_dir = work / "input"
        lungs_dir = work / "lungs"
        nodes_dir = work / "nodes"
        for directory in (nifti_dir, lungs_dir, nodes_dir):
            directory.mkdir(parents=True, exist_ok=True)
        nifti = nifti_dir / "input0.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"), str(job / "input"), str(nifti)])
        common = """[System]
gpu_id=-1
acceleration=cpu
inputs_folder={inputs}
output_folder={outputs}
model_folder={model}

[Runtime]
batch_size=1
folds_ensembling=false
reconstruction_method=thresholding
reconstruction_order=resample_first
test_time_augmentation_iteration=0
"""

        def raidionics_model(name):
            # raidionicsseg 1.4 and later read the network from the folder "0" and need deep_supervision=True.
            # The publisher changed only these two things for the same networks in v1.3.0-rc.
            folder = work / "models" / name / "hr"
            shutil.rmtree(folder, ignore_errors=True)
            writable_mirror(root / "weights/raidionics/lymphnodes" / name / "hr", folder)
            if not (folder / "0").exists():
                (folder / "0").mkdir()
                (folder / "0/model.onnx").symlink_to((folder / "model.onnx").resolve())
            settings = (folder / "pre_processing.ini").read_text()
            (folder / "pre_processing.ini").unlink()
            (folder / "pre_processing.ini").write_text(
                settings.replace("deep_supervision=False", "deep_supervision=True"))
            return folder

        lungs_config = work / "lungs.ini"
        lungs_config.write_text(common.format(
            inputs=nifti_dir, outputs=lungs_dir, model=raidionics_model("CT_Lungs")))
        raidionics = str(RUNTIME_ROOT / "envs/raidionics/bin/raidionicsseg")
        run([raidionics, str(lungs_config)])
        lungs_mask = lungs_dir / "labels_Lungs.nii.gz"
        if not lungs_mask.exists():
            raise SystemExit("Raidionics lung prerequisite did not create its expected mask")
        nodes_config = work / "nodes.ini"
        nodes_config.write_text(common.format(
            inputs=nifti_dir, outputs=nodes_dir,
            model=raidionics_model("CT_LymphNodes"))
            + f"\n[Mediastinum]\nlungs_segmentation_filename={lungs_dir / 'labels_Lungs.nii.gz'}\n")
        run([raidionics, str(nodes_config)])
        prediction = nodes_dir / "labels_LymphNodes.nii.gz"
        if not prediction.exists():
            raise SystemExit("Raidionics lymph-node inference did not create its expected mask")
        labels = repo_label_path(task, APP_ROOT)
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(labels)])
        shutil.rmtree(work, ignore_errors=True)
    elif task == "pediatric_thoracic_lymphoma" or task in isrt_tasks:
        root = MODEL_ROOT
        work = job / "external" / task
        nifti_dir = work / "input"
        nifti_dir.mkdir(parents=True, exist_ok=True)
        original = work / "original.nii.gz"
        nifti = nifti_dir / "case_0000.nii.gz"
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"), str(job / "input"), str(original)])
        # The networks and the 1 x 1 x 2.5 mm of ISRT expect the slices on the last axis, also for a sagittal series.
        run([sys.executable, str(APP_ROOT / "reorient_nifti.py"), str(original), str(nifti), "LPS"])
        if task == "pediatric_thoracic_lymphoma":
            prediction_dir = work / "prediction"
            prediction_dir.mkdir(exist_ok=True)
            nn_env = os.environ.copy()
            results = work / "nnunet-results"
            shutil.rmtree(results, ignore_errors=True)
            relative = Path("nnUNet/3d_fullres/Task066_Lymphoma")
            writable_mirror(root / "weights/lymphoma/results" / relative, results / relative)
            nn_env["RESULTS_FOLDER"] = str(results)
            run([str(RUNTIME_ROOT / "envs/nnunet-v1/bin/nnUNet_predict"),
                 "-i", str(nifti_dir), "-o", str(prediction_dir),
                 "-t", "Task066_Lymphoma", "-m", "3d_fullres",
                 "-chk", "model_final_checkpoint"], env=nn_env)
            prediction = prediction_dir / "case.nii.gz"
            if not prediction.exists():
                raise SystemExit("Lymphoma inference did not create its expected mask")
            labels = repo_label_path(task, APP_ROOT)
        else:
            architecture, source_name = isrt_tasks[task]
            datalist = nifti_dir / "datalist.json"
            datalist.write_text(json.dumps({
                "labels": {"0": "background", "1": "CTV"},
                "modality": {"image": "CT"},
                "testing": [{"image": nifti.name}], "training": []}))
            bundle = work / "bundle"
            checkpoint_dir = bundle / "ckpt_f1"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            template = (APP_ROOT / f"isrt_ct_{architecture}.yaml").read_text()
            template = template.replace("__DATA_ROOT__", str(nifti_dir))
            template = template.replace("__BUNDLE_ROOT__", str(bundle))
            config = work / "config.yaml"
            config.write_text(template)
            source = root / "sources/ISRT-CTV-AutoSeg/CT_only" / source_name
            weight_dir_name = "SwinUNETR" if architecture == "swinunetr" else source_name
            probabilities = []
            checkpoint_link = checkpoint_dir / "model.pt"
            for fold in range(1, 4):
                link_checkpoint(checkpoint_link, root / "weights/isrt/CT_only" / weight_dir_name / f"model_{fold}.pt")
                shutil.rmtree(bundle / "prediction_f1", ignore_errors=True)
                run([str(RUNTIME_ROOT / "envs/lnq/bin/python"), "run.py",
                     f"--config_file={config}"], cwd=str(source))
                generated = bundle / "prediction_f1" / nifti.name
                if not generated.exists():
                    raise SystemExit(f"ISRT {architecture} fold {fold} did not create its probability map")
                saved = work / f"fold-{fold}-prob.nii.gz"
                shutil.copy2(generated, saved)
                probabilities.append(saved)
            probability = work / "ensemble-prob.nii.gz"
            run([sys.executable, str(APP_ROOT / "average_probabilities.py"), str(probability),
                 *map(str, probabilities)])
            prediction = work / "ensemble-label.nii.gz"
            run([sys.executable, str(APP_ROOT / "threshold_probability.py"),
                 str(probability), str(prediction), "0.5"])
            labels = repo_label_path(task, APP_ROOT)
        restored = work / "restored.nii.gz"
        run([sys.executable, str(APP_ROOT / "resample_label_to_reference.py"),
             str(prediction), str(original), str(restored)])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(restored), "--model-input", str(original),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(labels)])
        shutil.rmtree(work, ignore_errors=True)
    else:
        # TotalSegmentator's native RTSTRUCT helper reverses the DICOM row axis.
        # Keep inference in a source-grid multilabel NIfTI and use the portal's
        # geometry-verified direct [column,row,slice] -> [row,column,slice]
        # converter shared by every other model.
        from totalsegmentator.map_to_binary import class_map
        if task not in class_map:
            raise SystemExit(f"unknown TotalSegmentator task label map: {task}")
        work = job / "external" / task
        work.mkdir(parents=True, exist_ok=True)
        nifti, prediction = work / "input.nii.gz", work / "prediction.nii.gz"
        labels = work / "labels.json"
        labels.write_text(json.dumps({str(k): v for k, v in class_map[task].items()}, indent=2))
        run([sys.executable, str(APP_ROOT / "dicom_series_to_nifti.py"),
             str(job / "input"), str(nifti)])
        run([*TOTAL_SEGMENTATOR,
             "-i", str(nifti), "-o", str(prediction), "--task", task,
             "--ml", "--device", DEVICE, "--nr_thr_saving", "1"])
        # TotalSegmentator strips auxiliary training labels only for tasks with a "<task>_auxiliary" class map;
        # appendicular_bones_mr has none, so keep exactly the labels this task's class map defines.
        run([sys.executable, str(APP_ROOT / "keep_labels.py"), str(prediction), str(labels)])
        run([sys.executable, str(APP_ROOT / "convert_validate_rtstruct.py"),
             "--prediction", str(prediction), "--model-input", str(nifti),
             "--dicom", str(job / "input"), "--output", str(output),
             "--labels", str(labels)])
        shutil.rmtree(work, ignore_errors=True)
    progress.emit("export", 0, 1)
    if task != "nv_reason_ct_report":
        if not output.exists():
            if HELD_MRI_AUDIT:
                result = job / "external" / task / "result.json"
                if result.is_file() and json.loads(result.read_text()).get("empty") is True:
                    progress.emit("export", 1, 1, force=True)
                    raise SystemExit(0)
            raise SystemExit(f"{task} did not create its expected RTSTRUCT")
        identify_rtstruct(output, task)
    progress.emit("export", 1, 1, force=True)
finally:
    if child is not None and child.poll() is None:
        stop_group(child, 0)
    cleanup_scratch()
