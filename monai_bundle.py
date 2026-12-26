"""Job-local MONAI configuration repairs; never modify the installed bundle."""
import json
from pathlib import Path


def compatible_config(bundle: Path, spec: dict, work: Path) -> Path:
    source = bundle / spec["config"]
    if not (spec.get("remove_network_img_size") or spec.get("postprocess_on_cpu") or spec.get("nearest_labels")):
        return source
    if source.suffix in {".yaml", ".yml"}:
        import yaml
        config = yaml.safe_load(source.read_text())
    else:
        config = json.loads(source.read_text())
    if spec.get("remove_network_img_size"):
        # Before version 0.6.0 the bundle set an image size, which MONAI 1.6 does not accept.
        config["network_def"].pop("img_size", None)
    if spec.get("postprocess_on_cpu"):
        transforms = config["postprocessing"]["transforms"]
        # The catalog opts in after inspection of each official pipeline. Fail
        # closed if its inversion/resampling step has changed instead of silently
        # running the full-resolution multi-channel allocation on the GPU.
        resamplers = {"Invertd", "Spacingd", "ResampleToMatchd", "SpatialResampled", "Resized"}
        index = next((i for i, transform in enumerate(transforms)
                      if isinstance(transform, dict)
                      and transform.get("_target_", "").split(".")[-1] in resamplers
                      and "pred" in ([transform.get("keys")] if isinstance(transform.get("keys"), str)
                                     else transform.get("keys", []))), None)
        if index is None:
            raise ValueError("CPU postprocessing requires an explicit pred inversion/resampling transform")
        transforms.insert(index, {"_target_": "EnsureTyped", "keys": "pred", "device": "cpu"})
        # Inversion itself and the returned tensor must stay on CPU, including
        # configs that explicitly request another output device on Invertd.
        for transform in transforms[index + 1:]:
            if isinstance(transform, dict) and transform.get("_target_", "").split(".")[-1] == "Invertd":
                transform["device"] = "cpu"
    if spec.get("nearest_labels"):
        # The bundle maps finished labels back with linear interpolation. Halfway between
        # label 2 and the background this writes label 1, a line of the wrong structure.
        def steps(name):
            return [i for i, transform in enumerate(config["postprocessing"]["transforms"])
                    if isinstance(transform, dict) and transform.get("_target_", "").split(".")[-1] == name
                    and "pred" in transform.get("keys", [])]
        argmax = [i for i in steps("AsDiscreted") if config["postprocessing"]["transforms"][i].get("argmax")]
        inversions = steps("Invertd")
        if not argmax or not inversions or min(inversions) < min(argmax):
            raise ValueError("Nearest-neighbour labels require an Invertd step for pred after the argmax step")
        for index in inversions:
            config["postprocessing"]["transforms"][index]["nearest_interp"] = True
    target = bundle_overlay(bundle, work) / "inference-compatible.json"
    target.write_text(json.dumps(config, indent=2) + "\n")
    return target


def bundle_overlay(bundle: Path, work: Path) -> Path:
    """Return a job-local ``configs`` directory inside a symlink mirror of the bundle.

    MONAI puts a config's bundle root (the parent of a directory named ``configs``) on
    ``sys.path`` and reads ``metadata.json``/``logging.conf`` beside the config. A modified
    config outside the bundle would lose bundle-local code such as ``scripts.networks``;
    the mirror keeps every official file in place and read-only.
    """
    overlay = work / "bundle-overlay"
    configs = overlay / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    for entry in sorted(bundle.iterdir()):
        if entry.name == "configs" or entry == work or entry in work.parents:
            continue
        link = overlay / entry.name
        if not link.is_symlink():
            link.symlink_to(entry)
    if (bundle / "configs").is_dir():
        for entry in sorted((bundle / "configs").iterdir()):
            link = configs / entry.name
            if not link.is_symlink():
                link.symlink_to(entry)
    return configs


def center_crop_bounds(nifti: Path, margin: float) -> list[int]:
    """Voxel bounds without the outer part of the axial plane, as in the publisher's center_crop.py.

    The axis that runs closest to head-feet keeps its full length, wherever it is stored.
    """
    import nibabel as nib
    image = nib.load(nifti)
    bounds = []
    for size, direction in zip(image.shape, nib.io_orientation(image.affine)[:, 0]):
        cut = 0 if direction == 2 else int(size * margin)
        bounds += [cut, size - cut]
    return bounds


def bundle_command(runtime_python, bundle, spec, config, nifti, inference_output):
    """Share the production invocation with the off/on GPU comparison harness."""
    datalist = [{"image": str(nifti)}] if spec.get("datalist_records") else [str(nifti)]
    command = [str(runtime_python), "-m", "monai.bundle", "run",
               "--config_file", str(config), "--bundle_root", str(bundle),
               "--datalist", repr(datalist), "--output_dir", str(inference_output),
               "--dataloader#num_workers", "0"]
    if spec.get("run_id"):
        command += ["--run_id", spec["run_id"]]
    for key, value in spec.get("overrides", {}).items():
        encoded = json.dumps(value) if isinstance(value, (list, dict)) else str(value)
        command += [f"--{key}", encoded]
    return command
