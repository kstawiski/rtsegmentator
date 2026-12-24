#!/usr/bin/env python3
"""Construct targets from a v1 specification and export through the checked mask writer."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError

from orientation_contract import exact_orientation, sidecar_path
from rtstruct_geometry import RTSTRUCT_STAGING_PREFIX, dicom_grid
from target_engine.engine import build
from target_engine.geometry import Grid
from target_engine.inputs import MaskLoader, SuppliedContours
from target_engine.spec import validate_spec


def read_json(path):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate JSON key {key} in {path.name}")
            obj[key] = value
        return obj
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)


def export(args, record, masks, affine):
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)
    rt = out / "targets.rtstruct.dcm"
    published, pending = out / "target_result.json", out / ".target_result.json"
    old_masks = set()
    for previous in (published, pending):
        if previous.is_file():
            prior = read_json(previous)
            if prior.get("schema") == "rtsegmentator.target-result":
                for index, item in enumerate(prior["structures"]):
                    # Only retire paths issued by this writer, never a path from JSON.
                    expected = f"masks/target_{index:04d}.nii.gz"
                    if item.get("mask") == expected:
                        old_masks.add(out / expected)
    for prefix in (".target-partial-", RTSTRUCT_STAGING_PREFIX):  # Left by a killed build or its converter.
        for leftover in out.glob(prefix + "*"):
            shutil.rmtree(leftover, ignore_errors=True)
    with TemporaryDirectory(prefix=".target-partial-", dir=out) as directory:
        stage = Path(directory)
        paths, types, partial, descriptions = {}, {}, [], {}
        for index, item in enumerate(record["structures"]):
            name = item["name"]
            if name in masks:
                path = stage / f"target_{index:04d}.nii.gz"
                nib.save(nib.Nifti1Image(masks[name].astype(np.uint8), affine), path)
                item["mask"] = f"masks/{path.name}"
                paths[name] = str(path)
                types[name] = item["dicom_type"]
                annotations = item.get("annotations", {})
                notices = []
                targets = annotations.get("incomplete_targets", [])
                if (annotations.get("constructibility") == "partial" or item["truncated_inputs"]
                        or item["outcome"] == "constructed_with_omissions" or targets):
                    partial.append(name)
                    notices.append("Partial: manual editing required")
                    notices.extend(f"{target} incomplete" for target in targets)
                status = record.get("evidence_verification", "verified")
                if status != "verified":
                    notices.append(f"Unverified ({status})")
                notices.extend(sorted({q["qualifier"] + " distance"
                                       for q in annotations.get("qualified_distances", [])}))
                notices.extend(sorted({q["notice"] for q in annotations.get("qualified_distances", [])
                                       if "notice" in q and q["notice"] not in notices}))
                if annotations.get("manual_evidence"):
                    notices.append("manual evidence")
                if notices:
                    description = "; ".join(notices)
                    if len(description) > 1024:
                        # Keep the evidence flags even with many inherited target names.
                        description = "; ".join([notices[0], "Incomplete target", *notices[1+len(targets):]])
                    descriptions[name] = description
        result = stage / "target_result.json"
        result.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")
        if paths:
            mapping, labels = stage / "mapping.json", stage / "types.json"
            mapping.write_text(json.dumps(paths))
            labels.write_text(json.dumps(types))
            converter = Path(__file__).with_name("convert_masks_validate_rtstruct.py")
            options = []
            if partial:
                flags = stage / "partial.json"
                flags.write_text(json.dumps(partial))
                options = ["--partial-rois-json", flags]
            subprocess.run([sys.executable, converter, *options, "--dicom", args.dicom,
                            # Every output mask is already on the acquired grid.
                            "--model-input", args.model_input or next(iter(paths.values())), "--masks-json", mapping,
                            "--roi-types-json", labels, "--output", stage / rt.name], check=True)
            if descriptions:
                # Only the description changes after the converter checks geometry.
                ds = pydicom.dcmread(stage / rt.name)
                for roi in ds.StructureSetROISequence:
                    if roi.ROIName in descriptions:
                        roi.ROIDescription = descriptions[roi.ROIName]
                ds.save_as(stage / rt.name)
        # While files change, the record that names them is hidden. After an interruption the
        # next build therefore finds no published result and still knows which masks to retire.
        if published.is_file():
            published.replace(pending)
        for old in (*old_masks, rt, sidecar_path(rt)):
            old.unlink(missing_ok=True)
        result.replace(pending)
        if paths:
            # As in the converter, the RTSTRUCT never appears without its export record.
            sidecar_path(stage / rt.name).replace(sidecar_path(rt))
            (stage / rt.name).replace(rt)
        for path in paths.values():
            Path(path).replace(out / "masks" / Path(path).name)
        pending.replace(published)


class InputFailure(ValueError):
    def __init__(self, kind, task):
        super().__init__("Cannot read target input")
        self.kind, self.task = kind, task


def open_input(path, grid, affine, kind, task):
    try:
        return SuppliedContours(path, grid, affine)
    except Exception as exc:
        raise InputFailure(kind, task) from exc


def run(args):
    spec = read_json(args.spec)
    validate_spec(spec)
    model = nib.load(args.model_input) if args.model_input else None
    shape, affine, slices = dicom_grid(args.dicom, model)
    if model is not None:
        exact_orientation(model.shape, model.affine, shape, affine)
    grid = Grid(slices)
    needs_contours = any(source["kind"] == "supplied_rtstruct"
                         for entry in spec["inputs"].values()
                         for source in [entry["source"], *entry.get("alternatives", [])])
    supplied = (open_input(args.rtstruct, grid, affine, "supplied_rtstruct", "supplied")
                if args.rtstruct and needs_contours else None)
    models = {}
    for item in args.model_rtstruct:
        task, _, filename = item.partition("=")
        if not task or not filename or task in models:
            raise ValueError("expected unique TASK=FILE model RTSTRUCTs")
        models[task] = open_input(Path(filename), grid, affine, "model_rtstruct", task)
    mapping = read_json(args.masks_json) if args.masks_json else {}
    if mapping and model is None:
        raise ValueError("--model-input is required with NIfTI masks")
    loader = MaskLoader(mapping, args.masks_json.parent if args.masks_json else Path(),
                        model, grid, affine, supplied, models)
    declarations = read_json(args.declarations) if args.declarations else {}
    try:
        record, masks = build(spec, grid, loader, declarations)
    except Exception as exc:
        if loader.failed_input:
            raise InputFailure(*loader.failed_input) from exc
        raise
    loader.check_remaining()
    export(args, record, masks, affine)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("spec", "dicom", "output-dir"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--model-input", type=Path)
    parser.add_argument("--masks-json", type=Path)
    parser.add_argument("--model-rtstruct", action="append", default=[], metavar="TASK=FILE")
    parser.add_argument("--rtstruct", type=Path)
    parser.add_argument("--declarations", type=Path)
    parser.add_argument("--report-input-failure", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        run(args)
    except InputFailure as exc:
        if args.report_input_failure:
            (args.output_dir / "input_failure.json").write_text(json.dumps([exc.kind, exc.task]))
            parser.error(str(exc))
        parser.error(str(exc.__cause__))
    except (ValueError, OSError, AttributeError, KeyError, InvalidDicomError,
            nib.filebasedimages.ImageFileError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
