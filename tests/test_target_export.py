"""Synthetic end-to-end checks for the independent mask writer and target CLI."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pydicom
import pytest
from pydicom.uid import generate_uid

from rtstruct_geometry import dicom_grid
from rtstruct_roundtrip import validate_roi_roundtrip
from target_engine.geometry import Grid
from target_engine.inputs import SuppliedContours
from test_target_engine import (synthetic_input, synthetic_schema, synthetic_spec, synthetic_step,
                                synthetic_structure)
from rt_utils import ds_helper

import convert_masks_validate_rtstruct as converter


def synthetic_mask(tmp_path):
    mask = np.zeros((32, 32, 12), dtype=np.uint8)
    mask[6:14, 8:13, 4:8] = 1
    path = tmp_path / "synthetic_seed.nii.gz"
    nib.save(nib.Nifti1Image(mask, np.diag([-1., -1., 2., 1.])), path)
    return path


def test_synthetic_untyped_converter_bytes(synthetic_ct, tmp_path, monkeypatch):
    # Freeze all generated fields before serialization, including source identifiers.
    for k, path in enumerate(sorted(synthetic_ct.iterdir())):
        ds = pydicom.dcmread(path)
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = "2.25.1", "2.25.2", "2.25.3"
        ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID = f"2.25.{100+k}"
        ds.save_as(path, enforce_file_format=True)

    class FixedTime(datetime.datetime):
        @classmethod
        def now(cls):
            return cls(2000, 1, 1)

    monkeypatch.setattr(ds_helper, "datetime", SimpleNamespace(datetime=FixedTime))
    monkeypatch.setattr(ds_helper, "generate_uid", iter(["2.25.4", "2.25.5", "2.25.6"]).__next__)
    seed = synthetic_mask(tmp_path)
    mapping = tmp_path / "synthetic_masks.json"
    mapping.write_text(json.dumps({"synthetic_seed": str(seed)}))
    output = tmp_path / "synthetic_export.dcm"
    monkeypatch.setattr(sys, "argv", ["converter", "--dicom", str(synthetic_ct),
                        "--model-input", str(seed), "--masks-json", str(mapping),
                        "--output", str(output)])
    converter.main()
    # Full file produced by 1df3965 with rt-utils 1.2.7.
    assert hashlib.sha256(output.read_bytes()).hexdigest() == "c7af55ba9a87c3365051298a52500c480a3ce8a7c4c9924a5f3e0f1f76d8848e"


def synthetic_run(synthetic_ct, tmp_path, spec, *extra):
    synthetic_schema("spec", spec)
    model = synthetic_mask(tmp_path)
    # Different storage from the model, identical physical mask.
    flipped = nib.load(model).as_reoriented(np.array([[0, -1], [1, 1], [2, -1]]))
    nib.save(flipped, tmp_path / "synthetic_flipped.nii.gz")
    mapping = tmp_path / "synthetic_inputs.json"
    mapping.write_text(json.dumps({"synthetic_task": {"synthetic_seed": "synthetic_flipped.nii.gz"}}))
    path = tmp_path / "synthetic_spec.json"
    path.write_text(json.dumps(spec))
    output = tmp_path / "synthetic_output"
    script = Path(__file__).parents[1] / "build_targets.py"
    run = subprocess.run([sys.executable, script, "--spec", path, "--dicom", synthetic_ct,
                          "--model-input", model, "--masks-json", mapping, "--output-dir", output,
                          *extra], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    raw = (output / "target_result.json").read_bytes()
    assert b"SYNTHETIC" not in raw and b"Patient" not in raw
    synthetic_schema("result", json.loads(raw))
    return output, raw, run.stdout


def synthetic_targets():
    spec = synthetic_spec(
        synthetic_structure("synthetic_first", synthetic_step("copy", "union", "synthetic_seed")),
        synthetic_structure("synthetic_second",
                            synthetic_step("grow", "expand", "synthetic_first", margin_mm=2), kind="PTV"),
        synthetic_structure("synthetic_unavailable", synthetic_step("copy", "union", "synthetic_missing")))
    spec["inputs"]["synthetic_missing"] = synthetic_input("synthetic_missing")
    return spec


def test_synthetic_checked_overlap_and_repeatability(synthetic_ct, tmp_path):
    spec = synthetic_targets()
    output, raw, stdout = synthetic_run(synthetic_ct, tmp_path, spec)
    gate = json.loads(stdout.splitlines()[-1])
    assert gate["valid"] and gate["rois"] == 2
    assert all(roi["roundtrip_dice"] == 1 for roi in gate["physical_roundtrip"].values())
    record = json.loads(raw)
    first, second, missing = record["structures"]
    assert missing["reason"] == "missing_required_input"
    assert first["rule_refs"] == spec["structures"][0]["rule_refs"]
    assert first["volume_cm3"] == .32 and first["voxel_count"] == 160
    assert first["bounds_lps_mm"] == [[6, 8, 8], [13, 12, 14]]
    assert second["steps"][0]["parameters"] == {"margin_mm": 2}
    rt = output / "targets.rtstruct.dcm"
    ds = pydicom.dcmread(rt)
    names = {roi.ROINumber: roi.ROIName for roi in ds.StructureSetROISequence}
    assert {names[o.ReferencedROINumber]: o.RTROIInterpretedType for o in ds.RTROIObservationsSequence} == {
        "synthetic_first": "CTV", "synthetic_second": "PTV"}
    seed = nib.load(tmp_path / "synthetic_seed.nii.gz")
    _, affine, slices = dicom_grid(synthetic_ct, seed)
    original = np.asanyarray(seed.dataobj).astype(bool)
    for item, roi in zip((first, second), ds.ROIContourSequence, strict=True):
        assert names[roi.ReferencedROINumber] == item["name"]
        image = nib.load(output / item["mask"])
        np.testing.assert_allclose(image.affine, affine)
        mask = np.asanyarray(image.dataobj).astype(bool)
        assert mask[original].all()
        assert mask.sum() == item["voxel_count"]
        assert (mask.sum() > original.sum()) == (item is second)
        validate_roi_roundtrip(roi, image, mask, minimum_dice=1., source_slices=slices)
    _, repeated, _ = synthetic_run(synthetic_ct, tmp_path, spec)
    assert raw == repeated
    assert pydicom.dcmread(rt).ROIContourSequence == ds.ROIContourSequence


def test_synthetic_supplied_contours(synthetic_ct, tmp_path):
    output, _, _ = synthetic_run(synthetic_ct, tmp_path, synthetic_targets())
    path = tmp_path / "synthetic_supplied.dcm"
    (output / "targets.rtstruct.dcm").replace(path)
    seed = nib.load(tmp_path / "synthetic_seed.nii.gz")
    _, affine, slices = dicom_grid(synthetic_ct, seed)
    grid = Grid(slices)
    spec = synthetic_spec(synthetic_structure("synthetic_target", synthetic_step("copy", "union", "synthetic_seed")))
    spec["inputs"]["synthetic_seed"]["source"] = dict(kind="supplied_rtstruct", roi="synthetic_first")
    _, raw, _ = synthetic_run(synthetic_ct, tmp_path, spec, "--rtstruct", path)
    item = json.loads(raw)["structures"][0]
    np.testing.assert_array_equal(nib.load(output / item["mask"]).dataobj, seed.dataobj)
    assert len(list((output / "masks").glob("*.nii.gz"))) == 1
    for field in ("frame", "roi", "series", "image", "contour"):
        ds = pydicom.dcmread(path)
        frame = ds.ReferencedFrameOfReferenceSequence[0]
        series = frame.RTReferencedStudySequence[0].RTReferencedSeriesSequence[0]
        if field == "frame":
            frame.FrameOfReferenceUID = generate_uid()
        elif field == "roi":
            ds.StructureSetROISequence[0].ReferencedFrameOfReferenceUID = generate_uid()
        elif field == "series":
            series.SeriesInstanceUID = generate_uid()
        elif field == "image":
            series.ContourImageSequence[0].ReferencedSOPInstanceUID = generate_uid()
        else:
            contour = ds.ROIContourSequence[-1].ContourSequence[0]
            contour.ContourImageSequence[0].ReferencedSOPInstanceUID = generate_uid()
        foreign = tmp_path / "synthetic_foreign.dcm"
        ds.save_as(foreign, enforce_file_format=True)
        with pytest.raises(ValueError, match="foreign"):
            SuppliedContours(foreign, grid, affine)


def test_synthetic_no_targets(synthetic_ct, tmp_path):
    output, _, _ = synthetic_run(synthetic_ct, tmp_path, synthetic_targets())
    unrelated = output / "masks" / "target_9999.nii.gz"
    unrelated.touch()
    declarations = tmp_path / "synthetic_declarations.json"
    declarations.write_text(json.dumps({"synthetic_seed": "outside_field_of_view"}))
    output, raw, _ = synthetic_run(synthetic_ct, tmp_path, synthetic_targets(), "--declarations", declarations)
    assert not (output / "targets.rtstruct.dcm").exists()
    assert list((output / "masks").iterdir()) == [unrelated]
    assert all(s["reason"] == "missing_required_input" for s in json.loads(raw)["structures"])


def test_synthetic_acquisition_order(synthetic_ct, tmp_path):
    spec = synthetic_spec(synthetic_structure("synthetic_target",
        synthetic_step("grow", "expand", "synthetic_seed", left_mm=3, right_mm=2,
                       anterior_mm=4, posterior_mm=1, superior_mm=5, inferior_mm=2),
        synthetic_step("cut", "limit_extent", "grow", "synthetic_seed", direction="left",
                       landmark="centroid", offset_mm=-1)))
    expected = None
    for variant, (position, x, y, reverse) in enumerate((
            ("HFS", 1, 1, False), ("FFS", -1, 1, False), ("HFP", -1, -1, False),
            ("HFS", 1, 1, True))):
        directory = tmp_path / f"synthetic_series_{variant}"
        directory.mkdir()
        for k, path in enumerate(sorted(synthetic_ct.iterdir())):
            ds = pydicom.dcmread(path)
            ds.PatientPosition = position
            ds.ImageOrientationPatient = [x, 0, 0, 0, y, 0]
            index = 11-k if reverse else k
            ds.ImagePositionPatient = [31 if x < 0 else 0, 31 if y < 0 else 0,
                                       2*(11-index if x*y < 0 else index)]
            ds.save_as(directory / path.name, enforce_file_format=True)
        output, raw, _ = synthetic_run(directory, tmp_path, spec)
        item = json.loads(raw)["structures"][0]
        assert item["bounds_lps_mm"] == [[9., 4., 6.], [16., 13., 18.]]
        dicom = pydicom.dcmread(output / "targets.rtstruct.dcm")
        points = {tuple(point) for contour in dicom.ROIContourSequence[0].ContourSequence
                  for point in np.asarray(contour.ContourData).reshape(-1, 3)}
        if expected is None:
            expected = points
        assert points == expected


@pytest.mark.parametrize("value", [None, np.nan, np.inf, -np.inf])
def test_synthetic_broken_mapping(synthetic_ct, tmp_path, value):
    model = synthetic_mask(tmp_path)
    broken = tmp_path / "synthetic_broken.nii.gz"
    if value is not None:
        image = nib.load(model)
        data = image.get_fdata()
        data[1, 2, 3] = value
        nib.save(nib.Nifti1Image(data, image.affine), broken)
    mapping = tmp_path / "synthetic_mapping.json"
    mapping.write_text(json.dumps({"synthetic_task": {"synthetic_seed": broken.name}}))
    spec = tmp_path / "synthetic_spec.json"
    spec.write_text(json.dumps(synthetic_targets()))
    script = Path(__file__).parents[1] / "build_targets.py"
    run = subprocess.run([sys.executable, script, "--spec", spec, "--dicom", synthetic_ct,
                          "--model-input", model, "--masks-json", mapping,
                          "--output-dir", tmp_path / "synthetic_output"], text=True, capture_output=True)
    assert run.returncode != 0 and str(broken) in run.stderr
    assert ("missing mask" if value is None else "non-finite") in run.stderr


def test_synthetic_normalized_type(synthetic_ct, tmp_path, monkeypatch):
    model = synthetic_mask(tmp_path)
    mapping = tmp_path / "synthetic_mapping.json"
    mapping.write_text(json.dumps({" synthetic_seed  ": str(model)}))
    types = tmp_path / "synthetic_types.json"
    types.write_text(json.dumps({"synthetic_seed": "CONTROL"}))
    output = tmp_path / "synthetic_export.dcm"
    monkeypatch.setattr(sys, "argv", ["converter", "--dicom", str(synthetic_ct),
                        "--model-input", str(model), "--masks-json", str(mapping),
                        "--roi-types-json", str(types), "--output", str(output)])
    converter.main()
    ds = pydicom.dcmread(output)
    assert ds.StructureSetROISequence[0].ROIName == "synthetic_seed"
    assert ds.RTROIObservationsSequence[0].RTROIInterpretedType == "CONTROL"


def test_synthetic_nonuniform_cli(synthetic_ct, tmp_path):
    for path in synthetic_ct.iterdir():
        ds = pydicom.dcmread(path)
        if ds.ImagePositionPatient[2] == 10:
            ds.ImagePositionPatient[2] = 10.5
            ds.save_as(path, enforce_file_format=True)
    spec = synthetic_spec(
        synthetic_structure("synthetic_margin",
            synthetic_step("synthetic_grow", "expand", "synthetic_seed", margin_mm=3)),
        synthetic_structure("synthetic_clip",
            synthetic_step("synthetic_cut", "limit_extent", "synthetic_seed", "synthetic_seed",
                           direction="superior", landmark="centroid")))
    output, raw, stdout = synthetic_run(synthetic_ct, tmp_path, spec)
    margin, clip = json.loads(raw)["structures"]
    assert margin["outcome"] == "not_constructed" and margin["reason"] == "unsupported_grid"
    assert clip["outcome"] == "constructed" and clip["voxel_count"] == 80
    expected = np.zeros((32, 32, 12), bool)
    expected[6:14, 8:13, 6:8] = True
    np.testing.assert_array_equal(nib.load(output / clip["mask"]).dataobj, expected)
    assert json.loads(stdout.splitlines()[-1])["valid"]
    ds = pydicom.dcmread(output / "targets.rtstruct.dcm")
    assert [roi.ROIName for roi in ds.StructureSetROISequence] == ["synthetic_clip"]


def test_skipped_file_and_failed_converter(synthetic_ct, tmp_path, monkeypatch):
    from build_targets import export
    from target_engine.inputs import MaskLoader

    spec = synthetic_targets()
    output, raw, _ = synthetic_run(synthetic_ct, tmp_path, spec)
    paths = {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}
    image = nib.load(synthetic_mask(tmp_path))
    _, affine, slices = dicom_grid(synthetic_ct, image)
    data = image.get_fdata()
    data[0, 0, 0] = np.nan
    nib.save(nib.Nifti1Image(data, affine), tmp_path / "skipped.nii.gz")
    loader = MaskLoader({"unused": {"other": "skipped.nii.gz"}}, tmp_path, image, Grid(slices), affine)
    with pytest.raises(ValueError, match="non-finite.*skipped"):
        loader.check_remaining()

    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(2, command)

    monkeypatch.setattr(subprocess, "run", fail)
    args = SimpleNamespace(output_dir=output, model_input=synthetic_mask(tmp_path), dicom=synthetic_ct)
    with pytest.raises(subprocess.CalledProcessError):
        export(args, json.loads(raw), {"synthetic_first": np.ones(image.shape, bool)}, affine)
    assert paths == {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}


@pytest.fixture
def target_export(synthetic_ct, tmp_path, monkeypatch):
    """Run the builder's export with the real converter in this process, so a test can break one step."""
    from build_targets import export
    record = json.loads(synthetic_run(synthetic_ct, tmp_path, synthetic_targets())[1])
    model = synthetic_mask(tmp_path)
    image = nib.load(model)
    masks = {name: np.asanyarray(image.dataobj).astype(bool) for name in ("synthetic_first", "synthetic_second")}
    output = tmp_path / "synthetic_rebuild"

    def run(command, **kwargs):
        monkeypatch.setattr(sys, "argv", [str(part) for part in command[1:]])
        converter.main()

    monkeypatch.setattr(subprocess, "run", run)
    args = SimpleNamespace(output_dir=output, model_input=model, dicom=synthetic_ct)
    return lambda: export(args, record, masks, dicom_grid(synthetic_ct, image)[1]), output


@pytest.mark.parametrize("defect", ["lost_structure", "foreign_study", "foreign_image_class"])
def test_target_export_refuses_defective_rtstruct(target_export, monkeypatch, defect):
    export, output = target_export
    add_roi, read = converter.add_roi, converter.read_rtstruct

    def lose_second(rt, mask, name, *args, **kwargs):
        return name != "synthetic_second" and add_roi(rt, mask, name, *args, **kwargs)

    def corrupt(path):
        ds = pydicom.dcmread(path)
        if defect == "foreign_study":
            ds.StudyInstanceUID = generate_uid()
        else:
            image = ds.ROIContourSequence[0].ContourSequence[0].ContourImageSequence[0]
            image.ReferencedSOPClassUID = pydicom.uid.MRImageStorage
        ds.save_as(path)
        return read(path)

    if defect == "lost_structure":
        monkeypatch.setattr(converter, "add_roi", lose_second)
    else:
        monkeypatch.setattr(converter, "read_rtstruct", corrupt)
    with pytest.raises((ValueError, SystemExit), match="ROI count|identity mismatch|SOP class mismatch"):
        export()
    assert [p.name for p in output.rglob("*")] == ["masks"]


def test_target_rtstruct_needs_its_export_record(target_export, monkeypatch):
    export, output = target_export
    replace = Path.replace

    def fail(path, target):
        if Path(target) == output / "targets.rtstruct.dcm.orientation.json":
            raise OSError("synthetic full disk")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="full disk"):
        export()
    assert not (output / "targets.rtstruct.dcm").exists()


def test_empty_build_retires_an_interrupted_publication(target_export, synthetic_ct, monkeypatch):
    from build_targets import export as publish
    export, output = target_export
    export()
    replace = Path.replace

    def interrupt(path, target):
        if Path(target).parent.name == "masks":
            raise KeyboardInterrupt
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(KeyboardInterrupt):
            export()
    assert (output / "targets.rtstruct.dcm").exists() and not (output / "target_result.json").exists()
    (output / ".target-partial-killed").mkdir()
    (output / "masks/target_0000.nii.gz").touch()
    publish(SimpleNamespace(output_dir=output, model_input=None, dicom=synthetic_ct),
            dict(structures=[dict(name="synthetic_first", mask=None)]), {}, np.eye(4))
    assert {p.name for p in output.rglob("*")} == {"masks", "target_result.json"}


def test_target_empty_and_partial_structures(synthetic_ct, tmp_path):
    spec = synthetic_targets()
    spec["inputs"]["synthetic_missing"]["required"] = False
    spec["structures"][2:] = [
        synthetic_structure("synthetic_partial",
                            synthetic_step("join", "union", "synthetic_seed", "synthetic_missing")),
        synthetic_structure("synthetic_empty",
                            synthetic_step("cut", "subtract", "synthetic_seed", "synthetic_second"))]
    output, raw, _ = synthetic_run(synthetic_ct, tmp_path, spec)
    items = {item["name"]: item for item in json.loads(raw)["structures"]}
    assert (items["synthetic_empty"]["outcome"], items["synthetic_empty"]["reason"],
            items["synthetic_empty"]["mask"]) == ("not_constructed", "empty_result", None)
    ds = pydicom.dcmread(output / "targets.rtstruct.dcm")
    descriptions = {roi.ROIName: roi.get("ROIDescription", "") for roi in ds.StructureSetROISequence}
    assert descriptions == {"synthetic_first": "", "synthetic_second": "",
                            "synthetic_partial": "Partial: manual editing required"}
    record = json.loads((output / "targets.rtstruct.dcm.orientation.json").read_text())
    assert set(record["inverse"]["masks"]) == set(descriptions)
    assert {p.name for p in output.iterdir()} == {"masks", "target_result.json", "targets.rtstruct.dcm",
                                                  "targets.rtstruct.dcm.orientation.json"}
