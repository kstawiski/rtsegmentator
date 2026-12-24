"""Bladder radical RT. Line numbers refer to uro.txt. Synthetic data only."""
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

import nibabel as nib
import numpy as np
import pydicom
import pytest

import convert_masks_validate_rtstruct as converter
from guideline_registry import currency_state, resolve, validate_protocol
from guideline_registry.conditions import leaves
from guideline_registry.protocol_schema import check_schema, read_json
from guideline_registry.quotations import read_protocol
from guideline_registry.resolver import _decision
from quotation_texts import needs_texts
from test_target_export import synthetic_mask

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "guidelines"
ID = "bladder-radical-2021"
PROTOCOL = read_protocol(DATA / "protocols" / f"{ID}.json")
SOURCES = read_json(DATA / "sources.json")
CURRENCY = currency_state("2026-12-16", data=DATA)
RULES = next((p for p in [
    *([Path(os.environ["GUIDELINE_RULES_DIR"])] if "GUIDELINE_RULES_DIR" in os.environ else []),
    *(parent / "guideline_rules" for parent in (ROOT, *ROOT.parents)),
] if (p / "urom2.json").is_file()), None)
BOOL = (False, True)
INDEX = dict(index_plan="ptv", index_easy=True, index_focality=True, index_ratio=True,
             outside_dome=True, superior_anterior=True, turbt="incomplete", reduce_margins=True)
# L144, L146. Printed endpoints. No clinical defaults.
RANGES = dict(bony_other=(1.5, 2), bony_sa=(2, 2.5), daily_soft_other=(1, 1.5),
              daily_soft_sa=(1.5, 2), index_sa=(1.5, 2), index_other=(1, 1.5))


def plan_for(values=None, **facts):
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                protocol_id=ID, facts=facts, parameter_selections=values or {})
    return resolve(PROTOCOL, case, SOURCES, CURRENCY, vocabulary=read_json(DATA / "facts.json"))


@needs_texts
@pytest.mark.skipif(RULES is None, reason="Private bladder quotation index including urom2.json absent")
def test_index():
    report = validate_protocol(PROTOCOL, rules_dir=RULES)
    assert report["notes"] == report["zero_distances"] == report["clip_borders"] == []
    assert len(report["manual_evidence"]) == 20
    bound, = report["qualified_distances"]
    assert (bound["parameter"], bound["qualifier"], bound["value_mm"]) == ("index_sa", "minimum", [15, 20])


def test_all_fact_assignments():
    from guideline_registry.answers import restrictions
    for volume in PROTOCOL["volumes"]:
        conditions = [volume["include_when"], *(a["when"] for a in volume.get("variants", []))]
        keys = sorted({k for c in conditions for _, k, _ in leaves(c)})
        for values in product(*(PROTOCOL["facts"][k].get("values", BOOL) for k in keys)):
            f = dict(zip(keys, values))
            branch, decision = _decision(volume, f, True)
            name = volume["name"]
            included = True
            if name == "GTV_Bladder":
                included = f["turbt"] == "incomplete"
            if name == "CTV_PelvicNodes":
                included = f["treat_pelvic_nodes"]
            if name.endswith("_Index"):
                included = all(f[k] for k in ("outside_dome", "index_easy", "index_focality", "index_ratio"))
                included &= f["index_plan"] == "ptv" or (name == "CTV_Index" and f["index_plan"] == "ctv")
                if name == "PTV_Index":
                    # L146: index PTV margins need daily soft-tissue imaging.
                    daily = f["alignment"] in ("daily_soft", "adaptive_daily")
                    if f["index_plan"] == "ptv" and not daily:
                        assert "urom-057" in {r["rule_id"] for r in restrictions(volume["include_when"], f)}
                    included &= daily
                    if included:
                        assert branch["steps"][0]["margin_mm"]["parameter"] == (
                            "index_sa" if f["superior_anterior"] else "index_other")
                if f["index_plan"] != "none" and not included and not (
                        name == "PTV_Index" and f["index_plan"] == "ctv"):
                    # L151,205: the index criteria restrict the index volumes.
                    assert list(restrictions(volume["include_when"], f)), f
            if name == "CTV_Bladder":
                prostate = f["sex"] == "male" and (f["prostate_findings"] == "involved" or
                            f["prostate_findings"] == "risk_only" and f["prostate_policy"])
                assert ("prostate" in branch["steps"][0]["inputs"]) == prostate
            if name == "PTV_Bladder":
                assert bool(branch["steps"]) == (not f["alignment"].startswith("adaptive"))
                if branch["steps"]:
                    reduced = f["alignment"] == "daily_soft" and f["reduce_margins"]
                    assert branch["steps"][0]["left_mm"]["parameter"] == (
                        "daily_soft_other" if reduced else "bony_other")
            assert decision["status"] == ("included" if included else "excluded")


def test_instructions():
    _, plan = plan_for(**INDEX, sex="female", alignment="bony", treat_pelvic_nodes=True)
    g, c, t, i, u, n = [" ".join(r["reason"] for r in v["rules_not_executed"]) for v in plan["volumes"]]
    assert "residual gross disease" in g and "no contour" in g and "any residual GTV" in i
    assert "4–6 weeks" in g and "4–8 weeks" in g
    assert all(x in c for x in ["6 mm", "10 mm", "+/-", "> 35 mm", "pelvic floor"])
    assert u == "" and plan["volumes"][4]["state"] == "excluded by rule"
    assert "urom-057" in {r["rule_id"] for r in plan["volumes"][4]["restriction_refs"]}
    _, daily = plan_for(**INDEX, sex="female", alignment="daily_soft", treat_pelvic_nodes=True)
    u = " ".join(r["reason"] for r in daily["volumes"][4]["rules_not_executed"])
    assert "Daily soft-tissue imaging is required" in u and "1.5–2 cm" in u and "1–1.5 cm" in u
    sacral = [f"S{level}" for level in range(1, 4)]
    assert all(a + "–" + b in n for a, b in zip(sacral, sacral[1:]))
    assert all(x in n for x in ["L5-" + sacral[0], "51.2–54.4 Gy", "32 fractions", "1.6–1.7 Gy"])
    for branch in PROTOCOL["volumes"][2]["variants"]:
        text = branch["rules_not_executed"][-1]["reason"]
        assert all(x in text for x in ["1.5 to 2 cm", "2 to 2.5 cm", "1 to 1.5 cm", "95%"])
    assert not plan["volumes"][4]["outputs"]


def test_ranges():
    assert {k: (v["range"]["min"], v["range"]["max"]) for k, v in PROTOCOL["parameters"].items()} == RANGES
    for method in ("bony", "daily_soft"):
        _, plan = plan_for(**INDEX, alignment=method, sex="female")
        assert plan["volumes"][2]["unresolved_parameters"] == [method + "_other", method + "_sa"]
        assert plan["volumes"][4]["unresolved_parameters"] == ([] if method == "bony" else ["index_sa"])
    with pytest.raises(ValueError, match="outside documented values"):
        plan_for({"index_sa": 1})


@pytest.mark.parametrize("method,site,reduce,include", [
    ("bony", "superior_anterior", True, True),
    ("daily_soft", "other", True, False),
    ("daily_soft", "superior_anterior", True, True),
    ("daily_soft", "other", False, True),
    ("bony", "other", True, False),
])
def test_checked_export(synthetic_ct, tmp_path, monkeypatch, method, site, reduce, include):
    # Scale the synthetic grid to contain all margins without clipping.
    for path in synthetic_ct.iterdir():
        ds = pydicom.dcmread(path)
        ds.PixelSpacing = [2, 2]
        ds.SliceThickness = 8
        ds.ImagePositionPatient[2] *= 4
        ds.save_as(path, enforce_file_format=True)
    model = synthetic_mask(tmp_path)
    affine = np.diag([-2., -2., 8., 1.])
    seed = np.zeros((32, 32, 12), dtype=np.uint8)
    seed[14:18, 14:18, 5:7] = 1
    prostate = np.roll(seed, 4, axis=0)
    nib.save(nib.Nifti1Image(seed, affine), model)
    nib.save(nib.Nifti1Image(prostate, affine), tmp_path / "prostate.nii.gz")
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({"CTV_Index": str(model)}))
    supplied = tmp_path / "supplied.dcm"
    monkeypatch.setattr(sys, "argv", ["converter", "--dicom", str(synthetic_ct), "--model-input",
                                     str(model), "--masks-json", str(mapping), "--output", str(supplied)])
    converter.main()
    mapping.write_text(json.dumps({"total": {"urinary_bladder": model.name},
                                  "universal_model_swinunetr_ct": {"FemoralHead_L": model.name,
                                                                    "FemoralHead_R": model.name},
                                  "cads_open_556_rt_oars": {"prostate": "prostate.nii.gz",
                                                            "rectum": model.name, "bowel_bag": model.name}}))
    facts = dict(INDEX, superior_anterior=site == "superior_anterior", alignment=method,
                 sex="male", prostate_findings="risk_only", prostate_policy=include, reduce_margins=reduce)
    if method == "daily_soft" and include:
        facts.update(prostate_findings="involved", prostate_policy=False)
    if method == "bony" and not include:
        facts.update(sex="female")
    spec, plan = plan_for(dict({k: v[1] for k, v in RANGES.items()}, index_sa=2.2), **facts)
    check_schema(plan, "target-plan")
    assert plan["volumes"][2]["effective_constructibility"] == "partial"
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    run = subprocess.run([sys.executable, ROOT / "build_targets.py", "--spec", path,
                          "--dicom", synthetic_ct, "--model-input", model, "--masks-json", mapping,
                          "--rtstruct", supplied, "--output-dir", tmp_path], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr + run.stdout
    gate = json.loads(run.stdout.splitlines()[-1])
    assert gate["valid"] and gate["rois"] == (6 if method == "bony" else 7)
    assert all(v["roundtrip_dice"] == 1 for v in gate["physical_roundtrip"].values())
    result = read_json(tmp_path / "target_result.json")
    assert result["spec_sha256"] == plan["spec_sha256"]
    ds = pydicom.dcmread(tmp_path / "targets.rtstruct.dcm")
    labels = {r.ROIName: r.get("ROIDescription") for r in ds.StructureSetROISequence}
    expected = {"CTV_Bladder", "PTV_Bladder", "BowelBag", "Rectum", "FemoralHead_L", "FemoralHead_R"}
    if method != "bony":
        expected.add("PTV_Index")
        if site == "superior_anterior":
            notice = "above the printed range, permitted by the minimum"
            assert notice in labels["PTV_Index"]
            assert notice in json.dumps(result) and notice in json.dumps(plan)
    assert set(labels) == expected
    assert all(label.startswith("Partial: manual editing required") for label in labels.values())
    masks = {s["name"]: np.asarray(nib.load(tmp_path / s["mask"]).dataobj) for s in result["structures"]}
    ctv = seed | prostate if include else seed
    np.testing.assert_array_equal(masks["CTV_Bladder"], ctv)
    # Positive LPS axes are left, posterior and superior. L144 and L146.
    def bounds(a):
        points = np.argwhere(a)
        return np.array([points.min(0), points.max(0)])

    for key, source, other, sa in [
        ("PTV_Bladder", ctv, 20 if method == "bony" or not reduce else 15, 25 if method == "bony" or not reduce else 20),
        ("PTV_Index", seed, 22 if site == "superior_anterior" else 15, 22 if site == "superior_anterior" else 15),
    ]:
        if key == "PTV_Index" and method == "bony":
            continue
        growth = np.abs(bounds(masks[key]) - bounds(source))
        np.testing.assert_array_equal(growth, [[other//2, sa//2, other//8], [other//2, other//2, sa//8]])


@pytest.mark.parametrize("key", ['gtv_reading', 'gtv_policy', 'index_reading', 'index_residual_policy', 'visible_extension', 'lesion_features', 'female_findings', 'urethra_policy', 'identifiable', 'daily_index_imaging', 'index_site'])
def test_removed_facts(key):
    from guideline_registry.protocol_validation import validate_facts
    assert key not in PROTOCOL["facts"]
    with pytest.raises(ValueError, match="unknown fact"):
        validate_facts(PROTOCOL, dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                                     protocol_id=ID, facts={key: "unknown"}))
