"""Focal boost decisions and synthetic supplied contours."""
from itertools import product
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import nibabel as nib
import numpy as np
import pydicom
import pytest

from guideline_registry import currency_state, resolve, validate_protocol
from guideline_registry.protocol_schema import check_schema, read_json
from guideline_registry.quotations import read_protocol
from quotation_texts import needs_texts
from test_target_export import synthetic_mask, synthetic_run

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "guidelines"
ID = "prostate-boost-estro-2026"
PROTOCOL = read_protocol(DATA / "protocols" / f"{ID}.json")
SOURCES = read_json(DATA / "sources.json")
CURRENCY = currency_state("2026-12-16", data=DATA)
KEYS = ("boost_ptv_margin", "boost_prv_rectum", "boost_prv_bladder", "boost_prv_urethra")
MARGINS = ("gtv_to_ptv", "rectum_prv_margin", "bladder_prv_margin", "urethra_prv_margin")
OUTPUTS = ("PTV-GTV", "PRV-Rectum", "PRV-Bladder", "PRV-Urethra")
ORGANS = {"Rectum", "Bladder", "Urethra"}
I, E = "included", "not indicated by the answers given"
# Margins and IGRT, Supplementary 1 Q12 and Q13. GTV and Boost stay manual.
# Columns follow OUTPUTS. Each policy controls just its own expansion.
EXPECTED = {
    "0000": (E, E, E, E),
    "0001": (E, E, E, I),
    "0010": (E, E, I, E),
    "0011": (E, E, I, I),
    "0100": (E, I, E, E),
    "0101": (E, I, E, I),
    "0110": (E, I, I, E),
    "0111": (E, I, I, I),
    "1000": (I, E, E, E),
    "1001": (I, E, E, I),
    "1010": (I, E, I, E),
    "1011": (I, E, I, I),
    "1100": (I, I, E, E),
    "1101": (I, I, E, I),
    "1110": (I, I, I, E),
    "1111": (I, I, I, I),
}


def plan_for(row, widths=(2, 3, 2, 3)):
    facts = {k: bit == "1" for k, bit in zip(KEYS, row) if bit != "?"}
    choices = {k: w for k, bit, w in zip(MARGINS, row, widths) if bit == "1"}
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                protocol_id=ID, facts=facts, parameter_selections=choices)
    spec, plan = resolve(PROTOCOL, case, SOURCES, CURRENCY, vocabulary=read_json(DATA / "facts.json"))
    check_schema(plan, "target-plan")
    return spec, plan


@needs_texts
def test_quotation_index():
    paths = ([Path(os.environ["GUIDELINE_RULES_DIR"])] if "GUIDELINE_RULES_DIR" in os.environ
             else [p / "guideline_rules" for p in (ROOT, *ROOT.parents)])
    rules = next((p for p in paths if (p / "p42399065m.json").exists()), None)
    if rules is None:
        pytest.skip("Set GUIDELINE_RULES_DIR to the private index with p42399065m.json")
    report = validate_protocol(PROTOCOL, rules_dir=rules)
    assert {row["volume"]: row["reason_code"] for row in report["manual_evidence"]} == {
        "PTV-GTV": "negation_not_applicable", "PRV-Rectum": "other_quantity",
        "PRV-Bladder": "other_quantity", "PRV-Urethra": "other_quantity"}
    distance, = report["qualified_distances"]
    assert distance["qualifier"] == "optional"
    assert set(PROTOCOL["parameters"]) == set(MARGINS)
    for item in PROTOCOL["parameters"].values():
        assert item["range"] == {"min": 2, "max": 3} and item["unit"] == "mm"


def test_all_assignments():
    assert set(KEYS) == set(PROTOCOL["facts"])
    assert set(EXPECTED) == {"".join(row) for row in product("01", repeat=4)}
    for row, states in EXPECTED.items():
        spec, plan = plan_for(row)
        assert not plan["unknown_facts"]
        gtv, boost, *optional = plan["volumes"]
        assert (gtv["name"], boost["name"]) == ("GTV", "Boost")
        assert all(v["state"] == "to be drawn manually" for v in (gtv, boost))
        assert any("only if histology" in r["reason"] for r in gtv["rules_not_executed"])
        assert any("Exclude organs" in r["reason"] for r in boost["rules_not_executed"])
        assert tuple(v["name"] for v in optional) == OUTPUTS
        assert tuple(v["state"] for v in optional) == states
        assert {o["name"]: o["state"] for o in plan["organs_at_risk"].values()} == {
            name: I for name in ORGANS}
        assert {s["name"] for s in spec["structures"]} == ORGANS | {
            name for name, state in zip(OUTPUTS, states) if state == I}


@pytest.mark.parametrize("row", ["????", "?101", "1?10", "00?1", "110?"])
def test_unanswered(row):
    _, plan = plan_for(row)
    assert {k: v["question"] for k, v in plan["unknown_facts"].items()} == {
        k: PROTOCOL["facts"][k]["question"] for k, bit in zip(KEYS, row) if bit == "?"}
    for key, bit, v in zip(KEYS, row, plan["volumes"][2:]):
        assert v["unknown_facts"] == ([key] if bit == "?" else [])
        assert (v["state"] == "unresolved") == (bit == "?")


def test_no_default_margin():
    _, plan = plan_for("1111", ())
    assert [v["unresolved_parameters"] for v in plan["volumes"][2:]] == [[k] for k in MARGINS]


def test_reader_text():
    def check(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key not in {"rule_refs", "locator", "quote"}:
                    check(value)
        elif isinstance(obj, list):
            for value in obj:
                check(value)
        elif isinstance(obj, str):
            assert not re.search(r"\bL\d+|\.txt\b|—", obj)

    check(PROTOCOL)
    for fact in PROTOCOL["facts"].values():
        for value in fact.get("values", []):
            assert fact["labels"][value].strip()


@pytest.mark.parametrize("widths", [(2, 3, 2, 3), (3, 2, 3, 2)])
def test_checked_expansions(synthetic_ct, tmp_path, widths):
    spec, plan = plan_for("1111", widths)
    seed = synthetic_mask(tmp_path)
    mapping = {}
    # Shift each cuboid independently to detect swapped inputs.
    sources = ("GTV", "Rectum", "Bladder", "Urethra")
    for i, name in enumerate(sources):
        img = nib.load(seed)
        path = tmp_path / f"{name}.nii.gz"
        nib.save(nib.Nifti1Image(np.roll(np.asarray(img.dataobj), 3*i, axis=0), img.affine), path)
        mapping[name] = str(path)
    masks = tmp_path / "supplied.json"
    masks.write_text(json.dumps(mapping))
    supplied = tmp_path / "supplied.dcm"
    subprocess.run([sys.executable, ROOT / "convert_masks_validate_rtstruct.py", "--dicom", synthetic_ct,
                    "--model-input", seed, "--masks-json", masks, "--output", supplied], check=True)
    output, raw, stdout = synthetic_run(synthetic_ct, tmp_path, spec, "--rtstruct", supplied)
    gate = json.loads(stdout.splitlines()[-1])
    assert gate["valid"] and gate["rois"] == 7
    result = json.loads(raw)
    assert result["spec_sha256"] == plan["spec_sha256"]
    items = {item["name"]: item for item in result["structures"]}
    ds = pydicom.dcmread(output / "targets.rtstruct.dcm")
    assert set(items) == {roi.ROIName for roi in ds.StructureSetROISequence} == ORGANS | set(OUTPUTS)
    x, y, z = np.indices((32, 32, 12))
    for name, item in items.items():
        assert item["outcome"] == "constructed"
        assert gate["physical_roundtrip"][name]["roundtrip_dice"] == 1
        i = sources.index(name) if name in ORGANS else OUTPUTS.index(name)
        r = 0 if name in ORGANS else widths[i]
        lo, hi = 6 + 3*i, 13 + 3*i
        # LPS slice centres are 2 mm apart.
        dz = 2 * (r // 2)
        assert item["bounds_lps_mm"] == [[lo-r, 8-r, 8-dz], [hi+r, 12+r, 14+dz]]
        dx = np.maximum(0, np.maximum(lo-x, x-hi))
        dy = np.maximum(0, np.maximum(8-y, y-12))
        depth = 2 * np.maximum(0, np.maximum(4-z, z-7))
        expected = dx**2 + dy**2 + depth**2 <= r**2
        np.testing.assert_array_equal(nib.load(output / item["mask"]).dataobj, expected)
