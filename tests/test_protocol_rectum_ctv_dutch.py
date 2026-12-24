"""Dutch rectal delineation guideline, LPRGE consensus 2023. Synthetic facts and cuboids only."""
from itertools import product
import json
import os
from pathlib import Path
from random import Random
import re
import subprocess
import sys

import nibabel as nib
import numpy as np
import pydicom
import pytest

from guideline_registry import currency_state, resolve, validate_protocol
from guideline_registry.conditions import leaves
from guideline_registry.protocol_schema import check_schema, read_json
from guideline_registry.quotations import read_protocol
from quotation_texts import needs_texts
from test_target_export import synthetic_mask, synthetic_run

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "guidelines"
ID = "rectum-ctv-dutch-2023"
P = read_protocol(DATA / "protocols" / f"{ID}.json")
SOURCES = read_json(DATA / "sources.json")
VOCAB = read_json(DATA / "facts.json")
CURRENCY = currency_state("2026-12-24", data=DATA)
RULES = next((d for d in (
    *([Path(os.environ["GUIDELINE_RULES_DIR"])] if "GUIDELINE_RULES_DIR" in os.environ else []),
    *(p / "guideline_rules" for p in (ROOT, *ROOT.parents)),
) if (d / "dutchm.json").is_file()), None)
VOLUMES = {v["name"]: v for v in P["volumes"]}
U = "unknown"

# Structures each question can change. Every other structure is always included.
ANTERIOR = ("below_reflection", "sphincter_infiltration", "fossa_infiltration", "ct4", "n2", "posterior_nodes",
            "anterior_nodes", "abdominal_nodes", "inguinal_nodes", "other_nodes", "anterior_indication")
DEPENDENCIES = {
    "CTV_Tumour": ("mrf_threatened", "above_mesorectum"),
    "CTV_Mesorectum": (),
    "CTV_Presacral": (),
    "CTV_PN_Margin": ("presacral_nodes",),
    "CTV_Post_Lat": (),
    "CTV_Post_Margin": ("posterior_nodes",),
    "CTV_Ant_Lat": ANTERIOR,
    "CTV_Ant_Margin": ANTERIOR,
    "CTV_Sphincter": ("anus_extension", "sphincter_infiltration", "fossa_infiltration"),
    "CTV_IRF": ("sphincter_infiltration", "fossa_infiltration"),
    "CTV_Abd_PS": ("abdominal_nodes",),
    "CTV_Inguinal": ("inguinal_nodes",),
    "CTV_IN_Margin": ("inguinal_nodes",),
}
BUILT = {"CTV_PN_Margin": "partial", "CTV_Post_Margin": "partial", "CTV_Ant_Margin": "partial",
         "CTV_IRF": "full", "CTV_Abd_PS": "partial", "CTV_IN_Margin": "partial"}
DOMAINS = {k: f.get("values", [False, True]) for k, f in P["facts"].items()}
BASE = {k: d[0] for k, d in DOMAINS.items()}
IN, OUT, RULE = "included", "not indicated by the answers given", "excluded by rule"


def expected(f):
    """State of each structure for complete answers, written from the text of the guideline."""
    invaded = f["sphincter_infiltration"] != "none"
    # Indication line of the area and Table 1 of the paper.
    line = f["below_reflection"] and (invaded or f["n2"] or f["ct4"] or f["posterior_nodes"])
    # Indication table of the appendix and the methods section of the paper ("only in cases ...").
    table = (f["below_reflection"] and (invaded or f["n2"] or f["ct4"] or f["posterior_nodes"]
                                        or f["anterior_nodes"] or f["other_nodes"])
             or f["abdominal_nodes"] or f["inguinal_nodes"] or invaded or f["fossa_infiltration"])
    anterior = RULE if not table else IN if line or f["anterior_indication"] == "table" else OUT
    tumour = {(False, False): OUT, (True, False): "mrf", (False, True): "above", (True, True): "both"}[
        f["mrf_threatened"], f["above_mesorectum"]]
    sphincter = {"none": "internal_only", "internal": "both_sphincters", "external": "with_fossa"}[
        f["sphincter_infiltration"]] if f["anus_extension"] or invaded or f["fossa_infiltration"] else OUT
    shown = lambda key: IN if f[key] else OUT
    return {
        "CTV_Tumour": tumour, "CTV_Mesorectum": IN, "CTV_Presacral": IN, "CTV_Post_Lat": IN,
        "CTV_PN_Margin": shown("presacral_nodes"), "CTV_Post_Margin": shown("posterior_nodes"),
        "CTV_Ant_Lat": anterior,
        # A missing obturator node excludes the margin even where the area itself is excluded by rule.
        "CTV_Ant_Margin": IN if anterior == IN and f["anterior_nodes"] else RULE if anterior == RULE else OUT,
        "CTV_Sphincter": sphincter,
        "CTV_IRF": IN if f["sphincter_infiltration"] == "external" or f["fossa_infiltration"] else OUT,
        "CTV_Abd_PS": shown("abdominal_nodes"),
        "CTV_Inguinal": shown("inguinal_nodes"), "CTV_IN_Margin": shown("inguinal_nodes"),
    }


def plan(facts):
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0", protocol_id=ID, facts=facts)
    spec, result = resolve(P, case, SOURCES, CURRENCY, vocabulary=VOCAB)
    check_schema(result, "target-plan")
    assert result["evidence_verification"]["status"] == "verified"
    return spec, result


def state(volume):
    if volume["status"] == "unresolved":
        return U
    return volume["state"] if volume["status"] == "excluded" else volume.get("variant", IN)


def volume(result, name):
    return next(v for v in result["volumes"] if v["name"] == name)


@needs_texts
@pytest.mark.skipif(RULES is None, reason="Private quotation index with dutchm.json absent")
def test_index():
    report = validate_protocol(P, rules_dir=RULES)
    assert report["evidence_verification"]["quotations_verified_this_run"]
    for key in ("notes", "zero_distances", "clip_borders"):
        assert report[key] == []
    assert {m["volume"]: m["reason_code"] for m in report["manual_evidence"]} == dict.fromkeys(
        ("CTV_PN_Margin", "CTV_Post_Margin", "CTV_Ant_Margin", "CTV_IN_Margin"), "negation_not_applicable")
    assert {(d["volume"], d["qualifier"], d["value_mm"]) for d in report["qualified_distances"]} == {
        (name, "minimum", 5) for name in BUILT if name != "CTV_IRF"}
    # Six built structures, six distances. The fossa distance carries no bound word.
    assert {r["volume"] for r in report["review_sheet"]} == set(BUILT)
    assert next(r for r in report["review_sheet"] if r["volume"] == "CTV_IRF")["encoded"] == {"value": 1, "unit": "cm"}


def test_every_question_belongs_to_a_structure():
    assert set(VOLUMES) == set(DEPENDENCIES)
    assert {k for keys in DEPENDENCIES.values() for k in keys} == set(P["facts"])
    for name, item in VOLUMES.items():
        used = {k for _, k, _ in leaves(item["include_when"])}
        used |= {k for v in item.get("variants", []) for _, k, _ in leaves(v["when"])}
        assert used == set(DEPENDENCIES[name]), name


def test_every_complete_assignment():
    from guideline_registry.resolver import _decision
    counts = {}
    for name, item in VOLUMES.items():
        keys = DEPENDENCIES[name]
        for count, values in enumerate(product(*(DOMAINS[k] for k in keys)), 1):
            facts = dict(BASE, **dict(zip(keys, values)))
            _, decision = _decision(item, facts, True)
            assert not decision["unknown_facts"]
            want = expected(facts)[name]
            assert decision["status"] == ("excluded" if want in (OUT, RULE) else "included"), (name, facts)
            if want not in (OUT, RULE):
                assert decision.get("variant", IN) == want
                assert decision["constructibility"] == BUILT.get(name, "none")
                assert bool(decision["rules_not_executed"]) == (name != "CTV_IRF")
        counts[name] = count
    assert counts == dict(CTV_Tumour=4, CTV_Mesorectum=1, CTV_Presacral=1, CTV_PN_Margin=2, CTV_Post_Lat=1,
                          CTV_Post_Margin=2, CTV_Ant_Lat=3072, CTV_Ant_Margin=3072, CTV_Sphincter=12, CTV_IRF=6,
                          CTV_Abd_PS=2, CTV_Inguinal=2, CTV_IN_Margin=2)


def test_complete_and_partial_plans():
    rng = Random(39971233)
    partial = 0
    for index in range(60):
        facts = {k: rng.choice(d) for k, d in DOMAINS.items()}
        open_questions = rng.sample(sorted(DOMAINS), index % 4)
        partial += bool(open_questions)
        completions = [expected(dict(facts, **dict(zip(open_questions, values))))
                       for values in product(*(DOMAINS[k] for k in open_questions))]
        _, result = plan(dict(facts, **dict.fromkeys(open_questions, U)))
        assert result["enumeration"]["limit_reached"] == []
        for v in result["volumes"]:
            states = {c[v["name"]] for c in completions}
            if len(states) == 1:
                assert state(v) in states | ({RULE, OUT} if states <= {RULE, OUT} else set()), (v["name"], facts)
            elif not states <= {RULE, OUT}:
                assert state(v) == U, (v["name"], facts)
                assert set(v["unknown_facts"]) <= set(open_questions)
                assert v["unknown_facts"]
    assert partial == 45


def test_nothing_answered():
    for facts in ({}, dict.fromkeys(DOMAINS, U)):
        spec, result = plan(facts)
        assert spec is None
        assert {k: q["question"] for k, q in result["unknown_facts"].items()} == {
            k: f["question"] for k, f in P["facts"].items()}
        for v in result["volumes"]:
            assert v["status"] == ("unresolved" if DEPENDENCIES[v["name"]] else "included")
            assert set(v["unknown_facts"]) == set(DEPENDENCIES[v["name"]])


@pytest.mark.parametrize("answers,asked", [
    ({"below_reflection": True}, False),  # Neither list applies.
    ({"below_reflection": True, "n2": True}, False),  # Both lists apply.
    ({"below_reflection": True, "ct4": True}, False),
    ({"below_reflection": True, "posterior_nodes": True}, False),
    ({"below_reflection": True, "sphincter_infiltration": "internal"}, False),
    ({"n2": True, "ct4": True, "posterior_nodes": True, "anterior_nodes": True, "other_nodes": True}, False),
    ({"below_reflection": True, "anterior_nodes": True}, True),  # The lists differ from here on.
    ({"below_reflection": True, "other_nodes": True}, True),
    ({"abdominal_nodes": True}, True),
    ({"inguinal_nodes": True}, True),
    ({"sphincter_infiltration": "internal"}, True),
    ({"sphincter_infiltration": "external"}, True),
    ({"below_reflection": True, "fossa_infiltration": True}, True),
])
def test_two_lists_of_indications(answers, asked):
    facts = dict(BASE, **answers)
    states = {}
    for reading in ("text", "table", U):
        _, result = plan(dict(facts, anterior_indication=reading))
        states[reading] = volume(result, "CTV_Ant_Lat")["status"]
        assert ("anterior_indication" in result["source_conflicts"]) == asked
        assert ("anterior_indication" in result["unanswered_not_needed"]) == (reading == U and not asked)
    if asked:
        assert states == {"text": "excluded", "table": "included", U: "unresolved"}
    else:
        assert len(set(states.values())) == 1 and states[U] != "unresolved"


def test_only_in_the_methods_section_is_a_restriction():
    _, result = plan(dict(BASE, below_reflection=True))
    for name in ("CTV_Ant_Lat", "CTV_Ant_Margin"):
        entry = volume(result, name)
        assert entry["state"] == RULE
        assert {r["rule_id"] for r in entry["restriction_refs"]} == {"dutch-020"}
    _, result = plan(dict(BASE, below_reflection=True, anterior_nodes=True, anterior_indication="text"))
    assert volume(result, "CTV_Ant_Lat")["state"] == OUT


def test_consider_and_can_keep_their_strength():
    for name in ("CTV_Abd_PS", "CTV_Inguinal", "CTV_IN_Margin"):
        texts = [a["text"] for a in VOLUMES[name]["advice"]]
        assert any("only asks to consider" in t for t in texts), name
    for name in ("CTV_Presacral", "CTV_Post_Lat"):
        cranial, = [r["reason"] for r in VOLUMES[name]["rules_not_executed"] if r["reason"].startswith("Cranial")]
        assert "at least 5 mm above the highest pathological node" in cranial
        assert "can be lowered" in cranial
        assert all(t in cranial for t in ("not locally advanced", "less than 10 cm from the anus", "N0"))


def test_one_instruction_for_each_printed_border():
    borders = ("Cranial", "Caudal", "Ventral", "Dorsal", "Lateral")
    for name in ("CTV_Mesorectum", "CTV_Presacral", "CTV_Post_Lat", "CTV_Ant_Lat", "CTV_Inguinal"):
        reasons = [r["reason"] for r in VOLUMES[name]["rules_not_executed"]]
        wanted = borders + (("Medial",) if name in ("CTV_Post_Lat", "CTV_Ant_Lat", "CTV_Inguinal") else ())
        for border in wanted:
            assert sum(r.startswith(border + " border: ") for r in reasons) == 1, (name, border)


def reader_text(node, key=""):
    if isinstance(node, dict):
        for k, v in node.items():
            if k not in ("rule_refs", "clauses"):
                yield from reader_text(v, k)
    elif isinstance(node, list):
        for v in node:
            yield from reader_text(v, key)
    elif isinstance(node, str):
        yield node


def test_reader_facing_text():
    for text in reader_text(P):
        assert not re.search(r"\bL\d+\b|\.txt|—|\[2018", text), text
    for name, fact in P["facts"].items():
        if fact["type"] == "enum":
            labels = fact.get("labels") or {k: r["label"] for k, r in fact["readings"].items()}
            assert labels.keys() == set(fact["values"]) and all(labels.values()), name
    assert all(len(name) <= 16 for name in VOLUMES)
    assert P["parameters"] == {}


def test_figures_to_consult_follow_the_included_areas():
    lateral = {"appendix_1_figure_1", "appendix_1_figure_2", "paper_figure_3", "paper_table_1"}
    _, result = plan(dict(BASE, below_reflection=True))
    assert set(result["visual_references"]) == lateral
    _, result = plan(dict(BASE, below_reflection=True, n2=True))
    assert set(result["visual_references"]) == lateral | {"appendix_1_figure_3"}


# Voxel boxes of the supplied contours as (x, y, slice) half-open ranges. Voxels are 1 x 1 x 2 mm.
BOXES = {
    "GTV": ((14, 17), (13, 16), (6, 7)), "Sphincter": ((14, 18), (15, 18), (5, 7)),
    "Nodes_PN": ((8, 12), (20, 24), (5, 7)), "Nodes_Post": ((20, 24), (18, 21), (4, 6)),
    "Nodes_Ant": ((21, 24), (9, 12), (5, 8)), "Nodes_Abd_PS": ((13, 17), (18, 22), (6, 9)),
    "Nodes_IN": ((7, 10), (7, 10), (3, 5)),
}
CONSTRUCTED = {"CTV_PN_Margin": (("Nodes_PN",), 5), "CTV_Post_Margin": (("Nodes_Post",), 5),
               "CTV_Ant_Margin": (("Nodes_Ant",), 5), "CTV_IRF": (("GTV", "Sphincter"), 10),
               "CTV_Abd_PS": (("Nodes_Abd_PS",), 5), "CTV_IN_Margin": (("Nodes_IN",), 5)}


def test_built_margins_reach_a_checked_rtstruct(synthetic_ct, tmp_path):
    spec, result = plan(dict(
        BASE, below_reflection=True, sphincter_infiltration="external", presacral_nodes=True, posterior_nodes=True,
        anterior_nodes=True, abdominal_nodes=True, inguinal_nodes=True))
    assert {s["name"] for s in spec["structures"]} == set(CONSTRUCTED)
    model = synthetic_mask(tmp_path)
    affine, shape = nib.load(model).affine, nib.load(model).shape
    masks = {}
    for roi, box in BOXES.items():
        data = np.zeros(shape, dtype=np.uint8)
        data[tuple(slice(*edge) for edge in box)] = 1
        nib.save(nib.Nifti1Image(data, affine), tmp_path / f"{roi}.nii.gz")
        masks[roi] = str(tmp_path / f"{roi}.nii.gz")
    mapping = tmp_path / "supplied.json"
    mapping.write_text(json.dumps(masks))
    supplied = tmp_path / "supplied.dcm"
    subprocess.run([sys.executable, ROOT / "convert_masks_validate_rtstruct.py", "--dicom", synthetic_ct,
                    "--model-input", model, "--masks-json", mapping, "--output", supplied], check=True)
    output, raw, stdout = synthetic_run(synthetic_ct, tmp_path, spec, "--rtstruct", supplied)
    gate = json.loads(stdout.splitlines()[-1])
    assert gate["valid"] and gate["rois"] == len(CONSTRUCTED)
    built = json.loads(raw)
    assert built["spec_sha256"] == result["spec_sha256"]
    x, y, z = np.indices(shape)
    for item in built["structures"]:
        rois, margin = CONSTRUCTED[item["name"]]
        assert item["outcome"] == "constructed"
        assert gate["physical_roundtrip"][item["name"]]["roundtrip_dice"] == 1
        want = np.zeros(shape, bool)
        for roi in rois:
            (x0, x1), (y0, y1), (z0, z1) = BOXES[roi]
            dx, dy = np.maximum(0, np.maximum(x0 - x, x - x1 + 1)), np.maximum(0, np.maximum(y0 - y, y - y1 + 1))
            dz = 2 * np.maximum(0, np.maximum(z0 - z, z - z1 + 1))
            want |= dx**2 + dy**2 + dz**2 <= margin**2
        np.testing.assert_array_equal(nib.load(output / item["mask"]).dataobj, want)
        # Reach in each direction: right, anterior, inferior, then left, posterior, superior. Slices lie 2 mm apart.
        low, high = ([f(BOXES[r][axis][end] for r in rois) for axis in range(3)] for f, end in ((min, 0), (max, 1)))
        reach = margin // 2 * 2
        assert item["bounds_lps_mm"] == [
            [low[0] - margin, low[1] - margin, 2 * low[2] - reach],
            [high[0] - 1 + margin, high[1] - 1 + margin, 2 * (high[2] - 1) + reach]]
    ds = pydicom.dcmread(output / "targets.rtstruct.dcm")
    kinds = {o.ReferencedROINumber: o.RTROIInterpretedType for o in ds.RTROIObservationsSequence}
    assert set(kinds.values()) == {"CTV"}
    described = {r.ROIName: getattr(r, "ROIDescription", "") for r in ds.StructureSetROISequence}
    assert set(described) == set(CONSTRUCTED)
    for name, text in described.items():
        assert ("Partial: manual editing required" in text) == (BUILT[name] == "partial"), name
