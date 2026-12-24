"""Global Harmonization Group pelvic organs. Synthetic CT and contours only."""
from itertools import chain, combinations, product
import json
import os
import re
from pathlib import Path
import subprocess
import sys

import nibabel as nib
import numpy as np
import pydicom
import pytest

from guideline_registry import currency_state, validate_protocol
from guideline_registry.protocol_schema import read_json
from guideline_registry.protocol_validation import validate_structure
from guideline_registry.resolver import resolve_validated
from guideline_registry.source_sections import clinician_locator
from guideline_registry.quotations import read_protocol
from quotation_texts import needs_texts
from test_target_export import synthetic_mask

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "guidelines"
ID = "pelvic-oar-ghg-2020"
PROTOCOL = read_protocol(DATA / "protocols" / f"{ID}.json")
ORGANS = {entry["name"]: entry for entry in PROTOCOL["organs_at_risk"].values()}
SOURCES = read_json(DATA / "sources.json")
CURRENCY = currency_state("2026-12-24", data=DATA)
REPORT = validate_structure(PROTOCOL, SOURCES, CURRENCY)
RULES = next((path for path in (
    *([Path(os.environ["GUIDELINE_RULES_DIR"])] if "GUIDELINE_RULES_DIR" in os.environ else []),
    *(parent / "guideline_rules" for parent in (ROOT, *ROOT.parents))
) if (path / "mirm.json").is_file()), None)

ALWAYS = {"Bladder", "CaudaEquina", "FemurHeadNeck_L", "FemurHeadNeck_R", "Genitals",
          "Rectum", "Ureter_L", "Ureter_R", "Urethra"}
SEX = {
    "male": {"PenileBulb", "Testis_L", "Testis_R", "Urethra_Prostatc"},
    "female": {"Ovary_L", "Ovary_R"},
}
BOWEL = {
    "bowel": "Bowel",
    "bowel_large": "Bowel_Large",
    "bowel_small": "Bowel_Small",
    "jejunum_ileum": "Jejunum_Ileum",
    "colon_sigmoid": "Colon_Sigmoid",
    "canal_anal": "Canal_Anal",
    "bowel_space": "Spc_Bowel",
}
PLEXUS = {
    "together": {"LumbSacPlexs"},
    "separate": {"LumbSacPlex_L", "LumbSacPlex_R"},
}
MASKS = {
    "Bladder": ("total", "urinary_bladder"),
    "Bowel_Large": ("total", "colon"),
    "Colon_Sigmoid": ("cads_open_556_rt_oars", "sigmoid"),
    "FemurHeadNeck_L": ("total", "femur_left"),
    "FemurHeadNeck_R": ("total", "femur_right"),
    "Jejunum_Ileum": ("total", "small_bowel"),
    "Rectum": ("cads_open_556_rt_oars", "rectum"),
}
QUESTIONS = {
    "sex": "What is the patient's sex?",
    "bowel_structures": "Which bowel structures will be contoured?",
    "plexus_sides": "Will the lumbosacral plexus be one structure or one for each side?",
}
SUBSETS = [list(c) for c in chain.from_iterable(combinations(BOWEL, n) for n in range(len(BOWEL) + 1))]


def resolve_case(**answers):
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0", protocol_id=ID, facts=answers)
    return resolve_validated(PROTOCOL, case, SOURCES, CURRENCY, REPORT)


def states(plan):
    entries = plan["organs_at_risk"].values()
    return {status: {e["name"] for e in entries if e["status"] == status}
            for status in ("included", "excluded", "unresolved")}


def instructions(name):
    return " ".join(rule["reason"] for rule in ORGANS[name]["rules_not_executed"])


def advice(name):
    return " ".join(item["text"] for item in ORGANS[name].get("advice", []))


@needs_texts
@pytest.mark.skipif(RULES is None, reason="Private quotation index with mirm.json absent")
def test_index():
    report = validate_protocol(PROTOCOL, rules_dir=RULES)
    for key in ("manual_evidence", "qualified_distances", "clip_borders", "zero_distances"):
        assert report[key] == []


def test_structures():
    assert PROTOCOL["volumes"] == [] and PROTOCOL["parameters"] == {}
    assert set(ORGANS) == ALWAYS.union(*SEX.values(), BOWEL.values(), *PLEXUS.values())
    for name, organ in ORGANS.items():
        if name in MASKS:
            assert (organ["source"]["task"], organ["source"]["roi"]) == MASKS[name]
            assert organ["definition_match"] == "approximation"
        else:
            assert organ["definition_match"] == "unavailable" and "source" not in organ


def test_every_complete_assignment():
    for sex, chosen, plexus in product(SEX, SUBSETS, PLEXUS):
        spec, plan = resolve_case(sex=sex, bowel_structures=chosen, plexus_sides=plexus)
        expected = ALWAYS | SEX[sex] | {BOWEL[key] for key in chosen} | PLEXUS[plexus]
        found = states(plan)
        assert found["included"] == expected, (sex, chosen, plexus)
        assert found["excluded"] == set(ORGANS) - expected
        assert plan["unknown_facts"] == {}
        assert {s["name"] for s in spec["structures"]} == expected & MASKS.keys()
        for entry in plan["organs_at_risk"].values():
            if entry["status"] == "included" and entry["name"] not in MASKS:
                assert entry["state"] == "to be drawn manually"


@pytest.mark.parametrize("fact,waiting", [
    ("sex", SEX["male"] | SEX["female"]),
    ("bowel_structures", set(BOWEL.values())),
    ("plexus_sides", PLEXUS["together"] | PLEXUS["separate"]),
])
def test_one_open_question(fact, waiting):
    answers = dict(sex="male", bowel_structures=["bowel"], plexus_sides="together")
    del answers[fact]
    _, plan = resolve_case(**answers)
    assert states(plan)["unresolved"] == waiting
    assert {key: value["question"] for key, value in plan["unknown_facts"].items()} == {fact: QUESTIONS[fact]}


def test_nothing_answered():
    spec, plan = resolve_case()
    assert {key: value["question"] for key, value in plan["unknown_facts"].items()} == QUESTIONS
    found = states(plan)
    assert found["included"] == ALWAYS and not found["excluded"]
    assert {s["name"] for s in spec["structures"]} == ALWAYS & MASKS.keys()


def test_questions_and_labels():
    facts = PROTOCOL["facts"]
    assert {key: fact["question"] for key, fact in facts.items()} == QUESTIONS
    # The paper leaves the choice of bowel structures and of plexus sides to the investigator.
    assert {key for key, fact in facts.items() if fact.get("kind") == "policy"} == {"bowel_structures", "plexus_sides"}
    for fact in facts.values():
        assert set(fact["labels"]) == set(fact["values"])
        assert all(label.strip() for label in fact["labels"].values())
        assert len(set(fact["labels"].values())) == len(fact["values"])
    # Two choices add the part that their name leaves out.
    assert "duodenum" in facts["bowel_structures"]["labels"]["bowel_small"]
    assert "sigmoid" in facts["bowel_structures"]["labels"]["bowel_large"]


@pytest.mark.parametrize("name,terms", [
    ("Bladder", ["base to its dome", "outer bladder wall"]),
    ("Bowel", ["duodenum, jejunum and ileum", "Start at the pylorus", "Stop at the recto-sigmoid junction", "contents",
               "small bowel can lie in the lower pelvis"]),
    ("Bowel_Large", ["caecum", "Start at the ileocaecal junction", "Stop at the recto-sigmoid junction", "contents"]),
    ("Bowel_Small", ["duodenum", "Start at the pylorus", "Stop at the ileocaecal junction",
                     "small bowel can lie in the lower pelvis", "contents"]),
    ("Canal_Anal", ["anorectal junction", "perirectal fat", "levator", "puborectalis", "anal verge", "sphincter"]),
    ("CaudaEquina", ["thecal sac", "usually at the level of the L1–2", "usually at the lower limit of the first sacral",
                     "S2 or beyond"]),
    ("Colon_Sigmoid", ["descending colon", "left iliac crest", "approximately at the S3", "contents"]),
    ("Genitals", ["clitoris", "mons pubis", "scrotum", "perineal body", "inguinal creases",
                  "Midway through the symphysis"]),
    ("Jejunum_Ileum", ["ligament of Treitz", "upper border of the L2", "ileocaecal junction", "contents"]),
    ("PenileBulb", ["bulbous spongiosum", "immediately below the genitourinary diaphragm", "Do not continue into the shaft"]),
    ("Rectum", ["rectosigmoid flexure", "approximately at the S3", "anorectal junction", "perirectal fat", "levator",
                "puborectalis"]),
    ("Spc_Bowel", ["pylorus", "recto-sigmoid junction", "side walls", "Include the pelvis below", "liver", "spleen",
                   "pancreas", "stomach", "kidneys", "ureters", "bladder", "reproductive organs", "major vessels",
                   "muscles"]),
    ("Urethra", ["bladder neck", "external urethral orifice", "T2-weighted MRI", "muscle layers"]),
    ("Urethra_Prostatc", ["limits of the gland", "T2-weighted MRI", "muscle layers"]),
    *((f"FemurHeadNeck_{s}", ["ball of the femur", "neck", "greater trochanter",
                              "Stop at the lower limit of the lesser trochanter", "bone windows"]) for s in "LR"),
    *((f"Testis_{s}", ["tunica vaginalis", "epididymis", "Leave out the spermatic cord"]) for s in "LR"),
    *((f"Ureter_{s}", ["medial side of the kidney", "psoas", "bifurcation of the common iliac artery", "ischial spine",
                       "posterolateral wall of the bladder", "fibromuscular"]) for s in "LR"),
    *((name, ["Start at the L4 nerve root", "Stop at the uppermost part of the femoral neck", "sacroiliac joint",
              "first sacral foramen", "piriformis", "greater sciatic foramen", "obturator internus", "gluteus maximus",
              "1–2 cm"]) for name in ("LumbSacPlexs", "LumbSacPlex_L", "LumbSacPlex_R")),
])
def test_borders(name, terms):
    text = instructions(name)
    assert [term for term in terms if term not in text] == []


def test_sides():
    for name in ORGANS:
        if name.endswith(("_L", "_R")):
            word, other = ("left", "right") if name.endswith("_L") else ("right", "left")
            assert word in instructions(name) and other not in instructions(name)
    # Only the sigmoid is named over the left ovary, only the caecal region beside the right one.
    assert "sigmoid" in instructions("Ovary_L") and "caecum" not in instructions("Ovary_L")
    assert "caecum" in instructions("Ovary_R") and "sigmoid" not in instructions("Ovary_R")


def test_optional_statements_stay_optional():
    assert "may be used" in advice("Canal_Anal") and "marker" not in instructions("Canal_Anal")
    assert "Consider MRI" in advice("Genitals") and "MRI" not in instructions("Genitals")
    for name in ("Ovary_L", "Ovary_R", "Ureter_L", "Ureter_R"):
        assert "may be used for dose reporting" in advice(name)
    assert "9–10 mm" in advice("PenileBulb") and "9–10 mm" not in instructions("PenileBulb")
    assert "does not mention the rectum" in advice("Spc_Bowel")


def test_figure_follows_the_bowel_choice():
    _, plan = resolve_case(sex="female", bowel_structures=["bowel_small"], plexus_sides="together")
    assert plan["visual_references"] == ["Figure_6"]
    _, plan = resolve_case(sex="female", bowel_structures=[], plexus_sides="together")
    assert plan["visual_references"] == []


def test_reader_text_and_places():
    def check(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "locator":
                    place = clinician_locator(item)
                    assert ".txt" not in place and "text L" not in place
                elif key != "quote":
                    check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        elif isinstance(value, str):
            assert not re.search(r"\bL\d{2,}|\blines?\s+\d+|—|\.txt", value, re.I), value

    check(PROTOCOL)
    check(resolve_case(sex="male", bowel_structures=list(BOWEL), plexus_sides="separate")[1])


def test_checked_export(synthetic_ct, tmp_path):
    spec, plan = resolve_case(sex="male", bowel_structures=list(BOWEL), plexus_sides="together")
    model = synthetic_mask(tmp_path)
    image = nib.load(model)
    masks, expected = {}, {}
    for offset, (name, (task, roi)) in enumerate(MASKS.items()):
        data = np.roll(np.asarray(image.dataobj), offset, axis=0)
        path = tmp_path / f"{name}.nii.gz"
        nib.save(nib.Nifti1Image(data, image.affine), path)
        masks.setdefault(task, {})[roi] = path.name
        expected[name] = data
    mapping, path = tmp_path / "masks.json", tmp_path / "spec.json"
    mapping.write_text(json.dumps(masks))
    path.write_text(json.dumps(spec))
    run = subprocess.run([sys.executable, ROOT / "build_targets.py", "--spec", path,
                          "--dicom", synthetic_ct, "--model-input", model, "--masks-json", mapping,
                          "--output-dir", tmp_path], capture_output=True, text=True, check=True)
    gate = json.loads(run.stdout.splitlines()[-1])
    assert gate["valid"] and gate["rois"] == len(expected)
    assert all(v["roundtrip_dice"] == 1 for v in gate["physical_roundtrip"].values())
    result = read_json(tmp_path / "target_result.json")
    assert result["spec_sha256"] == plan["spec_sha256"]
    assert {s["name"] for s in result["structures"]} == set(expected)
    for entry in result["structures"]:
        assert entry["outcome"] == "constructed"
        mask = nib.load(tmp_path / entry["mask"])
        np.testing.assert_allclose(mask.affine, image.affine)
        np.testing.assert_array_equal(np.asarray(mask.dataobj), expected[entry["name"]])
    ds = pydicom.dcmread(tmp_path / "targets.rtstruct.dcm")
    types = {v.ReferencedROINumber: v.RTROIInterpretedType for v in ds.RTROIObservationsSequence}
    assert {r.ROIName: types[r.ROINumber] for r in ds.StructureSetROISequence} == dict.fromkeys(expected, "ORGAN")
    assert all(r.ROIDescription == "Partial: manual editing required" for r in ds.StructureSetROISequence)
    names = {r.ROINumber: r.ROIName for r in ds.StructureSetROISequence}
    assert len(ds.ROIContourSequence) == len(expected)
    for roi in ds.ROIContourSequence:
        points = np.concatenate([np.array(c.ContourData, float).reshape(-1, 3) for c in roi.ContourSequence])
        x = 6 + list(MASKS).index(names[roi.ReferencedROINumber])
        # DICOM patient coordinates in mm at the outer voxel centres: left, posterior, superior.
        np.testing.assert_allclose(points.min(axis=0), [x, 8, 8])
        np.testing.assert_allclose(points.max(axis=0), [x + 7, 12, 14])
