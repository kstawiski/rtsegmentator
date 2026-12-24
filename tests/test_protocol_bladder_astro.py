"""ASTRO bladder targets. All contours require manual delineation."""
from itertools import product
import os
from pathlib import Path
import re

import pytest

from guideline_registry import currency_state, resolve, validate_protocol
from guideline_registry.conditions import leaves
from guideline_registry.protocol_schema import read_json
from guideline_registry.quotations import read_protocol
from quotation_texts import needs_texts
from guideline_registry.resolver import _decision

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "guidelines"
ID = "bladder-astro-2026"
P = read_protocol(DATA / "protocols" / f"{ID}.json")
RULES = next((d for d in [
    *([Path(os.environ["GUIDELINE_RULES_DIR"])] if "GUIDELINE_RULES_DIR" in os.environ else []),
    *(parent / "guideline_rules" for parent in (ROOT, *ROOT.parents)),
] if (d / "astrom.json").is_file()), None)
DOMAINS = {key: fact.get("values", (False, True)) for key, fact in P["facts"].items()}
SOURCES = read_json(DATA / "sources.json")
CURRENCY = currency_state("2026-12-16", data=DATA)


def plan(**facts):
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                protocol_id=ID, facts=facts)
    spec, result = resolve(P, case, SOURCES, CURRENCY)
    assert spec is None
    assert all(not v["outputs"] for v in result["volumes"])
    return result


@needs_texts
@pytest.mark.skipif(RULES is None, reason="Private ASTRO quotation index absent")
def test_index():
    report = validate_protocol(P, rules_dir=RULES)
    assert report["notes"] == report["manual_evidence"] == report["qualified_distances"] == []


def expected(f):
    intact = f["course"] in ("n0", "npos")
    metastatic = f["course"] in ("low", "high")
    post = f["course"] == "post"
    pelvis = post and (f["pathology"] or f["positive_margin"] or f["residual"])
    optional = not f["positive_margin"] and (f["neobladder"] or f["bowel_risk"])
    return {
        "WholeBladder": intact,
        "BladderBoost": intact and f["partial_boost"],
        "Prostate": intact and f["male"] and f["extension"] != "neither",
        "ProxUrethra": intact and (f["extension"] == "table" or
                                  (not f["male"] and f["extension"] == "trigone")),
        "ElectiveNodes": f["course"] == "n0" and f["elective"],
        "NodalBoost": f["course"] in ("npos", "nodal"),
        "CystectomyBed": pelvis and not f["prior_prostate"] and not (optional and f["nodes_only"]),
        "PelvicNodes": pelvis,
        "ResidualDisease": post and f["residual"],
        "GrossDisease": f["course"] == "local",
        "BladderLocal": f["course"] == "high" and f["local_symptoms"],
        "BladderConsol": f["course"] == "low" and f["response"],
        "MetastaticSites": f["course"] == "low",
        "SymptomaticMets": metastatic and f["palliation"],
    }


def test_all_assignments():
    # Cache each distinct decision on the facts read by its condition.
    decisions = {}
    for volume in P["volumes"]:
        assert volume["constructibility"] == "none" and not volume["steps"]
        keys = sorted({key for _, key, _ in leaves(volume["include_when"])})
        states = {}
        for values in product(*(DOMAINS[key] for key in keys)):
            _, decision = _decision(volume, dict(zip(keys, values)), True)
            assert decision["status"] in ("included", "excluded")
            states[values] = decision["status"] == "included"
        decisions[volume["name"]] = keys, states
    for values in product(*DOMAINS.values()):
        facts = dict(zip(DOMAINS, values))
        assert {name: states[tuple(facts[k] for k in keys)]
                for name, (keys, states) in decisions.items()} == expected(facts)


def reader_strings(obj):
    if isinstance(obj, dict):
        for key, item in obj.items():
            if key not in ("rule_refs", "quote", "locator"):
                yield from reader_strings(item)
    elif isinstance(obj, list):
        for item in obj:
            yield from reader_strings(item)
    elif isinstance(obj, str):
        yield obj


def test_questions_and_labels():
    empty = plan()
    assert {k: v["question"] for k, v in empty["unknown_facts"].items()} == {
        k: f["question"] for k, f in P["facts"].items()}
    for f in P["facts"].values():
        if "values" in f:
            assert set(f["values"]) == set(f["labels"])
            assert all(label.strip() for label in f["labels"].values())
    for obj in (P, empty):
        assert not any(re.search(r"\bL\d+\b", s) for s in reader_strings(obj))
    assert set(plan(course="n0", extension="neither")["unknown_facts"]) == {"elective", "partial_boost"}


@pytest.mark.parametrize("course", DOMAINS["course"])
def test_manual_plan(course):
    facts = {k: v[0] for k, v in DOMAINS.items()}
    facts.update(course=course, pathology=True, partial_boost=True, residual=True,
                 elective=True, response=True, male=True, local_symptoms=True, palliation=True)
    result = plan(**facts)
    assert not result["unknown_facts"]
    for v in result["volumes"]:
        if expected(facts)[v["name"]]:
            assert v["state"] == "to be drawn manually" and v["rules_not_executed"]
        else:
            assert v["status"] == "excluded"


def test_bed_restrictions():
    for answers in [dict(prior_prostate=True, positive_margin=True),
                    dict(neobladder=True), dict(bowel_risk=True)]:
        facts = dict(course="post", pathology=True, nodes_only=True, positive_margin=False,
                     prior_prostate=False, neobladder=False, bowel_risk=False)
        facts.update(answers)
        result = plan(**facts)
        bed = next(v for v in result["volumes"] if v["name"] == "CystectomyBed")
        assert bed["state"] == "excluded by rule" and bed["restriction_refs"]
