"""R-E2 plain summary: citations, qualifiers, the stale reason, overlap and companions (F5.4)."""
from pathlib import Path

import pytest

from clinical_llm import explain
from guideline_registry import currency_state, resolve
from guideline_registry.protocol_schema import read_json
from guideline_registry.quotations import read_protocol
from quotation_texts import needs_texts
from guideline_registry.source_sections import clinician_locator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "guidelines"
SOURCES = read_json(DATA / "sources.json")
CURRENCY = currency_state(None, 90, data=DATA)

BED = "prostate-bed-estro-acrop-2023"
INTACT = "prostate-intact-estro-acrop-2018"
INTACT_FACTS = {"imaging_basis": "ct_mri", "acrop_2018_risk": "high", "mri_ece": "suspected",
                "mri_expansion": "text", "dre_rectal_spread": False, "anal_canal_requested": True}


def plan_real(pid, facts=None, params=None):
    protocol = read_protocol(DATA / "protocols" / f"{pid}.json")
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                protocol_id=pid, facts=facts or {}, parameter_selections=params or {})
    return resolve(protocol, case, SOURCES, CURRENCY)[1]


def volume(plan, name):
    return next(v for v in plan["volumes"] if v["name"] == name)


def section(text, name):
    return text.split("## " + name + " (", 1)[1].split("\n## ", 1)[0]


def lines(part):
    return [line.split("] ", 1)[-1] for line in part.splitlines()]


def place(ref):
    if ref.get("place"):
        return ref["place"]
    try:
        return clinician_locator(ref["locator"])
    except (KeyError, ValueError):
        return ref["locator"]


def citation(ref):
    quote = f'“{ref["quote"]}” ' if "quote" in ref else ""
    return f'{quote}({ref["source_id"]}, {place(ref)})'


def withhold(value):
    """The portal plan: every quotation and clause removed."""
    if isinstance(value, dict):
        return {key: withhold(item) for key, item in value.items()
                if key not in ("quote", "clauses", "border_clause", "side_clause")}
    if isinstance(value, list):
        return [withhold(item) for item in value]
    return value


def test_manual_work_carries_its_citations():
    plan = plan_real(BED, {"bed_setting": True})
    part = section(explain(plan), "PTV_Bed")
    rules = volume(plan, "PTV_Bed")["rules_not_executed"]
    assert rules
    for rule in rules:
        line, = [text for text in lines(part) if text.startswith(rule["reason"])]
        for ref in rule["rule_refs"]:
            assert citation(ref) in line


def test_advice_carries_its_citations():
    plan = plan_real(INTACT, INTACT_FACTS)
    entry = volume(plan, "CTV_Prostate")
    ref = entry["rule_refs"][0]
    entry["advice"] = [dict(text="Check the apex in two planes. Check the base too.", rule_refs=[ref])]
    part = section(explain(plan), "CTV_Prostate")
    assert f"Check the apex in two planes. {citation(ref)}" in lines(part)
    assert f"Check the base too. {citation(ref)}" in lines(part)


@needs_texts
def test_executed_step_carries_its_citations():
    part = section(explain(plan_real(BED, {"bed_setting": True})), "PTV_Bed")
    line, = [text for text in lines(part) if text.startswith("Expanded CTV_Bed")]
    assert "“" in line and "(pmid-37251620, PTV margins)" in line
    part = section(explain(plan_real(INTACT, INTACT_FACTS)), "CTV_Prostate")
    step, = [text for text in lines(part) if text.startswith("Expand prostate, superior 0 mm")]
    assert "(pmid-29496279, How to compensate for potential extracapsular extension (ECE)?, CT and MRI based)" in step
    assert "(pmid-29496279, How to compensate for potential extracapsular extension (ECE)?, CT based only)" in step


def test_conflict_reading_carries_source_and_locator():
    plan = plan_real(INTACT, INTACT_FACTS)
    output = explain(plan)
    readings = plan["source_conflicts"]["mri_expansion"]["readings"]
    assert readings
    for record in readings.values():
        ref, = record["rule_refs"]
        assert f'{record["label"]} {citation(ref)}' in output


def test_withheld_quotations_are_cited_by_source_and_locator_only():
    plan = withhold(plan_real(BED, {"bed_setting": True}))
    part = section(explain(plan), "PTV_Bed")
    step, = [text for text in lines(part) if text.startswith("Expanded CTV_Bed")]
    assert step.endswith("(pmid-37251620, PTV margins)") and "“" not in step
    rule = volume(plan, "PTV_Bed")["rules_not_executed"][0]
    line, = [text for text in lines(part) if text.startswith(rule["reason"])]
    assert line.endswith(" ".join(f'({ref["source_id"]}, {place(ref)})'
                                  for ref in rule["rule_refs"])) and "“" not in line


@pytest.mark.parametrize("qualifier,expected", [
    ("minimum", "Expanded CTV_Bed by at least 5 mm in all directions."),
    ("maximum", "Expanded CTV_Bed by at most 5 mm in all directions."),
    ("approximate", "Expanded CTV_Bed by about 5 mm in all directions."),
    ("optional", "Expanded CTV_Bed by 5 mm in all directions, optionally."),
])
def test_executed_step_keeps_its_qualifier(qualifier, expected):
    plan = plan_real(BED, {"bed_setting": True})
    volume(plan, "PTV_Bed")["outputs"][0]["executed_steps"] = [
        f"Expand CTV_Bed, margin 5 mm ({qualifier})."]
    assert expected in section(explain(plan), "PTV_Bed")


def test_stale_verification_warning_follows_the_status_sentence():
    plan = plan_real(BED, {"bed_setting": True})
    plan["evidence_verification"].update(status="stale", warning="Changed rule records: bed-009")
    assert "Verification is out of date. Changed rule records: bed-009" in explain(plan)


def test_exclusivity_unproven_prints_one_sentence_per_structure():
    plan = plan_real(BED, {"bed_setting": True})
    plan["exclusivity_unproven"] = ["PTV_Bed", "CTV_BedCaudal"]
    output = explain(plan)
    for name in ("PTV_Bed", "CTV_BedCaudal"):
        assert (f"{name}: more than one rule could apply to some answers; "
                "check which one the clinician means.") in output


def test_part_of_target_lists_companions_with_their_state():
    output = explain(plan_real(BED, {"bed_setting": True}))
    assert "Part of CTV_Bed, with CTV_BedCranial (not decided yet) and CTV_SVBed (not decided yet)." in output
    output = explain(plan_real(INTACT, INTACT_FACTS))
    assert "Part of Prostate CTV, with CTV_SV (not decided yet)." in output
    assert "Part of Prostate CTV, with CTV_Prostate (included)." in output


def test_no_variant_id_in_summary():
    plan = plan_real(INTACT, INTACT_FACTS)
    assert volume(plan, "CTV_Prostate")["variant"] == "mr_higher_dre_negative_text"
    output = explain(plan)
    assert "Selected variant" not in output
    assert "mr higher dre negative" not in output.lower()
