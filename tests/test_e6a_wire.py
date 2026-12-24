"""E6a: citations show the paper place instead of the saved file and line."""
from pathlib import Path

from clinical_llm import explain
from guideline_registry import currency_state, resolve
from guideline_registry.protocol_schema import read_json
from guideline_registry.quotations import read_protocol
from target_planning import public

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "guidelines"
SOURCES = read_json(DATA / "sources.json")
CURRENCY = currency_state(None, 90, data=DATA)


def test_plain_summary_of_bladder_plan_shows_places():
    protocol = read_protocol(DATA / "protocols" / "bladder-radical-2021.json")
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                protocol_id="bladder-radical-2021", facts={})
    plan = resolve(protocol, case, SOURCES, CURRENCY)[1]
    text = explain(plan)
    assert ".txt, text L" not in text
    assert ".txt" not in text
    assert "(pmid-34118357, Table 4)" in text


def test_public_adds_place_and_keeps_locator():
    ref = dict(source_id="pmid-34118357", rule_id="r-1", locator="uro.txt, text L200", quote="q")
    shown, withheld = public(ref, True), public(ref, False)
    place = "Clinical tumor volumes (CTV), Index tumor clinical tumor volume"
    assert shown["place"] == withheld["place"] == place
    assert shown["locator"] == withheld["locator"] == "uro.txt, text L200"
    assert shown["quote"] == "q" and "quote" not in withheld
    assert "place" not in ref


def test_public_place_fallback_and_omission():
    unmapped = dict(source_id="example", locator="unknown.txt, text L12, Appendix")
    assert public(unmapped, False)["place"] == "Appendix"
    assert public(unmapped, True)["locator"] == "unknown.txt, text L12, Appendix"
    bare = dict(source_id="example", locator="unknown.txt, text L12")
    assert "place" not in public(bare, False)
    assert public(bare, True) == bare
    # clinician_locator raises ValueError when the result still shows a file name.
    dotted = dict(source_id="example", locator="Table, RTOG.txt, text L5")
    assert public(dotted, False)["place"] == "Table"
    orphan = dict(locator="uro.txt, text L200")
    assert "place" not in public(orphan, False)
