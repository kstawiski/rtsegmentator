"""E6b: parameters, documents, organ protocols and figures shown in words."""
from pathlib import Path

import pytest

from clinical_llm import explain
from guideline_registry import currency_state, resolve
from guideline_registry.protocol_schema import read_json
from guideline_registry.quotations import read_protocol

DATA = Path(__file__).resolve().parents[1] / "guidelines"
SOURCES = read_json(DATA / "sources.json")
CURRENCY = currency_state(None, 90, data=DATA)
PROTOCOLS = sorted((DATA / "protocols").glob("*[0-9].json"))

LABELS = {
    "bladder-radical-2021": {
        "bony_sa": "unreduced superior and anterior margin",
        "bony_other": "unreduced margin in other directions",
        "daily_soft_sa": "superior and anterior margin with daily soft-tissue alignment",
        "daily_soft_other": "margin in other directions with daily soft-tissue alignment",
        "index_sa": "index tumour margin for the superior or anterior wall",
        "index_other": "index tumour margin for other sites",
    },
    "prostate-bed-frogg-2025": {
        "lower_margin": "lower prostate bed margin",
        "upper_ap": "upper prostate bed anterior and posterior margin",
        "upper_remaining": "upper prostate bed margin in other directions",
        "nodal_margin": "pelvic nodal CTV-to-PTV margin",
    },
    "prostate-boost-estro-2026": {
        "gtv_to_ptv": "GTV-to-PTV margin",
        "rectum_prv_margin": "rectum PRV margin",
        "bladder_prv_margin": "bladder PRV margin",
        "urethra_prv_margin": "urethra PRV margin",
    },
    "prostate-nodes-nrg-2021": {
        "vessel_margin": "margin around the iliac vessels",
        "node_margin": "margin around suspicious nodes",
    },
}

BLADDER_INDEX = dict(index_plan="ptv", index_easy=True, index_focality=True, index_ratio=True,
                     outside_dome=True, superior_anterior=True, turbt="incomplete", reduce_margins=True)


def case(protocol_id, facts=None, **fields):
    return dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                protocol_id=protocol_id, facts=facts or {}, **fields)


def plan_for(protocol_id, facts=None, **fields):
    protocol = read_protocol(DATA / "protocols" / f"{protocol_id}.json")
    return resolve(protocol, case(protocol_id, facts, **fields), SOURCES, CURRENCY)[1]


def test_every_parameter_has_a_label():
    found = {}
    for path in PROTOCOLS:
        protocol = read_protocol(path)
        for key, parameter in protocol["parameters"].items():
            assert parameter.get("label", "").strip(), (protocol["id"], key)
            found.setdefault(protocol["id"], {})[key] = parameter["label"]
    assert found == LABELS
    plan = plan_for("bladder-radical-2021")
    assert plan["parameters"]["bony_sa"]["label"] == "unreduced superior and anterior margin"


def test_parameter_without_label_fails_validation():
    protocol = read_protocol(DATA / "protocols" / "bladder-radical-2021.json")
    del protocol["parameters"]["bony_sa"]["label"]
    with pytest.raises(ValueError, match="label"):
        resolve(protocol, case("bladder-radical-2021"), SOURCES, CURRENCY)


def test_bladder_summary_names_the_daily_soft_margin():
    plan = plan_for("bladder-radical-2021", dict(BLADDER_INDEX, alignment="daily_soft", sex="female"))
    text = explain(plan)
    assert "daily_soft_sa" in plan["volumes"][2]["unresolved_parameters"]
    assert "superior and anterior margin with daily soft-tissue alignment" in text
    assert "daily_soft_sa" not in text


def test_summary_keeps_abbreviation_capitals_at_sentence_start():
    plan = plan_for("prostate-boost-estro-2026", parameter_selections={"gtv_to_ptv": 2})
    text = explain(plan)
    assert "GTV-to-PTV margin: 2 mm." in text
    assert "Gtv-to-ptv" not in text


def test_summary_names_the_guideline_document_by_title():
    plan = plan_for("bladder-radical-2021")
    text = explain(plan)
    title = plan["source"]["title"]
    assert f"Guideline document {title} (2021)." in text
    assert f"Guideline document {plan['source']['id']}" not in text
    warning = next(w for w in plan["warnings"] if w["code"] == "newer_current_source")
    newer = warning["detail"]["newer_sources"][0]
    assert newer["title"]
    assert f"{newer['title']} ({newer['year']})." in text
    assert f"{newer['id']} ({newer['year']})." not in text


def test_organ_protocol_entries_carry_title_and_summary_has_no_id():
    plan = plan_for("bladder-radical-2021")
    title = "RTOG pelvic normal tissue consensus atlas (2012) with sigmoid erratum"
    assert plan["organ_protocols"] == [
        dict(id="pelvic-oar-rtog-2012", topic="pelvic-oar", title=title)]
    text = explain(plan)
    assert f"Organs at risk for this region: {title}." in text
    assert "Organs at risk for this region: " + title + " (pelvic-oar-rtog-2012)" not in text
