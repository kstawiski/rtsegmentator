"""Clinical wording and answer labels in the seven published protocols."""
import re

import pytest

from guideline_registry.quotations import read_protocol
from quotation_texts import needs_texts
from test_protocol_format_22 import DATA, FILES, indexed, read_json


def strings(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key not in {"rule_refs", "locator", "quote"}:
                yield from strings(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from strings(value)
    elif isinstance(obj, str):
        yield obj


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_reader_text_and_answer_labels(path):
    p = read_protocol(path)
    facts = p["facts"]
    plan = indexed(path.stem)
    for obj in (p, plan):
        assert not [s for s in strings(obj) if re.search(r"L\d{2,}", s)]
    for key, fact in facts.items():
        for field in ("question", "note"):
            text = fact.get(field, "")
            assert "_" not in text
            assert not re.search(r"\bselect\b", text, re.I)
        if "values" not in fact:
            continue
        labels = fact.get("labels") or {
            value: reading["label"] for value, reading in fact["readings"].items()}
        assert set(labels) == set(fact["values"])
        for value, label in labels.items():
            assert 0 < len(label.strip()) <= 80 and "_" not in label
            given = [value] if fact["type"] == "enum_set" else value
            answer, = indexed(path.stem, **{key: given})["answered_questions"]
            assert answer == dict(question=fact["question"], answer=given, label=label)


ALIGNMENT = "bony structures, for example closure of the pubic bones"


def alignment_rules():
    for pid in ("prostate-bed-estro-acrop-2023", "prostate-intact-estro-acrop-2018"):
        plan = indexed(pid, imaging_basis="ct_mri", **(
            {"mri_ece": "absent", "acrop_2018_risk": "low"} if "intact" in pid
            else {"bed_setting": True}))
        yield [r for r in plan["volumes"][0]["rules_not_executed"] if ALIGNMENT in r["reason"]]


@needs_texts
def test_alignment_quotation():
    for rules in alignment_rules():
        assert any(ALIGNMENT in ref["quote"] for r in rules for ref in r["rule_refs"])


def test_alignment_instructions():
    assert all(alignment_rules())
    for sex in ("male", "female"):
        plan = indexed("bladder-radical-2021", sex=sex, prostate_findings="involved")
        rules = plan["volumes"][1]["rules_not_executed"]
        assert sum(r["reason"].startswith("Among females") for r in rules) == (2 if sex == "female" else 0)


def test_negative_mri_answer():
    pid = "prostate-intact-estro-acrop-2018"
    p = read_protocol(DATA / "protocols" / (pid + ".json"))
    assert p["facts"]["mri_ece"]["values"] == ["suspected", "contact", "absent"]
    # L11,89: no width is given for low risk with capsular contact.
    plan = indexed(pid, imaging_basis="ct_mri", acrop_2018_risk="low", mri_ece="contact",
                   mri_expansion="table_1")
    gland = plan["volumes"][0]
    assert gland["variant"] == "mr_low_contact" and gland["constructibility"] == "none"
    assert "Decide the margin manually" in gland["rules_not_executed"][0]["reason"]
    for risk, variant in (("low", "mr_low_absent"), ("high", "mr_higher_absent_table_1")):
        plan = indexed(pid, imaging_basis="ct_mri", acrop_2018_risk=risk,
                       mri_ece="absent", mri_expansion="table_1")
        assert plan["volumes"][0]["variant"] == variant


def test_manual_review_rows():
    rows = []
    for path in FILES:
        record = read_json(path.with_suffix(".json.verification.json"))
        rows.extend((path.stem, row) for row in record["manual_evidence"])
    counts = {}
    for pid, _ in rows:
        counts[pid] = counts.get(pid, 0) + 1
    assert counts == {"bladder-radical-2021": 20, "prostate-bed-frogg-2025": 4,
                      "prostate-boost-estro-2026": 4, "prostate-intact-estro-acrop-2018": 30,
                      "prostate-nodes-gfru-2024": 12, "prostate-nodes-nrg-2021": 1,
                      "rectum-ctv-dutch-2023": 4}
    other = [pid for pid, row in rows if row["reason_code"] == "other" or
             isinstance(row["reason_code"], list) and "other" in row["reason_code"]]
    assert other == ["bladder-radical-2021"] * 9 + ["prostate-bed-frogg-2025"] * 4
