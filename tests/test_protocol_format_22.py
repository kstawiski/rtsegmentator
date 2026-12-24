"""Format, plan and evidence regressions for the second format pass."""
from copy import deepcopy
import json

import pytest

from guideline_registry import currency_state, resolve, validate_protocol
from guideline_registry.protocol_schema import read_json
from guideline_registry.quotations import read_protocol
from guideline_registry.protocol_verification import record_path, sheet_markdown
from test_guideline_protocol import (ROOT, SOURCES, case, conflict_protocol, pattern, protocol,
                                     schema, states, validate, variant_protocol)
from test_guideline_protocol_evidence import check, literal, manual

DATA = ROOT / "guidelines"
FILES = sorted((DATA / "protocols").glob("*[0-9].json"))


def run(p, enabled="unknown"):
    spec, plan = resolve(p, case(facts={"enabled": enabled}), SOURCES, states())
    schema("target-plan", plan)
    return spec, plan


def test_manual_only():
    p = protocol()
    p.update(volumes=[], anatomy={}, parameters={}, facts={})
    organ = p["organs_at_risk"]["sample"]
    for field in ("source", "alternatives", "required"):
        del organ[field]
    organ.update(definition_match="unavailable",
                 rules_not_executed=[dict(reason="Draw the sample.", rule_refs=organ["rule_refs"])])
    validate(p)
    spec, plan = resolve(p, case(facts={}, basis={}, parameter_selections={}), SOURCES, states())
    schema("target-plan", plan)
    item = plan["organs_at_risk"]["sample"]
    assert spec is None and item["state"] == "to be drawn manually"
    assert item["role"] == "organ_at_risk" and item["rules_not_executed"] == organ["rules_not_executed"]
    organ["source"] = protocol()["organs_at_risk"]["sample"]["source"]
    with pytest.raises(ValueError):
        validate(p)
    p["organs_at_risk"].clear()
    with pytest.raises(ValueError):
        validate(p)


def test_advice_and_shared_instructions():
    p = variant_protocol()
    v = p["volumes"][0]
    first, = v["variants"]
    organ = p["organs_at_risk"]["sample"]
    advice = dict(text="Check the shape.", rule_refs=v["rule_refs"])
    v.update(definition="The shape.", advice=[advice])
    organ["advice"] = first["advice"] = [dict(text="Review the sample.", rule_refs=organ["rule_refs"])]
    validate(p)
    _, plan = run(p, True)
    d = plan["volumes"][0]
    assert d["effective_constructibility"] == "full" and len(d["advice"]) == 2
    assert plan["organs_at_risk"]["sample"]["advice"] == organ["advice"]
    second = deepcopy(first)
    second.update(id="off", when={"not": first["when"], "rule_refs": v["rule_refs"]})
    second["advice"][0]["rule_refs"] = v["rule_refs"]
    v["variants"].append(second)
    v["rules_not_executed"] = [dict(reason="Check edges.", rule_refs=v["rule_refs"])]
    with pytest.raises(ValueError, match="inconsistent"):
        validate(p)
    for b, source in zip(v["variants"], (organ, v)):
        b.update(constructibility="partial", rules_not_executed=[
            dict(reason="Draw the line.", rule_refs=source["rule_refs"]),
            dict(reason=b["id"], rule_refs=source["rule_refs"])])
    validate(p)
    _, plan = run(p)
    d = plan["volumes"][0]
    assert d["definition"] == "The shape." and d["advice"][0] == advice
    assert d["advice"][1]["rule_refs"] == organ["rule_refs"] + v["rule_refs"]
    a, b = d["common_manual_rules"]
    assert a == v["rules_not_executed"][0] and b["rule_refs"] == d["advice"][1]["rule_refs"]
    assert run(p, False)[1]["volumes"][0]["rules_not_executed"][0] == a
    first["advice"][0]["rule_refs"] = [dict(v["rule_refs"][0], quote="Different.")]
    with pytest.raises(ValueError, match="quote not found"):
        validate(p)


def test_states_and_target():
    p = protocol()
    v, _, dot = p["volumes"]
    assert run(p, False)[1]["volumes"][0]["state"] == "not indicated by the answers given"
    v["include_when"]["restriction"] = True
    for member, peer in ((v, dot), (dot, v)):
        member["part_of_target"] = dict(name="Pair", **{"with": [peer["name"]]})
    dot["include_when"] = {"always": True, "rule_refs": dot["rule_refs"]}
    _, plan = run(p, False)
    d = plan["volumes"][0]
    assert d["state"] == "excluded by rule" and d["restriction_refs"] == v["include_when"]["rule_refs"]
    assert json.dumps(plan).count("The clinical decision on every structure remains with the clinician.") == 1
    notice, = [w for w in plan["warnings"] if w["code"].startswith("target_")]
    assert notice["code"] == "target_drawn_manually" and notice["detail"]["parts"] == ["Dot"]
    _, plan = run(p)
    notice, = [w for w in plan["warnings"] if w["code"].startswith("target_")]
    # Shape still waits for its answer. Only the manual Dot is missing.
    assert notice["code"] == "target_part_missing" and notice["detail"]["parts"] == ["Dot"]
    assert run(variant_protocol(), False)[1]["volumes"][0]["state"] == "no rule of the protocol applies"
    v["include_when"]["restriction"] = "yes"
    with pytest.raises(ValueError):
        validate(p)


def test_all_answers_and_limit(monkeypatch):
    import guideline_registry.answers as answers
    p = protocol()
    for entry in [*p["volumes"], *p["organs_at_risk"].values()]:
        cond = p["volumes"][-1]["include_when"]
        entry["include_when"] = {"any": [cond, {"not": cond, "rule_refs": cond["rule_refs"]}],
                                 "rule_refs": cond["rule_refs"]}
    _, plan = run(p)
    assert "enabled" in plan["unanswered_not_needed"]
    assert all(v["status"] == "included" for v in plan["volumes"])
    assert plan["enumeration"]["largest"] == 2
    monkeypatch.setattr(answers, "LIMIT", 1)
    _, limited = run(p)
    assert "enabled" in limited["unknown_facts"]
    assert "Shape" in limited["enumeration"]["limit_reached"]
    assert any(w["code"] == "enumeration_limit" for w in limited["warnings"])


def test_labels_and_steps():
    p = protocol("pattern")
    p["facts"]["colour"]["labels"] = {"red": "Red sample"}
    _, plan = resolve(p, pattern(), SOURCES, states())
    assert plan["answered_questions"] == [dict(question="Which colour?", answer="red", label="Red sample")]
    p["facts"]["colour"]["labels"]["green"] = "Green"
    with pytest.raises(ValueError, match="label"):
        check(p)
    p = conflict_protocol()
    del p["facts"]["colour"]["readings"]["blue"]["label"]
    with pytest.raises(ValueError, match="label"):
        check(p)
    _, plan = run(protocol(), True)
    step = plan["volumes"][0]["outputs"][0]["executed_steps"][0]
    assert "liver" in step and "1 mm" in step and "seed" not in step and "grow" not in step
    assert "enabled" not in json.dumps(plan["answered_questions"])


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_registry_and_broken_record(path, tmp_path):
    p = read_protocol(path)
    catalog = validate_protocol(p)["catalog"]
    links = catalog["organ_protocols"]
    if p["topic"] == "pelvic-oar":
        assert links == []
    else:
        assert dict(id="pelvic-oar-rtog-2012", topic="pelvic-oar") in links
    titles = {link["id"]: read_protocol(DATA / "protocols" / f"{link['id']}.json")["title"] for link in links}
    for fact in catalog["facts"].values():
        for reading in fact.get("readings", {}).values():
            assert reading["label"].strip() and reading["rule_refs"]
    local = tmp_path / path.name
    local.write_bytes(path.read_bytes())
    record_path(local).write_text('{"bad":1,"bad":2}')
    _, plan = resolve(p, case(protocol_id=p["id"], facts={}, basis={}, parameter_selections={}),
                      read_json(DATA / "sources.json"), currency_state("2026-12-16", data=DATA),
                      protocol_path=local)
    assert plan["organ_protocols"] == [
        dict(link, title=titles[link["id"]]) for link in links]
    assert all("/" not in w["message"] and "\\" not in w["message"] for w in plan["warnings"])
    assert record_path(local).name in plan["evidence_verification"]["warning"]
    if p["topic"] == "rectum-ctv":
        notices = [w for w in plan["warnings"] if w["code"].startswith("target_")]
        assert notices and {notice["code"] for notice in notices} == {"target_part_missing"}
    p["organ_protocols"] = [dict(id="absent", topic="pelvic-oar")]
    with pytest.raises(ValueError, match="unknown organ protocol"):
        validate_protocol(p)


@pytest.mark.parametrize("sentence,code", [
    *[(f"A 5 mm margin is {word}.", "evaluation")
      for word in ("insufficient", "inadequate", "too small", "too large", "not enough")],
    ("Previously a 5 mm margin was used.", "past_practice"),
    ("Formerly use 5 mm.", "past_practice"), ("Historically use 5 mm.", "past_practice"),
    ("In the past use 5 mm.", "past_practice"), ("Margins of 5 mm were used.", "past_practice"),
    ("Is a 5 mm margin enough?", "question"), ("Use 5 mm?", "question"),
    *[(f"A 5 mm margin {phrase}.", "option_context") for phrase in (
        "could be used", "might be used", "is at the discretion of the physician",
        "is permitted", "is allowed", "is acceptable")],
    ("Expand by 5 mm plus the PTV margin.", "addition"),
    ("Use 5 mm in addition to the margin.", "addition"), ("Use 5 mm added to the margin.", "addition"),
    ("See Fig. 5 mm scale bar.", "figure"), ("Use the 5 mm scale bar.", "figure"),
    ("See the figure for 5 mm.", "figure"),
])
def test_assertion(sentence, code):
    with pytest.raises(ValueError):
        check(literal(sentence, "5 mm", 5))
    check(literal(sentence, "5 mm", 5, evidence_check=manual(code)))
    if code == "option_context":
        check(literal(sentence, "5 mm", 5, qualifier="optional"))
    with pytest.raises(ValueError):
        check(literal(sentence, "5 mm", 6, evidence_check=manual(code)))


def test_independent_reasons():
    sentence = "Previously a 5 mm margin was insufficient."
    codes = ["past_practice", "evaluation"]
    p = literal(sentence, "5 mm", 5, evidence_check=manual(codes))
    report = check(p)
    assert "past_practice, evaluation" in sheet_markdown(p["id"], report)
    assert report["manual_evidence"][0]["reason_code"] == codes
    for wrong in (codes[:1], codes[1:], codes + ["other"], codes * 2, []):
        with pytest.raises(ValueError):
            check(literal(sentence, "5 mm", 5, evidence_check=manual(wrong)))
    for text in ("Previously a 5 mm margin was insufficient and 2 cm was recommended.",
                 "Previously a minimum 5 mm margin was insufficient."):
        with pytest.raises(ValueError):
            check(literal(text, "5 mm", 5, evidence_check=manual(codes)))


def indexed(pid, **facts):
    p = read_protocol(DATA / "protocols" / (pid + ".json"))
    return resolve(p, case(protocol_id=pid, facts=facts, basis={}, parameter_selections={}),
                   read_json(DATA / "sources.json"), currency_state("2026-12-16", data=DATA))[1]


def test_conflict_only_question():
    pid = "rectum-ctv-international-2016"
    open_plan = indexed(pid, apr_reading="entire")
    assert "superficial_apr" in open_plan["unknown_facts"]
    for value in (True, False):
        plan = indexed(pid, apr_reading="entire", superficial_apr=value)
        assert ("apr_reading" in plan["source_conflicts"]) == value
        assert plan["answered_questions"][0]["label"] == "Include the entire fossa"
    assert "superficial_apr" in indexed(pid, external_sphincter=True)["unanswered_not_needed"]


def test_inherited_common_rules():
    pid = "prostate-intact-estro-acrop-2018"
    facts = dict(acrop_2018_risk="high", dre_rectal_spread=False,
                 mri_ece="absent", mri_expansion="text")
    shared = indexed(pid, **facts)["volumes"][0]["common_manual_rules"]
    assert len(shared) == 10 and sum(r.get("organ") == "rectum" for r in shared) == 6
    branches = [indexed(pid, imaging_basis=value, **facts)["volumes"][0]["rules_not_executed"]
                for value in ("ct", "ct_mri")]
    assert {r["reason"] for r in shared} == set.intersection(*({r["reason"] for r in b} for b in branches))
    for rule in shared:
        assert {tuple(sorted(r.items())) for r in rule["rule_refs"]} == {
            tuple(sorted(r.items())) for b in branches for item in b if item["reason"] == rule["reason"]
            for r in item["rule_refs"]}


def test_direction_and_qualifier():
    p = literal("Use at least 5 mm anteriorly.", "at least 5 mm anteriorly", 5, "anterior", qualifier="minimum")
    _, plan = run(p, True)
    text = plan["volumes"][1]["outputs"][0]["executed_steps"][0]
    assert "Shape" in text and "anterior 5 mm (minimum)" in text
    assert "trim." not in text and "enabled" not in text


def test_other_length_and_threshold():
    text = "For score > 2 use 5 mm and for the dot use 7 mm."
    codes = ["threshold", "other_quantity", "other_length"]
    check(literal(text, "5 mm", 5, evidence_check=manual(codes)))
    for code in codes:
        with pytest.raises(ValueError):
            check(literal(text, "5 mm", 5, evidence_check=manual([k for k in codes if k != code])))
    with pytest.raises(ValueError):
        check(literal("Use > 5 mm and 7 mm.", "> 5 mm", 5, evidence_check=manual(["threshold", "other_length"])))
