"""International rectal consensus, 2016. Synthetic facts only. No executable masks."""
from itertools import product
from math import prod
import os
from pathlib import Path

import pytest

from guideline_registry import currency_state, resolve, validate_protocol
from guideline_registry.answers import LIMIT, decide
from guideline_registry.conditions import leaves
from guideline_registry.protocol_schema import check_schema, read_json
from guideline_registry.quotations import read_protocol
from quotation_texts import needs_texts
from guideline_registry.resolver import _decision

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "guidelines"
ID = "rectum-ctv-international-2016"
P = read_protocol(DATA / "protocols" / f"{ID}.json")
SOURCES = read_json(DATA / "sources.json")
VOCAB = read_json(DATA / "facts.json")
CURRENCY = currency_state("2026-12-16", data=DATA)
RULES = next((d for d in (
    *([Path(os.environ["GUIDELINE_RULES_DIR"])] if "GUIDELINE_RULES_DIR" in os.environ else []),
    *(p / "guideline_rules" for p in (ROOT, *ROOT.parents)),
) if (d / "intrectm4.json").is_file()), None)


@needs_texts
@pytest.mark.skipif(RULES is None, reason="Private quotation index with intrectm4.json absent")
def test_index():
    report = validate_protocol(P, rules_dir=RULES)
    assert report["evidence_verification"]["quotations_verified_this_run"]
    assert report["notes"] == []
    for key in ("manual_evidence", "qualified_distances", "zero_distances", "clip_borders"):
        assert report[key] == []


def plan(facts):
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                protocol_id=ID, facts=facts)
    spec, result = resolve(P, case, SOURCES, CURRENCY, vocabulary=VOCAB)
    check_schema(result, "target-plan")
    # No anatomy matches the regional operations. A phantom must never
    # receive a surrogate contour or a build specification for manual parts.
    assert spec is None and result["spec_sha256"] is None
    assert result["evidence_verification"]["status"] == "verified"
    assert {v["name"] for v in result["volumes"]} == {"CTV_" + k for k in COLUMNS}
    return result


U = "unknown"
STATS = dict(limit=LIMIT, largest=0, limit_reached=[])
READINGS = ["table", "list", "discussion"]
EXTRA = ("posterior_positive", "anterior_positive", "abdominal_positive",
         "inguinal_positive", "extramesorectal_node")
DOMAINS = {k: [False, True, U] for k in (
    "ct4", "anterior_organ", "extramesorectal_node", "abdominal_positive", "mesorectal_n2", "posterior_positive", "anterior_positive",
    "lower_vagina", "inguinal_positive", "anal_canal", "external_sphincter", "massive_extension",
    "direct_irf", "superficial_apr", "sphincter_infiltration")}
DOMAINS.update(anterior_nodes=READINGS + [U], apr_reading=["entire", "omission", U],
               ein_reading=["text", "table", U])
BASE = {k: d[0] for k, d in DOMAINS.items()}
CORE = ("Mesorectum", "PS_Pelvic", "LLN_Post")
DEPENDENCIES = {
    **{k: () for k in CORE},
    "PS_Abd": ("abdominal_positive",),
    "LLN_Ant": ("ct4", "anterior_organ", "sphincter_infiltration", "mesorectal_n2",
                *EXTRA, "anterior_nodes"),
    "ExtIliac": ("ct4", *EXTRA, "ein_reading"),
    "IRF": ("external_sphincter", "direct_irf", "superficial_apr", "apr_reading"),
    "Inguinal": ("ct4", "sphincter_infiltration", "lower_vagina", "inguinal_positive", "anal_canal",
                 "external_sphincter", "massive_extension"),
    "Sphincter": ("sphincter_infiltration",),
}
COLUMNS = tuple(DEPENDENCIES)
INSTRUCTIONS = dict(zip(COLUMNS, (8, 7, 7, 6, 4, 8, 9, 6, 1)))


def either(*values):
    return True if True in values else U if U in values else False


def both(*values):
    return False if False in values else U if U in values else True


def expected(f):
    t4 = f["ct4"]
    organ = both(t4, f["anterior_organ"])
    anal = both(t4, f["sphincter_infiltration"])
    extra = either(*(f[k] for k in EXTRA))
    # Conditions shared by the readings, including the involved compartment.
    common = either(organ, f["mesorectal_n2"], f["posterior_positive"], f["anterior_positive"])
    readings = {"table": either(common, anal, extra), "list": either(common, t4),
                "discussion": common}
    agreed = len(set(readings.values())) == 1
    anterior = readings.get(f["anterior_nodes"], common if agreed else U)
    # An open reading still sets the restriction citation of an otherwise
    # excluded anterior field, so the nodes wait for it.
    if f["anterior_nodes"] == U and anterior is False:
        anterior = U
    # L126,143. Only superficial infiltration with preoperative RT and APR
    # can activate the suggested omission of the elective fossa.
    apr, reading = f["superficial_apr"], f["apr_reading"]
    keep = either(U if apr == U else not apr, U if reading == U else reading == "entire")
    # L76,125 against Table 3 (L118–120): a node outside the mesorectum adds
    # the external iliac nodes only under the Table 3 reading.
    ein = f["ein_reading"]
    table = U if ein == U else ein == "table"
    fossa = either(f["external_sphincter"], both(f["direct_irf"], keep))
    # With the superficial apron and the omission reading, an open direct_irf
    # decides whether the L143 restriction citation applies, so the fossa stays
    # unresolved even though every completion excludes it.
    if fossa is False and f["external_sphincter"] is False and f["direct_irf"] == U \
            and f["superficial_apr"] is True and reading == "omission":
        fossa = U
    return {
        "Mesorectum": True,  # L185,187
        "PS_Pelvic": True,  # L185,187
        "LLN_Post": True,  # L123,185,187
        "PS_Abd": f["abdominal_positive"],  # L51,117–122,140
        "LLN_Ant": anterior,
        "ExtIliac": either(t4, f["anterior_positive"], both(extra, table)),  # L76,118–120,125
        "IRF": fossa,  # L88,119,126,143
        "Inguinal": either(anal, f["lower_vagina"], f["inguinal_positive"], f["anal_canal"],
                           f["external_sphincter"], f["massive_extension"]),  # L82,118–119,127
        "Sphincter": f["sphincter_infiltration"],  # L93,119
    }


def check(v, facts):
    key = v["name"].removeprefix("CTV_")
    value = expected(facts)[key]
    assert v["status"] == {True: "included", False: "excluded", U: "unresolved"}[value], (key, facts)
    assert bool(v["unknown_facts"]) == (value == U)
    assert not v["outputs"]
    if value is True:
        assert v["constructibility"] == "none"
        assert len(v["rules_not_executed"]) == INSTRUCTIONS[key]
        assert all(i["rule_refs"] for i in v["rules_not_executed"])


def test_each_volume_domain():
    assert set(P["facts"]) == set(DOMAINS)  # No border questions
    assert prod(map(len, DOMAINS.values())) == 516_560_652
    for k, d in DOMAINS.items():
        assert P["facts"][k].get("values", [False, True]) == d[:-1]
    counts = {}
    for volume in P["volumes"]:
        key = volume["name"].removeprefix("CTV_")
        keys = DEPENDENCIES[key]
        assert {k for _, k, _ in leaves(volume["include_when"])} == set(keys)
        branch, = volume["variants"]
        assert branch["when"]["always"]
        for count, values in enumerate(product(*(DOMAINS[k] for k in keys)), 1):
            facts = dict(BASE, **dict(zip(keys, values)))
            _, decision = _decision(volume, facts, True, decide(volume, facts, P["facts"], STATS))
            check(decision, facts)
            if decision["status"] == "included":
                assert decision["rules_not_executed"] == branch["rules_not_executed"]
        counts[key] = count
    assert counts == dict(zip(COLUMNS, (1, 1, 1, 3, 78732, 2187, 81, 2187, 3)))


def test_complete_sample():
    # Deterministic assignments per reading, including unknown.
    from random import Random
    rng = Random(27528121)
    for reading in DOMAINS["anterior_nodes"]:
        for _ in range(13):
            facts = {k: rng.choice(d) for k, d in DOMAINS.items()}
            facts["anterior_nodes"] = reading
            result = plan(facts)
            for v in result["volumes"]:
                check(v, facts)
                group = v["part_of_target"]
                assert group["name"] == "CTV_Elective"
                assert {c["name"] for c in group["companions"]} == {
                    w["name"] for w in result["volumes"] if w != v}


def volume(result, key):
    return next(v for v in result["volumes"] if v["name"] == "CTV_" + key)


def test_unknown_and_negative():
    for facts in ({}, dict.fromkeys(DOMAINS, U), BASE):
        result = plan(facts)
        assert {k: a["question"] for k, a in result["unknown_facts"].items()} == {
            k: d["question"] for k, d in P["facts"].items() if facts.get(k, U) == U}
        for key in CORE:
            check(volume(result, key), BASE)


def test_anterior_readings_exhaustive():
    target = next(v for v in P["volumes"] if v["name"] == "CTV_LLN_Ant")
    keys = DEPENDENCIES["LLN_Ant"][:-1]
    disagreements = {True: 0, False: 0}
    for values in product((False, True), repeat=len(keys)):
        t4, organ, sphincter, n2, post, ant, abdominal, inguinal, other = values
        facts = dict(BASE, **dict(zip(keys, values)))
        decisions = {
            "table": n2 or (t4 and (organ or sphincter)) or post or ant or abdominal or inguinal or other,
            "list": t4 or n2 or post or ant,
            "discussion": (t4 and organ) or n2 or post or ant,
        }
        differs = len(set(decisions.values())) > 1
        if differs:
            disagreements[t4] += 1
        for choice in [U, *READINGS]:
            facts["anterior_nodes"] = choice
            _, entry = _decision(target, facts, True)
            if choice == U and differs:
                assert entry["status"] == "unresolved"
                assert entry["unknown_facts"] == ["anterior_nodes"]
            else:
                assert not entry["unknown_facts"]
                included = decisions.get(choice, decisions["table"])
                assert entry["status"] == ("included" if included else "excluded")
    assert disagreements == {True: 16, False: 28}


@pytest.mark.parametrize("key", ["ct4", "abdominal_positive", "inguinal_positive", "extramesorectal_node"])
def test_anterior_disagreement(key):
    for reading in [U, *READINGS]:
        facts = dict(BASE, anterior_nodes=reading, **{key: True})
        result = plan(facts)
        assert result["source_conflicts"]["anterior_nodes"]["value"] == reading
        check(volume(result, "LLN_Ant"), facts)
        check(volume(result, "ExtIliac"), facts)


@pytest.mark.parametrize("key", ["posterior_positive", "abdominal_positive", "inguinal_positive",
                                 "extramesorectal_node"])
def test_external_iliac_readings(key):
    for reading, status in ((U, "unresolved"), ("text", "excluded"), ("table", "included")):
        result = plan(dict(BASE, ein_reading=reading, **{key: True}))
        assert volume(result, "ExtIliac")["status"] == status
        assert result["source_conflicts"]["ein_reading"]["value"] == reading
    for group in ({}, {"ct4": True}, {"anterior_positive": True}, {"ct4": True, key: True}):
        result = plan(dict(BASE, ein_reading=U, **group))
        assert "ein_reading" in result["unanswered_not_needed"]
        assert "ein_reading" not in result["source_conflicts"]


def test_anterior_agreement():
    # Where every reading excludes the anterior nodes, the open question still
    # decides the restriction citation, so it is needed and the nodes wait for it.
    result = plan(dict(BASE, anterior_nodes=U))
    assert "anterior_nodes" not in result["unanswered_not_needed"]
    assert "anterior_nodes" in result["source_conflicts"]
    assert volume(result, "LLN_Ant")["status"] == "unresolved"
    assert volume(result, "LLN_Ant")["unknown_facts"] == ["anterior_nodes"]
    for group in ({"ct4": True, "anterior_organ": True}, {"mesorectal_n2": True},
                  {"posterior_positive": True}, {"anterior_positive": True}):
        result = plan(dict(BASE, anterior_nodes=U, **group))
        assert "anterior_nodes" in result["unanswered_not_needed"]
        assert "anterior_nodes" not in result["source_conflicts"]
        assert volume(result, "LLN_Ant")["status"] == "included"


@needs_texts
def test_six_centimetre_quotation():
    fossa = volume(plan(dict(BASE, external_sphincter=True, direct_irf=True, superficial_apr=True, apr_reading=U)), "IRF")
    assert all("6 cm" in r["quote"] for r in fossa["rules_not_executed"][-2]["rule_refs"])


def test_external_sphincter_and_apr():
    for superficial in (True, False, U):
        result = plan(dict(BASE, external_sphincter=True, direct_irf=True,
                           superficial_apr=superficial, apr_reading=U))
        fossa = volume(result, "IRF")
        assert fossa["status"] == "included"
        assert "apr_reading" in result["unanswered_not_needed"]
        if superficial == U:
            assert "superficial_apr" in result["unanswered_not_needed"]
        apr = fossa["rules_not_executed"][-1]
        assert "separate indication" in apr["reason"] and "intrectm-063" in {
            r["rule_id"] for r in apr["rule_refs"]}


def test_indications_and_printed_borders():
    from guideline_registry.protocol_evidence import references
    assert "table_rows" not in str(P)
    assert "atlas" in P["facts"]["ct4"]["note"]
    assert any(r["locator"].endswith("L186") for r in P["facts"]["ct4"]["rule_refs"])
    parts = {v["name"]: v["variants"][0]["rules_not_executed"] for v in P["volumes"]}
    for i in (2, 3):
        reason = parts["CTV_PS_Pelvic"][i]["reason"]
        assert all(t in reason for t in ("lumbar vertebrae", "promontory", "rectum", "sacrum"))
    for name, index, lines in (("CTV_LLN_Ant", -1, {"L75", "L124"}),
                               ("CTV_ExtIliac", 0, {"L76", "L125"}),
                               ("CTV_Inguinal", 0, {"L82"})):
        assert lines <= {r["locator"].split()[-1] for r in parts[name][index]["rule_refs"]}
    assert "Table 2 and the CTV definition" in parts["CTV_LLN_Ant"][-1]["reason"]
    assert "Table 2 and the CTV definition" in parts["CTV_ExtIliac"][0]["reason"]
    assert "lowered" not in parts["CTV_ExtIliac"][2]["reason"]
    assert all(t in parts["CTV_Inguinal"][0]["reason"] for t in ("Table 2", "massive", "Table 3"))
    for line, suffix in ((125, 3), (126, 1), (127, 2)):
        assert {r["rule_id"] for r in references(P) if r["locator"].endswith(f"L{line}")} == {
            f"intrectm3-00{suffix}"}


def test_elective_fossa_exception():
    for reading, status in (("entire", "included"), ("omission", "excluded"), (U, "unresolved")):
        result = plan(dict(BASE, direct_irf=True, superficial_apr=True, apr_reading=reading))
        assert volume(result, "IRF")["status"] == status
        for text in (result["encoder_notes"], result["source_conflicts"]["apr_reading"]["question"]):
            assert "elective" in text and "gross tumour" in text and "separately" in text
    for invasion, apr in ((False, U), (True, False)):
        result = plan(dict(BASE, direct_irf=invasion, superficial_apr=apr, apr_reading=U))
        assert "apr_reading" not in result["source_conflicts"]
        assert not volume(result, "IRF")["unknown_facts"]


def test_unneeded_questions():
    facts = dict(BASE, mesorectal_n2=True)
    skipped = {"anterior_nodes", "superficial_apr", "apr_reading"}
    for key in skipped | {"abdominal_positive", "sphincter_infiltration"}:
        del facts[key]
    result = plan(facts)
    assert set(result["unanswered_not_needed"]) == skipped
    needed = result["unknown_facts"]
    for values in product([False, True], repeat=len(needed)):
        completed = plan(dict(facts, **dict(zip(needed, values))))
        assert not completed["unknown_facts"]
        assert all(v["status"] != "unresolved" for v in completed["volumes"])


@pytest.mark.parametrize("reading,line", [("table", None), ("list", "L124"), ("discussion", "L142")])
def test_restriction_states(reading, line):
    result = plan(dict(BASE, anterior_nodes=reading, apr_reading="omission"))
    for v in result["volumes"]:
        if v["status"] != "excluded":
            continue
        expected_line = {"CTV_PS_Abd": "L122", "CTV_LLN_Ant": line}.get(v["name"])
        if expected_line:
            assert v["state"] == "excluded by rule"
            lines = {"L122", "L140"} if expected_line == "L122" else {expected_line}
            assert {r["locator"].split()[-1] for r in v["restriction_refs"]} == lines
        else:
            assert v["state"] == "not indicated by the answers given"
    apr = plan(dict(BASE, direct_irf=True, superficial_apr=True, apr_reading="omission"))
    assert volume(apr, "IRF")["state"] == "excluded by rule"
    assert volume(apr, "IRF")["restriction_refs"][0]["locator"].endswith("L143")
