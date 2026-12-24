"""R-A plan logic: undecided facts, excluded structures, organs, variants, values and overlap."""
from copy import deepcopy
from pathlib import Path

import pytest

from clinical_llm import explain
from guideline_registry import currency_state, resolve, validate_protocol
from guideline_registry.answers import LIMIT
from guideline_registry.protocol_schema import check_schema, read_json
from guideline_registry.quotations import read_protocol

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "guidelines"
SOURCES = read_json(DATA / "sources.json")
VOCAB = read_json(DATA / "facts.json")
CURRENCY = currency_state("2026-12-16", data=DATA)
SYNTH = ROOT / "tests/fixtures/guideline_protocols"
SYNTH_SOURCES = read_json(SYNTH / "sources.json")
SYNTH_TOPICS = read_json(SYNTH / "topics.json")
SYNTH_VOCAB = read_json(SYNTH / "facts.json")
SYNTH_CURRENCY = currency_state(None, 90, data=SYNTH)


def plan_real(pid, facts=None, params=None):
    protocol = read_protocol(DATA / "protocols" / f"{pid}.json")
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                protocol_id=pid, facts=facts or {}, parameter_selections=params or {})
    _, plan = resolve(protocol, case, SOURCES, CURRENCY, vocabulary=VOCAB)
    check_schema(plan, "target-plan")
    return plan


def volume(plan, name):
    return next(v for v in plan["volumes"] if v["name"] == name)


def synth(protocol, facts, params=None):
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                protocol_id=protocol["id"], facts=facts, parameter_selections=params or {})
    return resolve(protocol, case, SYNTH_SOURCES, SYNTH_CURRENCY, vocabulary=SYNTH_VOCAB)[1]


def switch():
    return read_json(SYNTH / "protocols" / "synthetic-switch.json")


LLN = {"ct4": False, "mesorectal_n2": False, "posterior_positive": False, "anterior_positive": False,
       "extramesorectal_node": False, "abdominal_positive": False, "inguinal_positive": False}
IRF = {"external_sphincter": False, "superficial_apr": True, "apr_reading": "omission"}


def test_f1_1_open_restriction_fact_behind_a_false_term():
    plan = plan_real("rectum-ctv-international-2016", LLN)
    nodes = volume(plan, "CTV_LLN_Ant")
    assert nodes["status"] == "unresolved"
    assert nodes["unknown_facts"] == ["anterior_nodes"]
    assert "anterior_nodes" in plan["unknown_facts"]
    assert "anterior_nodes" in plan["source_conflicts"]
    assert "anterior_nodes" not in plan["unanswered_not_needed"]
    for reading, rule_id in (("list", "intrect-021"), ("discussion", "intrectm-058")):
        plan = plan_real("rectum-ctv-international-2016", dict(LLN, anterior_nodes=reading))
        nodes = volume(plan, "CTV_LLN_Ant")
        assert (nodes["status"], nodes["state"]) == ("excluded", "excluded by rule")
        assert [ref["rule_id"] for ref in nodes["restriction_refs"]] == [rule_id]


def test_f1_1_open_direct_irf_behind_a_false_term():
    plan = plan_real("rectum-ctv-international-2016", IRF)
    fossa = volume(plan, "CTV_IRF")
    assert fossa["status"] == "unresolved" and fossa["unknown_facts"] == ["direct_irf"]
    plan = plan_real("rectum-ctv-international-2016", dict(IRF, direct_irf=True))
    fossa = volume(plan, "CTV_IRF")
    assert (fossa["status"], fossa["state"]) == ("excluded", "excluded by rule")
    assert [ref["rule_id"] for ref in fossa["restriction_refs"]] == ["intrectm-063"]


def undecided(entry):
    assert entry["status"] == "unresolved"
    assert entry["evaluation"] == "unresolved"
    assert entry["effective_constructibility"] is None
    assert entry["common_manual_rules"] == []
    assert entry["advice"] == []
    assert entry["rules_not_executed"] == []


def test_f1_2_undecided_structures_carry_no_variant_only_rules():
    undecided(volume(plan_real("rectum-gtv-estro-2026", {"apply_nodal_margin": True}), "CTVn"))
    undecided(volume(plan_real("rectum-gtv-estro-2026", {"apply_nodal_margin": False}), "CTVn"))
    bed = plan_real("prostate-bed-estro-acrop-2023", {})
    undecided(volume(bed, "CTV_BedCaudal"))
    # Every part waits for an answer, so nothing is missing yet.
    assert not [w for w in bed["warnings"] if w["detail"].get("target") == "CTV_Bed"]
    assert not volume(bed, "CTV_BedCaudal")["part_of_target"]["warnings"]
    undecided(volume(plan_real("bladder-radical-2021", {"alignment": "bony"}), "PTV_Index"))
    undecided(volume(plan_real("prostate-intact-estro-acrop-2018",
                               {"imaging_basis": "ct", "acrop_2018_risk": "low"}), "CTV_SV"))
    excluded = volume(plan_real("rectum-gtv-estro-2026",
                                {"apply_nodal_margin": True, "nodal_or_deposit_disease": False}), "CTVn")
    assert excluded["status"] == "excluded"


def test_f1_2_common_rules_stay_when_inclusion_is_decided():
    bed = volume(plan_real("prostate-bed-estro-acrop-2023", {"bed_setting": True}), "CTV_BedCaudal")
    assert bed["status"] == "unresolved" and bed["evaluation"] == "true"
    assert bed["common_manual_rules"] and bed["common_manual_rules"] == bed["rules_not_executed"]


def empty_excluded(entry):
    assert entry["status"] == "excluded"
    assert entry["rules_not_executed"] == []
    assert entry.get("advice", []) == []
    assert entry.get("inputs_used", {}) == {}
    assert entry.get("qualified_distances", []) == []
    assert entry.get("outputs", []) == []
    assert "common_manual_rules" not in entry
    assert "executed_steps" not in entry
    assert "action" not in entry


def test_f1_4_excluded_structures_carry_no_construction_content():
    nodes = plan_real("prostate-nodes-nrg-2021",
                      {"treat_pelvic_nodes": True, "clinical_pelvic_nodes": "negative"})
    for name in ("CTV_NodeMargin", "Boost_Nodes"):
        decision = volume(nodes, name)
        empty_excluded(decision)
        assert decision["state"] == "not indicated by the answers given"
        assert "rule_refs" in decision and "facts_used" in decision and "unknown_facts" in decision
    organs = plan_real("pelvic-oar-rtog-2012", {"sex": "male", "tumor_category": "GU"})
    for key in ("uterocervix", "anorectum", "sigmoid"):
        entry = organs["organs_at_risk"][key]
        empty_excluded(entry)
        assert entry["state"] == "not indicated by the answers given"


def test_f1_5_organ_states_and_constructibility():
    nodes = plan_real("prostate-nodes-nrg-2021", {"treat_pelvic_nodes": True, "clinical_pelvic_nodes": "positive"},
                      {"vessel_margin": 6, "node_margin": 5})
    iliac = volume(nodes, "CTV_Iliac")
    assert (iliac["status"], iliac["state"]) == ("included", "included")
    assert iliac["effective_constructibility"] == "partial"
    organs = plan_real("pelvic-oar-rtog-2012", {"sex": "male", "tumor_category": "GU"})["organs_at_risk"]
    assert (organs["bladder"]["status"], organs["bladder"]["state"], organs["bladder"]["constructibility"]) \
        == ("included", "included", "full")
    assert (organs["rectum"]["state"], organs["rectum"]["constructibility"]) == ("included", "partial")
    bulb = organs["penilebulb"]
    assert (bulb["state"], bulb["constructibility"], bulb["action"]) \
        == ("to be drawn manually", "none", "to be drawn manually")
    assert "constructibility" not in organs["sigmoid"]
    assert "constructibility" not in organs["anorectum"]


def test_f1_5_organ_restriction_and_its_citations():
    protocol = switch()
    protocol["organs_at_risk"]["sample"]["include_when"] = {
        "equals": {"fact": "enabled", "value": True},
        "restriction": True,
        "rule_refs": deepcopy(protocol["facts"]["enabled"]["rule_refs"]),
    }
    organ = synth(protocol, {"enabled": False})["organs_at_risk"]["sample"]
    assert (organ["status"], organ["state"]) == ("excluded", "excluded by rule")
    assert [ref["rule_id"] for ref in organ["restriction_refs"]] == ["switch"]
    empty_excluded(organ)
    organ = synth(protocol, {"enabled": True})["organs_at_risk"]["sample"]
    assert (organ["status"], organ["state"]) == ("included", "included")
    assert organ["constructibility"] == {"equivalent": "full", "approximation": "partial"}[organ["definition_match"]]


def dependent_protocol():
    protocol = switch()
    ref = deepcopy(protocol["facts"]["enabled"]["rule_refs"])
    protocol["facts"]["choice"] = {"scope": "protocol", "type": "boolean", "question": "Use branch A?",
                                   "rule_refs": ref}
    protocol["volumes"] = [
        {
            "name": "Base", "role": "target", "dicom_type": "CTV",
            "include_when": {"equals": {"fact": "enabled", "value": True}, "rule_refs": ref},
            "rule_refs": ref, "constructibility": "full", "rules_not_executed": [],
            "steps": [{"id": "base_expand", "op": "expand", "inputs": ["seed"], "margin_mm": {"parameter": "size"},
                       "rule_refs": ref}],
        },
        {
            "name": "Child", "role": "target", "dicom_type": "PTV",
            "include_when": {"always": True, "rule_refs": ref},
            "rule_refs": ref,
            "variants": [
                {
                    "id": "v1", "constructibility": "full", "rules_not_executed": [],
                    "when": {"equals": {"fact": "choice", "value": True}, "rule_refs": ref},
                    "rule_refs": ref,
                    "steps": [{"id": "child_a", "op": "expand", "inputs": ["Base"],
                               "margin_mm": {"parameter": "size"}, "rule_refs": ref}],
                },
                {
                    "id": "v2", "constructibility": "full", "rules_not_executed": [],
                    "when": {"equals": {"fact": "choice", "value": False}, "rule_refs": ref},
                    "rule_refs": ref,
                    "steps": [{"id": "child_b", "op": "expand", "inputs": ["Base"],
                               "margin_mm": {"parameter": "size"}, "rule_refs": ref}],
                },
            ],
        },
    ]
    return protocol


def test_f1_6_every_variant_losing_its_operands_excludes_the_structure():
    protocol = dependent_protocol()
    for facts in ({"enabled": False}, {"enabled": False, "choice": True}, {"enabled": False, "choice": False}):
        child = volume(synth(protocol, facts, {"size": 1}), "Child")
        assert child["status"] == "excluded"
        assert child["state"] == "not indicated by the answers given"
        assert child["reason"] == "all_operands_excluded"
        assert child["unknown_facts"] == []


def test_f1_7_waiting_only_for_a_value():
    plan = plan_real("bladder-radical-2021", {"sex": "female", "alignment": "bony"}, {})
    ptv = volume(plan, "PTV_Bladder")
    assert (ptv["status"], ptv["state"], ptv["variant"]) == ("unresolved", "value to choose", "bony")
    assert ptv["unknown_facts"] == []
    assert ptv["unresolved_parameters"] == ["bony_other", "bony_sa"]
    assert ("A value is still to be chosen: unreduced margin in other directions, "
            "unreduced superior and anterior margin.") in explain(plan)


def overlapping_protocol():
    protocol = switch()
    ref = deepcopy(protocol["facts"]["enabled"]["rule_refs"])
    protocol["facts"] = {f"f{i}": {"scope": "protocol", "type": "boolean", "question": f"Fact {i}?",
                                   "rule_refs": ref} for i in range(13)}
    protocol["volumes"] = [{
        "name": "Taut", "role": "target", "dicom_type": "CTV",
        "include_when": {
            "any": [
                {"equals": {"fact": "f0", "value": True}, "rule_refs": ref},
                {"not": {"equals": {"fact": "f0", "value": True}, "rule_refs": ref}, "rule_refs": ref},
                *[{"equals": {"fact": f"f{i}", "value": True}, "rule_refs": ref} for i in range(1, 13)],
            ],
            "rule_refs": ref,
        },
        "rule_refs": ref, "constructibility": "full", "rules_not_executed": [],
        "steps": [{"id": "base_expand", "op": "expand", "inputs": ["seed"], "margin_mm": {"parameter": "size"},
                   "rule_refs": ref}],
    }]
    return protocol


def test_f1_8_tautology_hits_the_enumeration_limit():
    plan = synth(overlapping_protocol(), {}, {"size": 1})
    assert plan["enumeration"]["limit"] == LIMIT
    assert plan["enumeration"]["limit_reached"] == ["Taut"]
    assert [w["code"] for w in plan["warnings"] if w["code"] == "enumeration_limit"] == ["enumeration_limit"]
    taut = volume(plan, "Taut")
    assert taut["status"] == "unresolved" and len(taut["unknown_facts"]) == 13


def test_f1_8_overlap_on_partial_answers_is_not_an_error():
    protocol = overlapping_protocol()
    ref = deepcopy(protocol["facts"]["f0"]["rule_refs"])
    protocol["volumes"] = [{
        "name": "Overlap", "role": "target", "dicom_type": "CTV",
        "exclusivity": "checked_at_run_time",
        "include_when": {"always": True, "rule_refs": ref},
        "rule_refs": ref,
        "variants": [
            {
                "id": "va", "constructibility": "full", "rules_not_executed": [],
                "when": {"any": [{"equals": {"fact": f"f{i}", "value": True}, "rule_refs": ref}
                                 for i in range(13)], "rule_refs": ref},
                "rule_refs": ref,
                "steps": [{"id": "base_expand", "op": "expand", "inputs": ["seed"],
                           "margin_mm": {"parameter": "size"}, "rule_refs": ref}],
            },
            {
                "id": "vb", "constructibility": "full", "rules_not_executed": [],
                "when": {"equals": {"fact": "f0", "value": False}, "rule_refs": ref},
                "rule_refs": ref,
                "steps": [{"id": "overlap_b", "op": "expand", "inputs": ["seed"],
                           "margin_mm": {"parameter": "size"}, "rule_refs": ref}],
            },
        ],
    }]
    validate_protocol(protocol, SYNTH_SOURCES, SYNTH_TOPICS, SYNTH_VOCAB)
    partial = {f"f{i}": False for i in range(12)}
    plan = synth(protocol, partial, {"size": 1})
    overlap = volume(plan, "Overlap")
    assert overlap["status"] == "unresolved" and overlap["unknown_facts"] == ["f12"]
    plan = synth(protocol, dict(partial, f12=False), {"size": 1})
    overlap = volume(plan, "Overlap")
    assert (overlap["status"], overlap["variant"]) == ("included", "vb")
    assert overlap["outputs"]
    with pytest.raises(ValueError, match="multiple true variants"):
        synth(protocol, dict(partial, f12=True), {"size": 1})


def test_f1_8_protocols_stay_below_the_enumeration_limit():
    paths = sorted((DATA / "protocols").glob("*[0-9].json"))
    assert len(paths) == 15
    for path in paths:
        plan = plan_real(path.stem, {})
        assert plan["enumeration"]["limit"] == LIMIT
        assert plan["enumeration"]["limit_reached"] == []
        assert plan["enumeration"]["largest"] < LIMIT
