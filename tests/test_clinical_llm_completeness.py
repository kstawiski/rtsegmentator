"""Walk every plan leaf. New fields must have a reader check or a documented reason."""
import re
from html import unescape

import pytest

from clinical_llm import explain
from clinical_llm.facts import DATA
from guideline_registry import currency_state
from guideline_registry.protocol_schema import read_json
from guideline_registry.quotations import read_protocol
from guideline_registry.protocol_validation import validate_structure
from guideline_registry.resolver import resolve_validated
from guideline_registry.source_sections import clinician_locator

ORIGIN = {"model": "segmentation", "supplied_rtstruct": "supplied contour"}
QUALIFIERS = {"minimum": "at least ", "maximum": "at most ", "approximate": "about ", "optional": "optionally "}


def cases(protocol):
    """Empty, fully answered, then the portable case matrix from cases.py."""
    yield {}, {}
    facts = {k: True if v["type"] == "boolean" else
             v["values"][:1] if v["type"] == "enum_set" else v["values"][0]
             for k, v in protocol["facts"].items()}
    if protocol["id"] == "prostate-nodes-nrg-2021":
        facts["clinical_pelvic_nodes"] = "positive"
    yield facts, {k: v["range"]["min"] if "range" in v else v["options"][0]
                  for k, v in protocol["parameters"].items()}
    if protocol["id"] == "rectum-ctv-international-2016":
        yield {}, {}
        base = {k: False if v["type"] == "boolean" else "unknown" for k, v in protocol["facts"].items()}
        patterns = ["", "ct4 anterior_organ", "ct4 sphincter_infiltration", "ct4", "mesorectal_n2",
                    "posterior_positive", "anterior_positive", "abdominal_positive", "inguinal_positive",
                    "extramesorectal_node", "lower_vagina", "anal_canal", "external_sphincter sphincter_infiltration",
                    "massive_extension sphincter_infiltration", "direct_irf", "direct_irf superficial_apr",
                    "direct_irf superficial_apr external_sphincter sphincter_infiltration"]
        for pattern in patterns:
            row = dict(base, **dict.fromkeys(pattern.split(), True))
            for reading in ["unknown", *protocol["facts"]["anterior_nodes"]["values"]]:
                yield dict(row, anterior_nodes=reading), {}
            if row["direct_irf"] or row["external_sphincter"]:
                for reading in ("entire", "omission"):
                    yield dict(row, apr_reading=reading), {}
            if any(row[k] for k in ("posterior_positive", "abdominal_positive", "inguinal_positive",
                                    "extramesorectal_node")):
                for reading in ("text", "table"):
                    yield dict(row, ein_reading=reading), {}
    if protocol["id"] == "rectum-gtv-estro-2026":
        for boost in (True, False):
            yield dict(nodal_or_deposit_disease=True, nodal_boost_planned=boost, apply_nodal_margin=False), {}
    if protocol["id"] == "pelvic-oar-rtog-2012":
        for category in ("GU", "GI", "GYN", "unknown"):
            for sex in (["male", "female"] if category in ("GU", "GI") else ["unknown"]):
                yield dict(tumor_category=category, sex=sex,
                           uterine_applicator=True if category == "GYN" else "unknown"), {}


# Machine fields and duplicate representations. Conditions and refs are proof
# trees. The summary gives their result, with restriction and reading citations.
PRIVATE = {
    "schema schema_version protocol_id spec_sha256": "file format and lookup keys",
    "evidence_verification.protocol_sha256 evidence_verification.rules_sha256 "
    "evidence_verification.tool_version evidence_verification.quotations_verified_this_run":
        "verification provenance, separate from status and date",
    "enumeration.limit enumeration.largest": "search diagnostics below the limit",
    "currency.age_days currency.current_sources currency.report_complete currency.report_date "
    "currency.last_screened_through currency.stale currency.unscreened_candidates currency.up_to_date":
        "index bookkeeping summarized by topic dates and warnings",
    "source.doi source.pmid source.topics source.status source.corrections.type source.corrections.pmid "
    "source.id "
    "warnings.detail.corrections.type warnings.detail.corrections.pmid":
        "alternate index identifiers and metadata for the cited documents and notices",
    "facts.* answered_questions.answer volumes.facts_used.* volumes.evaluation volumes.constructibility "
    "volumes.dicom_type volumes.part_of_target.warnings":
        "raw facts, export class and intermediate decisions duplicated by answers, final states and notices",
    "anatomy.*.required anatomy.*.source.kind anatomy.*.source.task anatomy.*.source.roi "
    "organs_at_risk.*.source.kind organs_at_risk.*.source.task organs_at_risk.*.source.roi "
    "organs_at_risk.*.required organs_at_risk.*.alternatives.kind organs_at_risk.*.alternatives.task "
    "organs_at_risk.*.alternatives.roi": "segmentation routing and unused alternatives",
    "volumes.outputs.steps.id manual_evidence.step manual_evidence.rule_id manual_evidence.reason_code manual_evidence.variant "
    "manual_evidence.parameter manual_evidence.field parameters.*.clauses parameters.*.evidence_check.mode "
    "parameters.*.evidence_check.reason_code parameters.*.evidence_check.note volumes.qualified_distances.step "
    "volumes.qualified_distances.rule_id volumes.qualified_distances.value_mm volumes.qualified_distances.parameter":
        "compiler references and evidence metadata duplicated by active distances and manual notes",
    "warnings.detail.newer_sources.id": "lookup key; the newer document is named by its title and year",
    "warnings.code warnings.detail.count": "machine classification and count of repeated evidence records",
    "organ_protocols.id organ_protocols.topic": "catalog link keys, with the linked protocol title shown instead",
}
PRIVATE_PATHS = {key for group in PRIVATE for key in group.split()}
MAPS = {"anatomy", "organs_at_risk", "parameters", "facts", "facts_used", "inputs_used",
        "unknown_facts", "unanswered_not_needed", "source_conflicts", "readings", "parameter_selections"}


def leaves(node, path="", parents=()):
    if isinstance(node, dict):
        for key, child in node.items():
            segment = "*" if path.split(".")[-1] in MAPS else key
            yield from leaves(child, (path + "." + segment).strip("."), parents + ((node, key),))
    elif isinstance(node, list):
        for child in node:
            yield from leaves(child, path, parents)
    elif node is not None:
        yield path, node, parents


def check_plan(plan, text):
    assert text.count(plan["clinical_decision"]) == 1
    assert "Not included." not in text
    sections = {}
    for entry in [*plan["volumes"], *plan["organs_at_risk"].values()]:
        part = text.split("## " + entry["name"] + " (", 1)[1].split("\n## ", 1)[0]
        sections[entry["name"]] = part
        state = entry["status"]
        if state == "included":
            if entry.get("outputs"):
                expected = {"partial": "Will be built in part. Manual work remains.",
                            "full": "Will be built by rule."}[entry["effective_constructibility"]]
            elif entry.get("executed_steps"):
                expected = f"Will be copied from the {ORIGIN[entry['source']['kind']]}" + (
                    ". Manual work remains." if entry.get("rules_not_executed") else "")
            else:
                expected = "To be drawn manually."
        else:
            expected = {"unresolved": "Not decided yet.", "excluded": "Not indicated by the answers given.",
                        "no_applicable_rule": "No rule of the guideline applies to these answers."}[state]
            if entry.get("state") == "excluded by rule":
                expected = "Excluded by a rule of the guideline."
            assert "Manual work:" not in part
        assert part.split("] ", 1)[1].startswith(expected)
        assert ("Executed:" in part) == bool(entry.get("outputs") or entry.get("executed_steps"))
        if entry.get("common_manual_rules"):
            assert "Holds under every answer:" in part
        if entry.get("variant"):
            assert "Selected variant" not in part
    for path, value, parents in leaves(plan):
        path = path.replace("additional_topics.", "currency.").replace("additional_sources.", "source.")
        parent, field = parents[-1]
        if path in PRIVATE_PATHS:
            continue
        if path.endswith("restriction_refs.rule_id"):
            continue  # lookup key; the quotation, source and place are shown
        if path.endswith("restriction_refs.locator"):
            try:
                value = clinician_locator(value)
            except (KeyError, ValueError):
                pass  # the summary falls back to the locator
        if path.endswith("qualified_distances.notice") and value == "optional distance":
            continue  # stated by the sentence on the optional qualifier
        if set(path.split(".")) & {"condition", "include_when", "rule_refs"}:
            if not (path.startswith("source_conflicts.*.readings.") and field == "quote"):
                continue
        scope = text
        if path.startswith(("volumes.", "organs_at_risk.")):
            entry = parents[1 if path.startswith("volumes.") else 2][0]
            scope = sections[entry["name"]]
            if path == "volumes.outputs.name" and value == entry["name"]:
                assert "## " + value + " (" in text
                continue
            if field == "unresolved_parameters":
                value = "Choose the " + (plan["parameters"][value].get("label") or value.replace("_", " "))
            if field == "name" and parent is entry:
                continue  # heading matched above
            if field in ("state", "status", "effective_constructibility", "constructibility",
                         "action", "variant") and parent is entry:
                continue  # opening sentence and variant checked above
            if ".companions." in path and field in ("status", "constructibility", "outputs"):
                assert parent["name"] in sections  # checked at the companion's own heading
                continue
            if field == "role" and value == "organ_at_risk":
                value = "Organ at risk"
            if field == "unknown_facts":
                value = plan["unknown_facts"][value]["question"].replace("_", " ")
            if field == "executed_steps":
                trace = scope.split("Executed:", 1)[1].split("\n\n", 2)[1]
                if entry.get("executed_steps"):
                    assert f"Copy {entry['name']} from the {ORIGIN[entry['source']['kind']]}." in trace
                else:
                    expected = value
                    for data in plan["anatomy"].values():
                        source = data.get("source", {})
                        if source.get("kind") == "model":
                            roi = source["roi"]
                            expected = expected.replace(roi, roi.replace("_", " "))
                    match = re.fullmatch(
                        r"Expand (.+), margin ([\d.]+ mm)(?: \((minimum|maximum|approximate|optional)\))?\.",
                        expected)
                    if match:
                        source, amount, qualifier = match.groups()
                        direction = (" in all directions"
                                     if "isotropic expansion" in (entry.get("role") or "").lower() else "")
                        if qualifier == "optional":
                            expected = f"Expanded {source} by {amount}{direction}, optionally."
                        else:
                            expected = (f"Expanded {source} by {QUALIFIERS.get(qualifier, '')}"
                                        f"{amount}{direction}.")
                    else:
                        expected = re.sub(
                            r"([\d.]+ mm)( toward [a-z]+)? \((minimum|maximum|approximate|optional)\)",
                            lambda m: QUALIFIERS[m.group(3)] + m.group(1) + (m.group(2) or ""), expected)
                        expected = re.sub(r" \(not stated\)", "", expected)
                    # A single selected margin is written with its own value: "GTV: Expanded by 2 mm."
                    selected = re.fullmatch(
                        r"Expanded (.+) by (?:at least |at most |about )?([\d.]+ mm)(?:, optionally)?\.", expected)
                    assert expected in trace or (
                        selected and f"{selected[1]}: Expanded by {selected[2]}." in trace)
                continue
            if field == "definition_match":
                assert parent["definition_note"] in scope or entry["status"] != "included"
                continue
            if entry["status"] == "excluded" and (field in ("reason", "definition_note", "anatomy")
                                                  or path.endswith(".advice.text")):
                continue  # inactive instructions and advice do not apply
            if field == "definition_note" and parent is entry and entry["status"] != "included" and (
                    entry["definition_match"] == "unavailable"):
                continue  # no organ copy
            if field == "anatomy":
                continue  # linkage to visual references or executed inputs
            if field == "qualifier":
                value = {"minimum": "as a minimum", "approximate": "about",
                         "optional": "calls this distance optional"}[value]
            if ".zero_distances." in path:
                side = parent["field"].removesuffix("_mm").replace("_", " ").capitalize()
                meaning = "cited passage gives no distance" if parent["zero"] == "not_stated" else "guideline states zero"
                assert f"{side} 0 mm. The {meaning}." in scope or not entry["outputs"]
                continue
            if path == "volumes.qualified_distances.field":
                assert "Guideline distances:" in scope or not entry["outputs"]
                continue
            if path == "volumes.outputs.parameters.*":
                value = f"{value} {plan['parameters'][field]['unit']}"
        elif path.startswith("anatomy."):
            key = parents[1][1]
            assert field in ("definition_note", "definition_match")
            if key not in plan["visual_references"]:
                continue  # unused catalogue entry, active copies checked via inputs_used
            value = parent["definition_note"]
        elif path.startswith("parameters."):
            key = parents[1][1]
            assert field in ("min", "max", "unit", "qualifier", "label")
            if key not in plan["parameter_selections"] and not any(
                    key in v["unresolved_parameters"] for v in plan["volumes"]):
                continue  # inactive catalogue range
            parameter = plan["parameters"][key]
            if field == "label":
                assert value in scope or (value[:1].upper() + value[1:]) in scope, (path, value)
                continue
            bounds, unit = parameter["range"], parameter["unit"]
            value = f"{bounds['min']} {unit} to {bounds['max']} {unit}"
        elif path == "parameter_selections.*":
            scope = text.split("## Selected values")[1]
            value = f"{value} {plan['parameters'][field]['unit']}"
        elif path.startswith("answered_questions."):
            scope = text.split("## Answers given")[1].split("\n## ")[0]
            assert field in ("question", "label")
            value = parent["question"].replace("_", " ") + " " + parent["label"]
        elif path in ("unknown_facts.*.question", "unanswered_not_needed.*.question"):
            heading = "Open questions" if path.startswith("unknown") else "These questions cannot change the plan"
            scope = text.split("## " + heading + "\n")[1].split("\n## ")[0]
            value = value.replace("_", " ")
        elif path == "source_conflicts.*.value":
            value = "Reading: " + ("not chosen" if value == "unknown" else parent["readings"][value]["label"])
        elif path == "evidence_verification.status":
            value = "Quotations verified on " if value == "verified" else value
        elif field == "reviewed":
            value = "Reviewed on " if value else "Not reviewed."
        elif field == "visual_references":
            scope = text.split("## Figures to consult")[1].split("\n## ")[0]
            value = plan["organs_at_risk"].get(value, {}).get("name", value.replace("_", " "))
        elif field in ("question", "note"):
            value = value.replace("_", " ") if field == "question" else value
            if path == "manual_evidence.note":
                scope = sections[parent["volume"]]
        elif field == "encoder_notes":
            scope = text.split("## Notes on this protocol")[1].split("\n## ")[0]
            value = value.replace("unknown_facts", "Open questions").replace(
                "unanswered_not_needed", "These questions cannot change the plan")
        elif field == "message" and "target" in parent["detail"]:
            assert text.count(value) == 1
            scope = text.split("## " + parent["detail"]["target"] + "\n")[1]
        assert str(value) in scope, (path, value)


@pytest.mark.parametrize("path", sorted((DATA / "protocols").glob("*[0-9].json")), ids=lambda p: p.stem)
def test_plan_fields(path):
    protocol = read_protocol(path)
    sources = read_json(DATA / "sources.json")
    currency = currency_state(None, 90, data=DATA)
    report = validate_structure(protocol, sources, currency)
    for facts, parameters in cases(protocol):
        case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0", protocol_id=path.stem,
                    facts=facts, parameter_selections=parameters)
        plan = resolve_validated(protocol, case, sources, currency, report)[1]
        text = unescape(explain(plan))
        check_plan(plan, text)
        if not facts:
            with pytest.raises(AssertionError):
                check_plan(plan, text.replace(plan["clinical_decision"], ""))
            first = plan["volumes"][0] if plan["volumes"] else next(iter(plan["organs_at_risk"].values()))
            first["new_reader_field"] = "An unreported requirement."
            with pytest.raises(AssertionError, match="new_reader_field"):
                check_plan(plan, text)
