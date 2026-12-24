"""Project portal records for review without evaluating clinical conditions."""
from functools import lru_cache
import json
from pathlib import Path


def protocol_summary(entry, sources):
    currency = entry["currency"]
    evidence = entry["evidence_verification"]
    result = {k: entry[k] for k in ("id", "title", "site", "setting", "topic")}
    result.update(
        source={k: entry["source"][k] for k in ("id", "year", "status")},
        currency=dict(last_checked=currency["last_checked"], stale=currency["stale"],
                      newer_current_sources=len(currency["newer_current_sources"])),
        evidence_verification=dict(status=evidence["status"], date=evidence.get("date")),
        question_count=len(entry["facts"]))
    for key in ("up_to_date", "attention", "report_complete"):
        if key in currency:
            result["currency"][key] = currency[key]
    if sources:
        for key in ("model_sources", "supplied_sources"):
            result[key] = []
            for item in entry[key]:
                available = item.get("available")
                if "status" in item:
                    available = item["status"] == "available"
                details = {k: item[k] for k in ("task", "alternative", "status", "reason") if k in item}
                result[key].append(dict(name=item["input"], roi=item["roi"], required=item["required"],
                                        available=available, **details))
    return result


def readable(condition):
    """The inclusion condition without its internal rule references."""
    if isinstance(condition, dict):
        return {key: readable(item) for key, item in condition.items() if key != "rule_refs"}
    if isinstance(condition, list):
        return [readable(item) for item in condition]
    return condition


def concise(value, keep_rule_id=False):
    if isinstance(value, list):
        return [concise(v, keep_rule_id) for v in value]
    if isinstance(value, dict):
        # Stored plans may arrive with keys sorted, including citations before the sentence.
        result = {"reason": value["reason"]} if "reason" in value else {}
        for key, item in value.items():
            if key == "rule_refs":
                result[key] = list(dict.fromkeys(
                    f'{ref["source_id"]}, {ref.get("place") or ref["locator"]} ({ref["rule_id"]})'
                    for ref in item))
            elif key not in ("quote", "clauses", "border_clause") and (keep_rule_id or key != "rule_id"):
                result[key] = concise(item, keep_rule_id)
        return result
    return value


def _citation_key(ref):
    return ref["source_id"], ref.get("place") or ref.get("locator"), ref["rule_id"]


def advice_without_listed(record):
    """Drop advice citations that the structure's own rule_refs already list."""
    listed = {_citation_key(ref) for ref in record.get("rule_refs", [])}
    advice = []
    for item in record["advice"]:
        kept = [ref for ref in item.get("rule_refs", []) if _citation_key(ref) not in listed]
        if kept or "rule_refs" not in item:
            advice.append(dict(item, rule_refs=kept) if "rule_refs" in item else dict(item))
        else:
            advice.append({key: value for key, value in item.items() if key != "rule_refs"})
    return advice


def structure(record, organ=False):
    result = {key: value for key, value in record.items() if key != "facts_used"}
    if "advice" in result and "rule_refs" in result:
        result["advice"] = advice_without_listed(result)
    for key in ("condition", "include_when"):
        if key in result:
            result[key] = readable(result[key])
    if organ:
        # Mirror the portal's organ export labels, independently of inclusion.
        result.setdefault("role", "organ_at_risk")
        result.setdefault("dicom_type", "ORGAN")
    return result


def open_question(item, fact):
    result = dict(item)
    if fact is None:  # The protocol has changed since the plan was made.
        return result
    result.update(type=fact["type"], kind=fact.get("kind"),
                  values=[True, False] if fact["type"] == "boolean" else fact["values"])
    labels = fact.get("labels")
    if not labels and fact.get("readings"):
        labels = {value: reading["label"] for value, reading in fact["readings"].items()
                  if reading.get("label")}
    if labels:
        result["labels"] = labels
    return result


def compact_plan(plan, entry):
    result = dict(plan)
    questions = {q["key"]: q for q in entry["facts"]}
    result["unknown_facts"] = {key: open_question(item, questions.get(key))
                               for key, item in plan.get("unknown_facts", {}).items()}
    if "unanswered_not_needed" in plan:
        result["unanswered_not_needed"] = {key: open_question(item, questions.get(key))
                                           for key, item in plan["unanswered_not_needed"].items()}
    result["volumes"] = [structure(v) for v in plan["volumes"]]
    result["organs_at_risk"] = {k: structure(v, True) for k, v in plan.get("organs_at_risk", {}).items()}
    result["unresolved_parameters"] = sorted({key for v in plan["volumes"]
                                              for key in v.get("unresolved_parameters", [])})
    if "currency" in result:
        result["currency"] = dict(plan["currency"])
        result["currency"].setdefault("newer_current_sources", [
            source for w in result.get("warnings", []) if w["code"] == "newer_current_source"
            and w["detail"]["source_id"] == plan["source"]["id"] and w["detail"]["topic"] == plan["topic"]
            for source in w["detail"]["newer_sources"]])
    result["details"] = ("For full conditions, rule records and available quotations, "
                         "call rtseg_plan_structure with the same case and structure_name.")
    manual = result.pop("manual_evidence", None)
    result = concise(result)
    if manual is not None:
        result["manual_evidence"] = concise(manual, keep_rule_id=True)
    return result


@lru_cache(maxsize=1)
def model_titles():
    catalog = Path(__file__).resolve().parents[1] / "static" / "ui-catalog.json"
    if not catalog.is_file():
        return {}
    return {name: entry.get("title") for name, entry in json.loads(catalog.read_text())["overrides"].items()}


def models(catalog, query="", modality=""):
    words = query.casefold().split()
    for item in catalog:
        name = item["name"]
        title = item.get("title") or model_titles().get(name) or name.replace("_", " ")
        modes = item.get("modalities") or [item.get("modality", "")]
        if modality and modality.upper() not in [str(mode).upper() for mode in modes]:
            continue
        if not all(word in f"{name} {title}".casefold() for word in words):
            continue
        description = str(item.get("structures") or item.get("description") or "")
        if len(description) > 72:
            description = description[:72].rsplit(" ", 1)[0] + "..."
        yield dict(name=name, title=title, modality=modes[0] if len(modes) == 1 else modes,
                   structures=description, **({} if item.get("enabled", True) else dict(available=False)))


def build_structure(record):
    summary = {key: value for key, value in record.items() if key not in ("inputs", "rules_not_executed")}
    if "inputs" in record:
        summary["inputs_used"] = list(record["inputs"])
    if "rules_not_executed" in record:
        summary["unexecuted_rule_count"] = len(record["rules_not_executed"])
    return summary


def outcome(counts):
    built = counts["complete"] + counts["partial"]
    manual = counts["manual_only"]
    missing = counts["not_constructed"]
    parts = ["No contour was built." if not built else
             "1 contour was built." if built == 1 else f"{built} contours were built."]
    if manual:
        parts.append("1 structure needs manual work." if manual == 1 else f"{manual} structures need manual work.")
    if missing:
        parts.append("1 structure was not constructed." if missing == 1 else f"{missing} structures were not constructed.")
    return " ".join(parts)
