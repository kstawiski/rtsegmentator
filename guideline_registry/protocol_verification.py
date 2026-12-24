"""Bind an offline review record to the exact protocol file and cited passages."""
from datetime import date
from hashlib import sha256
import json
from pathlib import Path

from target_engine.spec import spec_hash
from .protocol_schema import check_schema, read_json
from .quotations import public_form, write_json, write_texts
from .watch import DATA


TOOL_VERSION = "2.4"
LISTS = ("organ_entries", "manual_evidence", "qualified_distances", "zero_distances", "clip_borders", "notes", "review_sheet")


def checker_digest():
    # Text mode translates CRLF and CR to LF before hashing.
    root = Path(__file__).parent
    files = [root / f"protocol_{part}.py" for part in ("schema", "evidence", "validation", "verification")]
    # Modules that validation itself imports decide what a record may certify.
    files.extend([root / "conditions.py", root / "quotations.py", root.parent / "target_engine" / "spec.py"])
    files.extend(root.parent / "schemas" / f"{name}-1.0.schema.json"
                 for name in ("guideline-protocol", "protocol-verification"))
    return spec_hash({path.name: path.read_text(encoding="utf-8") for path in files})


def record_path(path):
    return Path(str(path) + ".verification.json")


def _path(protocol, path):
    # Library callers may supply an edited object with no corresponding file.
    return Path(path) if path else DATA / "protocols" / (protocol["id"] + ".json")


def _same(value, other):
    """Compare two values whether or not either still holds its quotations."""
    return spec_hash(public_form(value)) == spec_hash(public_form(other))


def recorded_rows(protocol, path):
    """Return the review rows of each item, for a protocol whose quotations are not stored here."""
    try:
        record = read_json(record_path(_path(protocol, path)))
        check_schema(record, "protocol-verification")
    except (OSError, ValueError, RecursionError):
        return {}
    rows = {}
    if record["protocol_id"] == protocol["id"]:
        for row in record["review_sheet"]:
            rows.setdefault((row["volume"], row.get("variant"), row["step"], row["field"]), []).append(row)
    return rows


def verification(protocol, path, manifest, today=None, *, report, renew=False):
    path = _path(protocol, path)
    digest = spec_hash(protocol)
    if path.is_file():
        raw = path.read_bytes()
        if _same(json.loads(raw), protocol):
            digest = sha256(raw).hexdigest()
    result = dict(protocol_sha256=digest, quotations_verified_this_run=manifest is not None)
    saved = record_path(path)
    current = date.fromisoformat(today) if today else date.today()
    if manifest is not None:
        result.update(rules_sha256=manifest, date=current.isoformat(), tool_version=TOOL_VERSION)
    if renew and manifest is not None:
        return dict(result, status="verified")
    if not saved.is_file():
        return dict(result, status="absent")
    try:
        record = read_json(saved)
        # Version 1.1 predates protocol IDs and review sheets. Validate its
        # original fields, then force renewal even when the file hash matches.
        legacy = (isinstance(record, dict) and record.get("tool_version") == "1.1"
                  and not {"protocol_id", "review_sheet"}.intersection(record))
        if legacy:
            check_schema(dict(record, protocol_id=protocol["id"], review_sheet=[]), "protocol-verification")
            return dict(result, status="stale", warning="Changed tool version")
        check_schema(record, "protocol-verification")
    except (OSError, ValueError, RecursionError):
        return dict(result, status="absent", warning=f"Invalid verification record: {saved.name}")
    if record["protocol_id"] != protocol["id"]:
        return dict(result, status="foreign", warning=f"Record belongs to {record['protocol_id']}")
    if manifest is None:
        result.update({k: record[k] for k in ("rules_sha256", "date", "tool_version")})
    changed = [label for key, value, label in (
        ("protocol_sha256", digest, "protocol file"), ("tool_version", TOOL_VERSION, "tool version"),
        ("rules_sha256", manifest, "rule records")) if value is not None and record[key] != value]
    changed.extend(key for key in LISTS if key not in record or not _same(record[key], report[key]))
    reasons = ["Changed " + ", ".join(changed)] if changed else []
    if record.get("checker_sha256") != checker_digest():
        reasons.append("checker changed")
    try:
        if date.fromisoformat(record["date"]) > current:
            reasons.append("record dated after today")
    except (TypeError, ValueError):
        reasons.append("invalid record date")
    if reasons:
        return dict(result, status="stale", warning=". ".join(reasons))
    return dict(result, status="verified")


def _instruction(detail):
    direction = detail.get("direction", "")
    if "zero" in detail:
        label = "stated" if detail["zero"] == "stated" else "not stated"
        return f"{direction} 0 mm ({label})".strip()
    if "landmark" in detail:
        return f"{direction} border, {detail['landmark']} landmark"
    if "unit" not in detail:
        return f"{direction} side"
    if "options" in detail:
        value = "options " + ", ".join(map(str, detail["options"]))
    elif "range" in detail:
        value = "{min}–{max}".format(**detail["range"])
    else:
        value = str(detail["value"])
    return " ".join(filter(None, [direction, detail.get("qualifier"), value, detail["unit"]]))


def sheet_markdown(protocol_id, report):
    lines = [f"# Evidence review for {protocol_id}", "",
             "Check each entry against the source before release. Automatic checks detect transcription errors.", ""]

    def citations(refs):
        for ref in refs:
            lines.extend([f"{ref['source_id']} · {ref['rule_id']} · {ref['locator']}", "",
                          f"Full quotation — {ref['quote']}", ""])

    lines.extend(["## Organs at risk", ""])
    for entry in report["organ_entries"]:
        lines.extend([f"### {entry['name']} ({entry['key']})", "",
                      f"Mask task — {entry['task']} · Label — {entry['label']}", "",
                      f"Declared match — {entry.get('definition_match', '—')}", "",
                      entry.get("definition_note", "—"), ""])
        citations(entry["rule_refs"])
    lines.extend(["## Optional distances", ""])
    for row in report["review_sheet"]:
        if row["encoded"].get("qualifier") == "optional":
            lines.extend([f"- {row['volume']} / {row['step']} / {row['field']} — optional distance "
                          f"({_instruction(row['encoded'])})", ""])
    for row in report["review_sheet"]:
        title = " / ".join(row[k] for k in ("volume", "variant", "step", "field", "parameter") if k in row)
        value = _instruction(row["encoded"])
        lines.extend([f"## {title}", "", row["operation"], "", f"**{value}** ({row['mode']})", "",
                      f"{row['source_id']} · {row['rule_id']} · {row['locator']}", "",
                      f"Clause — {row['clause']}", "", f"Full sentence — {row['sentence']}", ""])
        citations(row["rule_refs"])
        if row["conditional"]:
            lines.extend(["**Condition word in sentence**", ""])
        if row.get("reason_code") == "other":
            lines.extend(["**unchecked by program**", ""])
        if row["mode"] == "manual":
            codes = row["reason_code"]
            label = ", ".join(codes) if isinstance(codes, list) else codes
            lines.extend([f"**Check ({label})** {row['note']}", ""])
    return "\n".join(lines)


def write_verification(path, report):
    metadata = report["evidence_verification"].copy()
    if not metadata.pop("quotations_verified_this_run"):
        raise ValueError("verification requires rule records")
    metadata.pop("status")
    metadata.pop("warning", None)
    metadata["protocol_id"] = read_json(path)["id"]
    metadata["tool_version"] = TOOL_VERSION
    if sha256(path.read_bytes()).hexdigest() != metadata["protocol_sha256"]:
        raise ValueError("protocol changed during verification")
    destination = record_path(path)
    record = {**metadata, **{key: report[key] for key in LISTS}}
    record["checker_sha256"] = checker_digest()
    check_schema(record, "protocol-verification")
    write_texts(path, read_json(path), record)
    write_json(destination, public_form(record), sort_keys=True)
    return destination
