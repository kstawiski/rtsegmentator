"""Local guideline index, checks of report coverage and explicit review decisions."""

import json
import re
from datetime import date, datetime, timezone
from functools import lru_cache
from graphlib import TopologicalSorter
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

from .remote import Client, filtered, normalize
from .watch import DATA, match, notices, read, save, selected, snapshots


def report_path(path=None):
    if not path:
        return None
    path = Path(path)
    return path / "watch_report.json" if path.is_dir() else path


def _report(path):
    if not path:
        raise ValueError("Supply --report")
    report = read(report_path(path))
    if date.fromisoformat(report["date"]).isoformat() != report["date"]:
        raise ValueError("Expected an ISO report date")
    return report


def unindexed(report):
    return report.get("candidates", [])


def pending(records, report, topic):
    return [r for r in records if r["status"] == "candidate" and topic in r["topics"]]


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@lru_cache(maxsize=2)
def _schema(name):
    return read(DATA.parent / "schemas" / f"guideline-{name}-1.0.schema.json")


def _check(value, rule, path):
    """Evaluate the keywords in the two index schemas without a runtime dependency."""

    def satisfies(branch):
        try:
            _check(value, branch, path)
            return True
        except ValueError:
            return False

    if "anyOf" in rule and not any(map(satisfies, rule["anyOf"])):
        raise ValueError(f"{path} does not match any allowed value")
    if "if" in rule:
        _check(value, rule.get("then" if satisfies(rule["if"]) else "else", {}), path)
    kind = rule.get("type")
    types = dict(array=list, object=dict, string=str, integer=int, boolean=bool, null=type(None))
    if kind and type(value) is not types[kind]:
        raise ValueError(f"{path} expected {kind}")
    if ("enum" in rule and value not in rule["enum"]) or ("const" in rule and value != rule["const"]):
        raise ValueError(f"{path} invalid value {value}")
    if isinstance(value, dict):
        for key in rule.get("required", []):
            if key not in value:
                raise ValueError(f"{path}.{key} required")
        for key, item in value.items():
            child = rule.get("properties", {}).get(key)
            if child is not None:
                _check(item, child, f"{path}.{key}")
            elif rule.get("additionalProperties") is False:
                raise ValueError(f"{path}.{key} unknown field")
    elif kind == "array":
        if len(value) < rule.get("minItems", 0):
            raise ValueError(f"{path} too few items")
        if rule.get("uniqueItems") and len({json.dumps(i, sort_keys=True) for i in value}) != len(value):
            raise ValueError(f"{path} duplicate item")
        for i, item in enumerate(value):
            label = item.get("id", i) if isinstance(item, dict) else i
            _check(item, rule["items"], f"{path}[{label}]")
    elif kind == "string":
        if not re.search(rule.get("pattern", ""), value):
            raise ValueError(f"{path} invalid string")
        if rule.get("format") == "date-time":
            datetime.fromisoformat(value.replace("Z", "+00:00"))
        if rule.get("format") == "date":
            date.fromisoformat(value)
        if rule.get("format") == "uri" and (not urlsplit(value).hostname or re.search(r"\s", value)):
            raise ValueError(f"{path} invalid URL")
    elif kind == "integer" and not rule["minimum"] <= value <= rule["maximum"]:
        raise ValueError(f"{path} out of range")


def _unique(rows, key):
    seen = {}
    for row in rows:
        value = row[key]
        if value is not None:
            if value in seen:
                raise ValueError(f"Duplicate {key} {value} on {seen[value]['id']} and {row['id']}")
            seen[value] = row
    return seen


def _current(records, topic):
    return [r["id"] for r in records if r["status"] == "current" and topic in r["topics"]]


def _validate(topics, records, stored, *, allow_new_pages=False):
    _check(topics, _schema("topics"), "topics")
    if isinstance(records, list):
        for record in records:
            for key in ("doi", "shared_doi"):
                if isinstance(record, dict) and isinstance(record.get(key), str):
                    record[key] = normalize(record[key])
    _check(records, _schema("sources"), "sources")
    known = _unique(topics, "id")
    by_id = _unique(records, "id")
    _unique(records, "pmid")
    _unique(records, "doi")
    for r in records:
        sid = r["id"]
        if set(r["topics"]) - known.keys():
            raise ValueError(f"{sid} unknown topics {sorted(set(r['topics']) - known.keys())}")
        if "shared_doi" in r and (r["doi"] or not r["pmid"]):
            raise ValueError(f"{sid} shared DOI needs a PMID and no primary DOI")
        if "watch" in r:
            if not r.get("url") or not r.get("version"):
                raise ValueError(f"{sid} requires a URL and version")
            watch = r["watch"]
            if watch["mode"] == "manual" and watch.keys() & {"state", "version_pattern", "revision_pattern", "pending"}:
                raise ValueError(f"{sid} manual watch cannot have an automatic state or pattern")
            for key in ("version_pattern", "revision_pattern"):
                if key in watch:
                    try:
                        re.compile(watch[key])
                    except re.error as exc:
                        raise ValueError(f"{sid} invalid {key} {exc}") from exc
            if "revision_pattern" in watch and "version_pattern" not in watch:
                raise ValueError(f"{sid} revision pattern requires a version pattern")
            if "state" in watch:
                if isinstance(watch["state"], dict) != ("revision_pattern" in watch):
                    raise ValueError(f"{sid} incompatible revision state")
                if "version_pattern" not in watch and not re.fullmatch("[a-f0-9]{64}", watch["state"]):
                    raise ValueError(f"{sid} invalid text digest")
        if r["status"] == "superseded" and not r["superseded_by"]:
            raise ValueError(f"{sid} has no replacement")
        for key, inverse in (("supersedes", "superseded_by"), ("superseded_by", "supersedes")):
            for other in r[key]:
                if other == sid or other not in by_id or sid not in by_id[other][inverse]:
                    raise ValueError(f"{sid} invalid reciprocal link {key} {other}")
        if r["status"] == "superseded":
            covered = {key for other in r["superseded_by"] for key in by_id[other]["topics"]}
            missing = set(r["topics"]) - covered
            if missing:
                raise ValueError(f"{sid} uncovered topics {sorted(missing)}")
    TopologicalSorter({r["id"]: r["superseded_by"] for r in records}).prepare()
    for t in topics:
        diff = set(_current(records, t["id"])) ^ set(t["current_sources"])
        if diff:
            raise ValueError(f"{t['id']} inconsistent current_sources {sorted(diff)}")
        for url in t["index_pages"]:
            if url not in stored:
                if allow_new_pages:
                    continue
                raise ValueError(f"{t['id']} missing snapshot {url}")
            snapshot = stored[url][1]
            patterns = snapshot.get("ignore_patterns", [])
            if not isinstance(patterns, list) or not all(isinstance(p, str) for p in patterns):
                raise ValueError(f"{url} requires a list of ignore patterns")
            for pattern in patterns:
                try:
                    re.compile(pattern)
                except re.error as exc:
                    raise ValueError(f"{url} invalid ignore pattern {exc}") from exc
            allow_empty = snapshot.get("allow_empty") is True and bool(snapshot.get("accept_note", "").strip())
            filtered(snapshot["links"], patterns, allow_empty=allow_empty)


def validate(data=DATA, *, allow_new_pages=False):
    topics = read(data / "topics.json")
    records = read(data / "sources.json")
    _validate(topics, records, snapshots(data), allow_new_pages=allow_new_pages)
    return topics, records


def _write(data, topics, records, reset=()):
    for t in topics:
        current = _current(records, t["id"])
        if set(current) != set(t["current_sources"]):
            t["current_sources"] = current
            t["last_screened_through"] = None
        if t["id"] in reset:
            t["last_screened_through"] = None
    _validate(topics, records, snapshots(data), allow_new_pages=True)
    for name, value in (("sources", records), ("topics", topics)):
        path = data / f"{name}.json"
        if read(path) != value:
            save(path, value)


def _find(records, id=None, pmid=None):
    if bool(id) == bool(pmid):
        raise ValueError("Supply exactly one --id or --pmid")
    matches = [r for r in records if (r["id"] == id if id else r["pmid"] == pmid)]
    if len(matches) != 1:
        raise ValueError(f"Expected one indexed source for {id or pmid}. Ingest the report first")
    return matches[0]


def _text(value):
    if not value or not value.strip():
        raise ValueError("Supply a nonempty note or reason")
    return value.strip()


def _candidate(item, day, note, found_by):
    record = {
        key: item.get(key)
        for key in ("title", "first_author", "journal", "year", "pmid", "pmcid", "topics", "issuing_body")
    }
    for key in ("url", "version", "watch", "publication_types", "publication_date", "comments"):
        if key in item:
            record[key] = item[key]
    pmid = record["pmid"]
    doi = normalize(item.get("doi")) or None
    if pmid:
        sid = f"pmid-{pmid}"
    elif doi:
        sid = "doi-" + digest(doi)[:16]
    else:
        sid = "web-" + digest([item["url"], item["version"]])[:16]
    if item.get("shared_with") and doi:
        record["shared_doi"] = doi
        doi = None
    record.update(
        id=sid,
        doi=doi,
        status="candidate",
        status_reason=_text(note),
        found_by=found_by,
        document_type=None,
        added_on=date.today().isoformat(),
        checked_on=day,
        supersedes=[],
        superseded_by=[],
        corrections=[],
    )
    return record


def _family(kind):
    # Reverse PubMed and Crossref links refer to the original publication.
    name = kind.casefold().removeprefix("crossref ").removeprefix("updated-by ")
    name = re.sub(r"[ _-]", "", name)
    for family, names in (
        ("correction", ("erratumin", "erratum", "correctionin", "correction", "corrigendumin",
                        "corrigendum", "iscorrectedby", "hascorrection")),
        ("retraction", ("retractionin", "retraction", "isretractedby", "hasretraction")),
        ("concern", ("expressionofconcernin", "expressionofconcern", "hasexpressionofconcern",
                     "isexpressionofconcernby", "isconcernedby")),
        ("update", ("updatein", "update", "isupdatedby", "hasupdate", "updatedby")),
    ):
        if name in names:
            return family
    return None


def _dois(entry):
    result = set()
    for token in re.findall(r"(?<![\w.])10\.\d{4,9}/[^\s<>\"']+", entry["citation"] or ""):
        token = token.rstrip(".,;")
        for left, right in ("()", "[]", "{}"):
            while token.endswith(right) and token.count(right) > token.count(left):
                token = token[:-1]
        result.add(normalize(token))
    return result


def _same_notice(old, notice):
    if all(old[k] == notice[k] for k in ("type", "pmid", "citation")):
        return True
    family = _family(old["type"])
    if not family or family != _family(notice["type"]):
        return False
    first, second = _dois(old), _dois(notice)
    if first and second and first != second:
        return False
    if old["pmid"] and notice["pmid"]:
        return old["pmid"] == notice["pmid"]
    return bool(first and second)


def _merge_notices(record, row):
    merged = []
    for entry in record["corrections"] + [
        dict(n, reviewed=False, reviewed_on=None, review_note=None) for n in notices(row)
    ]:
        match = next((old for old in merged if _same_notice(old, entry)), None)
        if match is None:
            merged.append(entry)
            continue
        if entry["pmid"] and not match["pmid"]:
            match.update({key: entry[key] for key in ("type", "pmid", "citation")})
        if entry["reviewed"] and not match["reviewed"]:
            match.update({key: entry[key] for key in ("reviewed", "reviewed_on", "review_note")})
    record["corrections"] = merged


def _missing(record, row):
    for notice in notices(row):
        if not any(_same_notice(old, notice) for old in record["corrections"]):
            yield notice


def _update(record, row, day):
    for key in ("pmid", "pmcid"):
        if row.get(key) and not record[key]:
            record[key] = row[key]
        elif key == "pmid" and row.get(key) and record[key] != row[key]:
            raise ValueError(f"{record['id']} conflicting PMID {row[key]}")
    _merge_notices(record, row)
    if row.get("crossref") is not None:
        if row["crossref"].get("status") == "not_registered_here":
            record["crossref"] = row["crossref"]
        else:
            record.pop("crossref", None)
    if not row.get("errors") and record.get("watch", {}).get("mode") != "manual":
        record["checked_on"] = max(record["checked_on"] or "", day)


def _report_time(report):
    # A legacy date has no ordering information within the day.
    if "created_at" not in report:
        return report["date"] + "T00:00:00.000000+00:00"
    stamp = datetime.fromisoformat(report["created_at"].replace("Z", "+00:00"))
    if stamp.tzinfo is None or stamp.astimezone(timezone.utc).date().isoformat() != report["date"]:
        raise ValueError("Report creation time must match its UTC date")
    return stamp.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _check_order(topics, report, fingerprint, records=()):
    stamp = _report_time(report)
    pages = {p["url"] for p in report["pages"]}
    documents = {r["id"] for r in report["sources"] if r.get("mode") == "auto"}
    related = set(report["topics"])
    # A shared document may still be a candidate, outside current_sources.
    for record in records:
        if record["id"] in documents:
            related.update(record["topics"])
    for t in topics:
        if t["id"] not in related and pages.isdisjoint(t["index_pages"]):
            continue
        if fingerprint == t.get("ingested_report"):
            continue
        previous = t.get("ingested_at")
        if ((previous and stamp <= previous)
                or (t["last_checked"] and report["date"] < t["last_checked"])
                or ("created_at" not in report and t.get("ingested_report"))):
            raise ValueError(f"{t['id']}: older or unordered report. Run check again")
    return stamp


def _other_topic_decision(record, row, report):
    if row.get("watched") or record["status"] not in ("current", "superseded", "screened_out"):
        return False
    return any(s["topic"] not in record["topics"] and row.get("pmid") in s.get("pmids", [])
               for s in report["strategies"])


def _inherit_hits(records, strategies, reset):
    by_pmid = _unique(records, "pmid")
    for strategy in strategies:
        key = strategy["topic"]
        for pmid in strategy.get("pmids", []):
            record = by_pmid.get(pmid)
            if record and record["status"] == "candidate" and key not in record["topics"]:
                _change_topics(record, [*record["topics"], key], f"Search {key}: {strategy['name']}")
                reset.add(key)


def ingest(report, *, data=DATA):
    topics, records = validate(data, allow_new_pages=True)
    latest = _report(report)
    day = latest["date"]
    if day > date.today().isoformat():
        raise ValueError("Future report date")
    if not latest.get("topics") or set(latest["topics"]) - {t["id"] for t in topics}:
        raise ValueError("Ingest requires a topic check")
    fingerprint = digest(latest)
    stamp = _check_order(topics, latest, fingerprint, records)
    reset = set()
    for item in unindexed(latest):
        record = match(records, item)
        if record and item.get("shared_with") and record["pmid"] != item["pmid"]:
            record = None
        if not record:
            names = item.get("found_by") or sorted(
                {s["name"] for s in latest["strategies"] if item["pmid"] in s.get("pmids", [])}
            )
            record = _candidate(item, day, "Awaiting screening", names)
            records.append(record)
            reset.update(record["topics"])
        _update(record, item, day)
    for row in latest["sources"]:
        record = _find(records, row["id"])
        if _other_topic_decision(record, row, latest):
            continue
        _update(record, row, day)
        if row.get("state") and "watch" in record and _same_document(record, row):
            watch = record["watch"]
            if row["state"] != watch.get("state"):
                watch["pending"] = True
                reset.update(record["topics"])
            elif not row.get("errors"):
                watch.pop("pending", None)
    _inherit_hits(records, latest["strategies"], reset)
    stored = snapshots(data)
    fetched = {p["url"] for p in latest["pages"] if "links" in p and not p.get("errors")}
    for t in topics:
        if t["id"] in latest["topics"]:
            t.update(ingested_report=fingerprint, ingested_at=stamp)
        pending = set(t.get("pending_pages", [])) - fetched
        pending.update(_page_changes(t, latest, stored))
        if pending:
            t["pending_pages"] = sorted(pending)
            reset.add(t["id"])
        else:
            t.pop("pending_pages", None)
    _write(data, topics, records, reset)


def _page_changes(topic, report, stored):
    for row in report["pages"]:
        url = row["url"]
        if url not in topic["index_pages"]:
            continue
        if url not in stored:
            yield url
        elif "links" in row and not row.get("errors"):
            snapshot = stored[url][1]
            patterns = snapshot.get("ignore_patterns", [])
            if filtered(row["links"], patterns, allow_empty=True) != filtered(
                snapshot["links"], patterns, allow_empty=True
            ):
                yield url


def _topic_list(topics):
    if isinstance(topics, str):
        return [t.strip() for t in topics.split(",")]
    return list(topics)


def add(
    *,
    topics,
    note,
    pmid=None,
    doi=None,
    url=None,
    title=None,
    issuing_body=None,
    year=None,
    version=None,
    watch=None,
    version_pattern=None,
    revision_pattern=None,
    client=None,
    data=DATA,
):
    catalog, records = validate(data, allow_new_pages=True)
    client = client or Client()
    day = date.today().isoformat()
    if sum(map(bool, (pmid, doi, url))) != 1:
        raise ValueError("Supply one PMID, DOI or URL")
    if url and (urlsplit(url).scheme not in ("http", "https") or not urlsplit(url).hostname):
        raise ValueError("Expected an HTTP or HTTPS document")
    if (version_pattern or revision_pattern) and (not url or watch != "auto"):
        raise ValueError("Patterns require an automatic web document")
    if revision_pattern and not version_pattern:
        raise ValueError("--revision-pattern requires --version-pattern")
    if pmid and not re.fullmatch(r"[1-9][0-9]*", pmid):
        raise ValueError("Invalid PMID")
    if doi:
        _check(normalize(doi), _schema("sources")["items"]["properties"]["doi"], "doi")
    _text(note)
    existing = match(records, dict(pmid=pmid, doi=doi))
    if existing:
        raise ValueError(f"Already indexed as {existing['id']}")
    if pmid:
        item = client.fetch([pmid]).get(pmid)
        if not item:
            raise ValueError(f"No PubMed citation for {pmid}")
    elif doi:
        work = client.work(doi)
        author = (work.get("author") or [{}])[0]
        first = author.get("name") or " ".join(filter(None, (author.get("given"), author.get("family"))))
        item = dict(
            doi=normalize(doi),
            title=work["title"][0],
            first_author=first or None,
            journal=(work.get("container-title") or [None])[0],
            year=work["published"]["date-parts"][0][0],
            crossref=work,
        )
    else:
        if not all([title, issuing_body, year, version, watch]) or watch not in ("auto", "manual"):
            raise ValueError("Supply --title --issuing-body --year --version --watch auto|manual")
        if any(r.get("url") == url and r.get("version") == version for r in records):
            raise ValueError("This URL and version are already indexed")
        settings = dict(mode=watch)
        if watch == "auto":
            if version_pattern:
                settings["version_pattern"] = version_pattern
            if revision_pattern:
                settings["revision_pattern"] = revision_pattern
                settings["state"] = client.document(url, version_pattern, revision_pattern)
            else:
                settings["state"] = client.document(url, version_pattern)
        else:
            day = None
        item = dict(
            url=url, title=title, issuing_body=issuing_body, year=year, version=version, watch=settings
        )
    existing = match(records, dict(pmid=item.get("pmid"), doi=item.get("doi")))
    if existing:
        raise ValueError(f"Already indexed as {existing['id']}")
    item["topics"] = _topic_list(topics)
    record = _candidate(item, day, note, ["manual"])
    _update(record, item, day)
    records.append(record)
    _write(data, catalog, records, record["topics"])
    return record["id"]


def _link(records, old, new, reason):
    source = _find(records, old)
    replacement = _find(records, new)
    if source["status"] == "screened_out":
        identifiers = [new, replacement["title"], replacement.get("doi"), replacement.get("pmid"),
                       replacement.get("version"), replacement.get("year")]
        if replacement["status"] != "current" or not any(
                value and re.search(r"(?<!\w)" + re.escape(str(value)) + r"(?!\w)", _text(reason), re.I)
                for value in identifiers):
            raise ValueError("Name the current replacement edition in the reason")
    elif source["status"] not in ("current", "candidate", "superseded") or replacement["status"] not in (
        "current",
        "superseded",
    ):
        raise ValueError(f"Cannot supersede {old} with {new} given their statuses")
    if source["status"] == "current" and set(source["topics"]) - set(replacement["topics"]):
        raise ValueError(f"Replacement would leave topics of {old} uncovered")
    if old == new:
        raise ValueError(f"{old} cannot supersede itself")
    # The validation before saving checks the entire proposed graph for cycles.
    source.update(status="superseded", status_reason=_text(reason))
    if new not in source["superseded_by"]:
        source["superseded_by"].append(new)
        replacement["supersedes"].append(old)


def supersede(old, new, reason, *, data=DATA):
    topics, records = validate(data, allow_new_pages=True)
    _link(records, old, new, reason)
    _write(data, topics, records)


def _history(record, action, reason, **previous):
    record.setdefault("history", []).append(
        dict(action=action, previous=previous, reason=_text(reason), changed_on=date.today().isoformat())
    )


def _change_topics(record, updated, reason):
    record.setdefault("topic_history", []).append(
        dict(topics=record["topics"], reason=_text(reason), changed_on=date.today().isoformat())
    )
    record["topics"] = updated


def reassess(id, decision, reason, *, topics=None, data=DATA):
    catalog, records = validate(data, allow_new_pages=True)
    record = _find(records, id)
    if record["status"] != "current" or decision not in ("candidate", "screened_out"):
        raise ValueError(f"Cannot reassess {id} as {decision}")
    by_id = _unique(records, "id")
    affected = []
    for old in record["supersedes"]:
        earlier = by_id[old]
        covered = {key for sid in earlier["superseded_by"] if sid != id
                   and by_id[sid]["status"] in ("current", "superseded") for key in by_id[sid]["topics"]}
        if set(earlier["topics"]) - covered:
            affected.append(old)
    if affected:
        raise ValueError(f"{id} is the only replacement for topics of {', '.join(affected)}")
    _history(record, "reassess", reason, status=record["status"], status_reason=record["status_reason"],
             supersedes=record["supersedes"])
    for old in record["supersedes"]:
        by_id[old]["superseded_by"].remove(id)
    record.update(status=decision, status_reason=_text(reason), supersedes=[])
    if topics is not None and record["topics"] != _topic_list(topics):
        _change_topics(record, _topic_list(topics), reason)
    _write(data, catalog, records, record["topics"] if decision == "candidate" else ())


def annotate(id, note, *, document_type=None, issuing_body=None, year=None, data=DATA):
    catalog, records = validate(data, allow_new_pages=True)
    record = _find(records, id)
    if record["status"] not in ("current", "candidate", "screened_out"):
        raise ValueError(f"Cannot annotate {id} with status {record['status']}")
    fields = dict(document_type=document_type, issuing_body=issuing_body, year=year)
    changes = {k: v for k, v in fields.items() if v is not None and v != record[k]}
    if not changes:
        raise ValueError("Supply a changed document type, issuing body or year")
    _history(record, "annotate", note, **{k: record[k] for k in changes})
    record.update(changes)
    _write(data, catalog, records)


def screen(
    pmid=None,
    decision=None,
    reason=None,
    *,
    id=None,
    topics=None,
    report=None,
    document_type=None,
    issuing_body=None,
    supersedes=(),
    reword=False,
    data=DATA,
):
    catalog, records = validate(data, allow_new_pages=True)
    record = _find(records, id, pmid)
    sid = record["id"]
    if report and digest(_report(report)) not in {t.get("ingested_report") for t in catalog}:
        raise ValueError("Ingest this report before screening")
    if reword:
        if (record["status"] not in ("screened_out", "current") or decision != record["status"]
                or topics is not None or document_type or issuing_body or supersedes):
            raise ValueError("--reword can only replace a current or screened_out reason without a status change")
        _history(record, "reword", reason, status_reason=record["status_reason"])
        record["status_reason"] = _text(reason)
        _write(data, catalog, records)
        return
    if decision not in ("current", "candidate", "screened_out"):
        raise ValueError("Invalid decision")
    if record["status"] != "candidate" and not (
        record["status"] == "screened_out" and decision == "candidate"
    ):
        raise ValueError(f"{sid} already {record['status']}. Refusing to overwrite its decision")
    if decision == "current":
        if not topics:
            raise ValueError(f"{sid} requires --topics")
        if not (document_type or record["document_type"]):
            raise ValueError(f"{sid} requires --document-type")
    elif supersedes:
        raise ValueError("Only a current replacement can supersede a source")
    reset = set()
    if topics is not None and record["topics"] != _topic_list(topics):
        reset.update(record["topics"])
        _change_topics(record, _topic_list(topics), reason)
        reset.update(record["topics"])
    if document_type:
        record["document_type"] = document_type
    if issuing_body:
        record["issuing_body"] = issuing_body
    record.update(status=decision, status_reason=_text(reason))
    for old in supersedes:
        if _find(records, old)["status"] != "current":
            raise ValueError(f"{old} must be current")
        _link(records, old, sid, f"Replaced by {sid}. {reason}")
    if decision == "candidate":
        reset.update(record["topics"])
    _write(data, catalog, records, reset)


def retopic(id, topics, reason, *, data=DATA):
    catalog, records = validate(data, allow_new_pages=True)
    record = _find(records, id)
    if record["status"] not in ("current", "candidate", "screened_out"):
        raise ValueError(f"Cannot retopic {id} with status {record['status']}")
    previous = record["topics"]
    updated = _topic_list(topics)
    if set(previous) == set(updated):
        raise ValueError(f"{id} already covers those topics")
    _change_topics(record, updated, reason)
    _write(data, catalog, records, set(previous) | set(updated))


def _withdrawn_replacements(records):
    by_id = _unique(records, "id")
    for old in records:
        if old["status"] != "superseded":
            continue
        replacements = [by_id[k] for k in old["superseded_by"]]
        covered = {key for r in replacements if r["status"] != "withdrawn" for key in r["topics"]}
        missing = set(old["topics"]) - covered
        for r in replacements:
            if r["status"] == "withdrawn" and missing.intersection(r["topics"]):
                yield old, r


def withdraw(*, id=None, pmid=None, reason, data=DATA):
    topics, records = validate(data, allow_new_pages=True)
    record = _find(records, id, pmid)
    if record["status"] not in ("current", "candidate"):
        raise ValueError(f"Cannot withdraw {record['id']} with status {record['status']}")
    record.update(status="withdrawn", status_reason=_text(reason))
    _write(data, topics, records)
    affected = [old["id"] for old, replacement in _withdrawn_replacements(records) if replacement is record]
    if affected:
        return f"Withdrew {record['id']}. Replacement withdrawn for {', '.join(affected)}"


def show(*, id=None, pmid=None, data=DATA):
    record = _find(validate(data, allow_new_pages=True)[1], id, pmid)
    for i, entry in enumerate(record["corrections"], 1):
        entry["number"] = i
    return record


def review_correction(*, id=None, pmid=None, correction, note, data=DATA):
    topics, records = validate(data, allow_new_pages=True)
    record = _find(records, id, pmid)
    if not 1 <= correction <= len(record["corrections"]):
        raise ValueError(f"{record['id']} has no correction {correction}")
    entry = record["corrections"][correction - 1]
    if entry["reviewed"]:
        _history(record, "review-correction", note, correction=entry.copy())
    entry.update(
        reviewed=True, reviewed_on=date.today().isoformat(), review_note=_text(note)
    )
    _write(data, topics, records)


def _remember_pages(topic):
    # Older checks saved only the digest. Keep the list before the first edit.
    if topic.get("index_pages_digest") == digest(topic["index_pages"]):
        topic["checked_pages"] = topic["index_pages"].copy()


def add_page(page, topics, *, data=DATA):
    catalog, records = validate(data, allow_new_pages=True)
    requested = set(_topic_list(topics))
    if not requested or requested - {t["id"] for t in catalog}:
        raise ValueError("Supply known topics")
    for t in catalog:
        if t["id"] in requested and page not in t["index_pages"]:
            _remember_pages(t)
            t["index_pages"].append(page)
            t["last_screened_through"] = None
    _write(data, catalog, records)


def remove_page(page, *, data=DATA):
    topics, records = validate(data, allow_new_pages=True)
    affected = [t for t in topics if page in t["index_pages"]]
    if not affected:
        raise ValueError(f"Unwatched page {page}")
    for t in affected:
        _remember_pages(t)
        t["index_pages"].remove(page)
        if page in t.get("pending_pages", []):
            t["pending_pages"].remove(page)
    _write(data, topics, records, {t["id"] for t in affected})
    stored = snapshots(data)
    if page in stored:
        stored[page][0].unlink()


def _require_latest(topics, latest, records=()):
    fingerprint = digest(latest)
    if not any(t.get("ingested_report") == fingerprint for t in topics):
        raise ValueError("Ingest this report first. Acceptance requires the latest report")
    _check_order(topics, latest, fingerprint, records)


def accept_pages(report, page, note, *, allow_empty=False, ignore_pattern=(), data=DATA):
    topics, records = validate(data, allow_new_pages=True)
    latest = _report(report)
    stored = snapshots(data)
    pages = _unique(latest["pages"], "url")
    watched = {url for t in topics for url in t["index_pages"]}
    directory = data / "index_snapshots"
    for url in page:
        if url not in watched or url not in pages or pages[url].get("errors") or "links" not in pages[url]:
            raise ValueError(f"No successful page check for {url}")
        relevant = [t for t in topics if url in t["index_pages"]]
        if url not in stored and latest.get("initial_page") == url:
            _check_order(relevant, latest, digest(latest))
            if any(url in t.get("pending_pages", []) for t in relevant):
                raise ValueError("Accept the latest ingested page check")
        else:
            _require_latest(relevant, latest)
        if url not in stored:
            path = directory / f"{digest(url)}.json"
            if path.exists():
                raise ValueError(f"Snapshot path already in use for {url}")
            stored[url] = (path, dict(url=url))
        snapshot = stored[url][1]
        if ignore_pattern:
            if "links" in snapshot:
                raise ValueError("Set ignore patterns only on the first baseline")
            snapshot["ignore_patterns"] = list(ignore_pattern)
        links = filtered(pages[url]["links"], snapshot.get("ignore_patterns", []), allow_empty=allow_empty)
        if not links:
            snapshot["allow_empty"] = True
        else:
            snapshot.pop("allow_empty", None)
        for t in topics:
            if url in t.get("pending_pages", []):
                t["pending_pages"].remove(url)
        snapshot.update(links=links, accepted_on=date.today().isoformat(), accept_note=_text(note))
    _validate(topics, records, stored, allow_new_pages=True)
    directory.mkdir(exist_ok=True)
    for url in page:
        save(*stored[url])
    _write(data, topics, records)


def set_patterns(id, version_pattern, *, revision_pattern=None, data=DATA):
    topics, records = validate(data, allow_new_pages=True)
    record = _find(records, id)
    if record.get("watch", {}).get("mode") != "auto":
        raise ValueError(f"{id} is not an automatic watch")
    watch = dict(mode="auto", version_pattern=version_pattern, pending=True)
    if revision_pattern is not None:
        watch["revision_pattern"] = revision_pattern
    record["watch"] = watch
    record["checked_on"] = None
    _write(data, topics, records, record["topics"])


def _same_document(record, row):
    watch = record["watch"]
    return (
        row.get("mode") == watch["mode"]
        and row.get("url") == record["url"]
        and row.get("version_pattern") == watch.get("version_pattern")
        and row.get("revision_pattern") == watch.get("revision_pattern")
    )


def accept_document(*, id=None, pmid=None, report, note, data=DATA):
    topics, records = validate(data, allow_new_pages=True)
    record = _find(records, id, pmid)
    latest = _report(report)
    row = _find(latest["sources"], record["id"])
    if (
        row.get("mode") != "auto"
        or not row.get("state")
        or row.get("errors")
        or "watch" not in record
        or not _same_document(record, row)
    ):
        raise ValueError(f"No successful automatic check for {record['id']}")
    _require_latest([t for t in topics if t["id"] in record["topics"]], latest, [record])
    record["watch"].pop("pending", None)
    record["watch"].update(state=row["state"], accepted_on=date.today().isoformat(), accept_note=_text(note))
    _write(data, topics, records)


def confirm_document(*, id=None, pmid=None, note, data=DATA):
    topics, records = validate(data, allow_new_pages=True)
    record = _find(records, id, pmid)
    if record.get("watch", {}).get("mode") != "manual":
        raise ValueError(f"{record['id']} is not a manual document")
    record["checked_on"] = date.today().isoformat()
    record["watch"]["confirmation_note"] = _text(note)
    _write(data, topics, records)


def _coverage(t, report, by_id):
    issues = []
    if (
        report.get("complete") is not True
        or report.get("incomplete") != []
        or any(
            row.get("errors") for part in ("sources", "strategies", "pages") for row in report.get(part, [])
        )
    ):
        issues.append("Report incomplete")
    if t["id"] not in report.get("topics", []):
        issues.append("Topic absent")
    if "since" not in report or report["since"] is not None:
        issues.append("Full history required. Rerun without --since")
    rows = [s for s in report.get("strategies", []) if s["topic"] == t["id"]]
    if [(s["name"], s["query"]) for s in rows] != [
        (s["name"], s["query"]) for s in t["search_strategies"]
    ] or any(not isinstance(s.get("pmids"), list) for s in rows):
        issues.append("Missing or changed strategies")
    sources = _unique(report.get("sources", []), "id")
    for sid in t["current_sources"]:
        record = by_id[sid]
        row = sources.get(sid, {})
        if (
            not row.get("watched")
            or row.get("errors")
            or (record["pmid"] and (row.get("pmid") != record["pmid"] or row.get("pubmed") is None))
            or (
                (record["doi"] or record.get("shared_doi"))
                and normalize(row.get("doi")) != normalize(record["doi"] or record.get("shared_doi"))
            )
            or (row.get("doi") and row.get("crossref") is None)
            or (not record["pmid"] and "watch" not in record
                and (row.get("crossref") or {}).get("status") == "not_registered_here")
            or (
                "watch" in record
                and (
                    not _same_document(record, row)
                    or (record["watch"]["mode"] == "auto" and not row.get("state"))
                )
            )
        ):
            issues.append(f"Missing source check {sid}")
    pages = _unique(report.get("pages", []), "url")
    for url in t["index_pages"]:
        if "links" not in pages.get(url, {}) or pages[url].get("errors"):
            issues.append(f"Missing page check {url}")
    return issues


def _detail(t, records, today, max_age_days):
    current = [r for r in records if r["id"] in t["current_sources"]]
    manual = [r for r in current if r.get("watch", {}).get("mode") == "manual"]
    withdrawn = {r["id"] for old, replacement in _withdrawn_replacements(records)
                 if t["id"] in old["topics"] or t["id"] in replacement["topics"] for r in (old, replacement)}
    result = dict(
        replacement_withdrawn=withdrawn,
        document_changed=[r["id"] for r in current if r.get("watch", {}).get("pending")],
        unscreened_candidates=[r["id"] for r in pending(records, None, t["id"])],
        unreviewed_corrections=[r["id"] for r in current if any(not c["reviewed"] for c in r["corrections"])],
        document_check_stale=[
            r["id"]
            for r in manual
            if not r["checked_on"]
            or not 0 <= (today - date.fromisoformat(r["checked_on"])).days <= max_age_days
        ],
    )
    return {code: sorted(ids) for code, ids in result.items() if ids}


def _strategies(t):
    return [dict(name=s["name"], digest=digest(s)) for s in t["search_strategies"]]


def _changes(t, stored):
    result = {}
    if digest(t["search_strategies"]) != t.get("strategies_digest"):
        current = _strategies(t)
        previous = t.get("checked_strategies", [])
        changes = [s for s in current if s not in previous] + [s for s in previous if s not in current]
        result["strategies_changed"] = sorted({s["name"] for s in changes or current})
    pages = set(t.get("pending_pages", [])) | (set(t["index_pages"]) - stored.keys())
    if digest(t["index_pages"]) != t.get("index_pages_digest"):
        pages.update((set(t["index_pages"]) ^ set(t.get("checked_pages", []))) or t["index_pages"])
    if pages:
        result["index_pages_changed"] = sorted(pages)
    return result


def currency_state(today=None, max_age_days=90, *, report=None, data=DATA):
    if max_age_days < 0:
        raise ValueError("max_age_days must be nonnegative")
    today = date.fromisoformat(today) if isinstance(today, str) else today or date.today()
    latest = _report(report) if report else None
    topics, records = validate(data, allow_new_pages=True)
    fingerprint = digest(latest) if latest else None
    by_id = _unique(records, "id")
    stored = snapshots(data)
    states = []
    for t in topics:
        checked = t["last_checked"]
        screened = t["last_screened_through"]
        age = (today - date.fromisoformat(checked)).days if checked else None
        detail = _detail(t, records, today, max_age_days)
        detail.update(_changes(t, stored))
        attention = list(detail)
        complete = None
        if latest and t["id"] in latest["topics"]:
            complete = not _coverage(t, latest, by_id)
            if t.get("ingested_report") != fingerprint:
                attention.append("report_not_ingested")
            if not complete:
                attention.append("report_incomplete")
        if age is None:
            attention.append("never_checked")
        elif age < 0:
            attention.append("clock_before_last_check")
        elif age > max_age_days:
            attention.append("check_stale")
        if not screened or (checked and screened < checked):
            attention.append("screening_incomplete")
        states.append(
            dict(
                id=t["id"],
                current_sources=t["current_sources"],
                last_checked=checked,
                last_screened_through=screened,
                age_days=age,
                stale=age is None or age < 0 or age > max_age_days,
                unscreened_candidates=len(detail.get("unscreened_candidates", [])),
                attention=sorted(attention),
                detail=detail,
                up_to_date=not attention,
                report_date=latest["date"] if latest and t["id"] in latest["topics"] else None,
                report_complete=complete,
            )
        )
    return states


def record_check(topic, report=None, *, data=DATA):
    topics, records = validate(data, allow_new_pages=True)
    latest = _report(report)
    (t,) = selected(topics, topic)
    by_id = _unique(records, "id")
    by_pmid = _unique(records, "pmid")
    issues = _coverage(t, latest, by_id)
    if digest(latest) != t.get("ingested_report"):
        issues.append("Ingest this report first")
    hits = {p for s in latest["strategies"] if s["topic"] == topic for p in s.get("pmids", [])}
    for pmid in sorted(hits & by_pmid.keys()):
        if by_pmid[pmid]["status"] == "candidate" and topic not in by_pmid[pmid]["topics"]:
            issues.append(f"Unscreened search hit {by_pmid[pmid]['id']}")
    for pmid in sorted(hits - by_pmid.keys()):
        issues.append(f"Unindexed PMID {pmid}")
    for row in latest["sources"] + unindexed(latest):
        record = by_id.get(row["id"]) if "id" in row else by_pmid.get(row["pmid"])
        if not record:
            issues.append(f"Missing record {row.get('id') or row['pmid']}")
            continue
        if _other_topic_decision(record, row, latest):
            continue
        if any(row.get(k) and not record[k] for k in ("pmid", "pmcid")):
            issues.append(f"Missing identifier on {record['id']}")
        if any(_missing(record, row)):
            issues.append(f"Missing correction on {record['id']}")
        if (
            record["id"] in t["current_sources"]
            and row.get("mode") == "auto"
            and row.get("state") != record.get("watch", {}).get("state")
        ):
            issues.append(f"Unaccepted document {record['id']}")
    for code, ids in _detail(t, records, date.today(), 90).items():
        issues.append(code.replace("_", " ").capitalize() + " " + ", ".join(ids))
    stored = snapshots(data)
    for url in sorted(set(_page_changes(t, latest, stored)) | set(t.get("pending_pages", []))
                      | (set(t["index_pages"]) - stored.keys())):
        issues.append(f"Unaccepted page {url}")
    day = latest["date"]
    if day > date.today().isoformat():
        issues.append("Future report date")
    if t["last_checked"] and day < t["last_checked"]:
        issues.append("Report predates last check")
    if issues:
        raise ValueError(f"Cannot advance {topic}. " + ". ".join(issues))
    t.update(
        last_checked=day,
        last_screened_through=day,
        checked_pages=t["index_pages"],
        checked_strategies=_strategies(t),
        strategies_digest=digest(t["search_strategies"]),
        index_pages_digest=digest(t["index_pages"]),
    )
    _write(data, topics, records)
