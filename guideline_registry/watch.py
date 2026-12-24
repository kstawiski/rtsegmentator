"""Non-mutating literature and index checks."""

import json
import re
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.error import HTTPError

from .remote import Client, QueryError, filtered, normalize

DATA = Path(__file__).resolve().parents[1] / "guidelines"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def match(records, item):
    if item.get("pmid"):
        exact = next((r for r in records if r["pmid"] == item["pmid"]), None)
        if exact:
            return exact
    doi = normalize(item.get("doi"))
    if doi:
        return next((r for r in records if normalize(r["doi"] or r.get("shared_doi")) == doi), None)
    return None


def selected(topics, topic):
    result = [t for t in topics if not topic or topic == t["id"]]
    if not result:
        raise ValueError(f"Unknown topic {topic}")
    return result


def snapshots(data):
    result = {}
    for path in (data / "index_snapshots").glob("*.json"):
        snapshot = read(path)
        if snapshot["url"] in result:
            raise ValueError(f"Duplicate snapshot {snapshot['url']}")
        result[snapshot["url"]] = (path, snapshot)
    return result


def notices(row):
    """Keep the direction of each notice and distinguish it from general comments."""
    for entry in row.get("pubmed") or row.get("comments") or []:
        if re.search(
            "errat|corrigend|concern|correct|retract|withdraw|remov|updat|republish|concern|reprint|replac",
            entry["type"],
            re.IGNORECASE,
        ):
            yield entry
    work = row.get("crossref") or {}
    for relation, entries in work.get("relation", {}).items():
        if re.search("errat|corrigend|concern|correct|retract|withdraw|remov|updat|replac", relation, re.IGNORECASE):
            for entry in entries:
                yield dict(
                    type="Crossref " + relation,
                    pmid=None,
                    citation=normalize(entry.get("id")) or json.dumps(entry, sort_keys=True),
                )
    for direction in ("updated-by", "update-to"):
        for entry in work.get(direction, []):
            yield dict(
                type=f"Crossref {direction} {entry.get('type', 'update')}",
                pmid=None,
                citation=normalize(entry.get("DOI") or entry.get("doi")) or json.dumps(entry, sort_keys=True),
            )


def check(data=DATA, topic=None, since=None, client=None):
    client = client or Client()
    created = datetime.now(timezone.utc)
    today = created.date().isoformat()
    if since is not None:
        since = date.fromisoformat(since).isoformat()
    if since and since > today:
        raise ValueError("Search starts in the future")
    topics = selected(read(data / "topics.json"), topic)
    records = read(data / "sources.json")
    report = dict(
        date=today,
        created_at=created.isoformat(),
        indexed_under_other_topics={},
        since=since,
        topics=[t["id"] for t in topics],
        strategies=[],
        candidates=[],
        sources=[],
        pages=[],
        incomplete=[],
    )
    report["indexed_candidates"] = [
        dict(id=r["id"], pmid=r["pmid"], topics=r["topics"], reason=r["status_reason"])
        for r in records
        if r["status"] == "candidate" and set(r["topics"]) & set(report["topics"])
    ]
    pending = {}
    current = {sid for t in topics for sid in t["current_sources"]}
    watched = current | {r["id"] for r in report["indexed_candidates"]}
    pmids = {r["pmid"]: None for r in records if r["id"] in watched and r["pmid"]}

    def fail(row, part, exc):
        # Network exception messages can contain the entire URL, including a key.
        code = getattr(exc, "code", None)
        error = type(exc).__name__ + (f" {code}" if isinstance(code, int) else "")
        if isinstance(exc, QueryError):
            error += " " + str(exc)
        row.setdefault("errors", []).append(f"{part} ({error})")
        report["incomplete"].append(
            f"{row.get('topic') or row.get('id') or row.get('url')}: {part} ({error})"
        )

    for t in topics:
        for strategy in t["search_strategies"]:
            row = dict(topic=t["id"], **strategy, pmids=[])
            report["strategies"].append(row)
            try:
                row["pmids"] = client.search(row["query"], since, today)
                for pmid in row["pmids"]:
                    pmids[pmid] = None
                    pending.setdefault(pmid, []).append(row)
            except Exception as exc:
                fail(row, "esearch " + row["name"], exc)

    # Look up an existing DOI even if none of the topic strategies finds it.
    lookup = {}
    for record in records:
        if record["id"] in watched and not record["pmid"] and record["doi"]:
            row = lookup[record["id"]] = dict(id=record["id"])
            try:
                for pmid in client.search(f'"{normalize(record["doi"])}"[doi]', None, today):
                    pmids.setdefault(pmid, None)
            except Exception as exc:
                fail(row, "PubMed DOI lookup", exc)

    failures = {}
    keys = list(pmids)
    for start in range(0, len(keys), 100):
        batch = keys[start : start + 100]
        try:
            fetched = client.fetch(batch)
        except Exception as exc:
            failures.update(dict.fromkeys(batch, exc))
            continue
        for pmid in batch:
            if pmid in fetched:
                pmids[pmid] = fetched[pmid]
            else:
                failures[pmid] = LookupError()

    by_doi = defaultdict(set)
    indexed = {r["pmid"]: r for r in records if r["pmid"]}
    for record in records:
        doi = normalize(record["doi"] or record.get("shared_doi"))
        if record["pmid"] and doi:
            by_doi[doi].add(record["pmid"])
    for pmid, item in pmids.items():
        if item and item["doi"]:
            by_doi[normalize(item["doi"])].add(pmid)
        if pmid in failures:
            for row in pending.get(pmid, []):
                fail(row, f"efetch {pmid}", failures[pmid])
            if pmid not in pending and pmid not in indexed:
                for row in lookup.values():
                    fail(row, f"efetch {pmid}", failures[pmid])

    for record in records:
        sid = record["id"]
        pmid = record["pmid"]
        doi = normalize(record["doi"] or record.get("shared_doi")) or None
        hits = by_doi[doi] & pmids.keys()
        if not pmid and len(hits) == 1 and not hits & indexed.keys():
            (pmid,) = hits
            indexed[pmid] = record
        if sid not in watched and pmid not in pending and not (hits and not record["pmid"]):
            continue
        row = lookup.get(sid, dict(id=sid))
        row.update(pmid=pmid, doi=doi, pubmed=None, crossref=None, watched=sid in watched)
        report["sources"].append(row)
        if not pmid and hits:
            fail(row, "Ambiguous DOI match " + ", ".join(sorted(hits)), LookupError())
        if pmid in failures:
            fail(row, "PubMed links", failures[pmid])
        elif pmid:
            item = pmids[pmid]
            row.update(
                pubmed=item["comments"],
                pmcid=item["pmcid"],
                doi=doi or normalize(item["doi"]) or None,
                year=item["year"],
            )
            if not record["pmid"]:
                row["new_pmid"] = pmid
            if row["doi"] and len(by_doi[row["doi"]]) > 1:
                row["shared_with"] = sorted(by_doi[row["doi"]] - {pmid})
        if sid not in watched:
            continue
        if row["doi"]:
            try:
                row["crossref"] = client.crossref(row["doi"])
            except HTTPError as exc:
                if exc.code != 404:
                    fail(row, "Crossref", exc)
                else:
                    try:
                        agency = client.agency(row["doi"])
                        if agency.casefold() == "crossref":
                            fail(row, "Crossref", exc)
                        else:
                            row["crossref"] = dict(status="not_registered_here", agency=agency)
                            if sid in current and not pmid and "watch" not in record:
                                fail(row, "No correction channel", exc)
                    except Exception as agency_error:
                        fail(row, "DOI agency lookup", agency_error)
            except Exception as exc:
                fail(row, "Crossref", exc)
        if "watch" in record:
            watch = record["watch"]
            row.update(url=record["url"], mode=watch["mode"])
            if watch["mode"] == "auto":
                row["version_pattern"] = watch.get("version_pattern")
                try:
                    if "revision_pattern" in watch:
                        row["revision_pattern"] = watch["revision_pattern"]
                        row["state"] = client.document(record["url"], row["version_pattern"], row["revision_pattern"])
                    else:
                        row["state"] = client.document(record["url"], row["version_pattern"])
                    row["changed"] = row["state"] != watch.get("state")
                except Exception as exc:
                    fail(row, "document fetch or version match", exc)

    # An ambiguous DOI lookup may return records absent from the strategy hits.
    # Keep those citations visible too. A failed lookup cannot certify coverage.
    for sid, lookup_row in lookup.items():
        if not lookup_row.get("pmid") and lookup_row.get("doi"):
            source = next(r for r in records if r["id"] == sid)
            for pmid in sorted(by_doi[lookup_row["doi"]] & pmids.keys()):
                if pmid not in indexed and pmid not in pending:
                    pending[pmid] = [dict(name="DOI lookup", topic=t) for t in source["topics"]]

    for pmid, rows in pending.items():
        if pmid in indexed:
            record = indexed[pmid]
            if record["status"] in ("current", "superseded", "screened_out"):
                for key in sorted({r["topic"] for r in rows} - set(record["topics"])):
                    report["indexed_under_other_topics"].setdefault(key, []).append(
                        dict(id=record["id"], pmid=pmid, status=record["status"], topics=record["topics"],
                             searches=sorted({r["name"] for r in rows if r["topic"] == key}))
                    )
            continue
        if pmid in failures:
            continue
        item = pmids[pmid]
        found = dict(
            item,
            topics=sorted({r["topic"] for r in rows}),
            retrieved_on=today,
            found_by=sorted({r["name"] for r in rows}),
        )
        found["doi"] = normalize(found["doi"]) or None
        others = by_doi[found["doi"]] - {pmid}
        if others:
            found["shared_with"] = sorted(others)
        report["candidates"].append(found)

    for missing in sorted(current - {r["id"] for r in records}):
        row = dict(id=missing, pmid=None, doi=None, pubmed=None, crossref=None)
        report["sources"].append(row)
        fail(row, "missing source record", LookupError())

    stored = snapshots(data)
    for url in sorted({u for t in topics for u in t["index_pages"]}):
        row = dict(url=url, baseline=url in stored)
        report["pages"].append(row)
        try:
            snapshot = stored.get(url, (None, {}))[1]
            patterns = snapshot.get("ignore_patterns", [])
            links = filtered(client.links(url), patterns, allow_empty=True)
            baseline = filtered(snapshot["links"], patterns, allow_empty=snapshot.get("allow_empty", False)) if snapshot else []
            row.update(
                links=links,
                added=[i for i in links if i not in baseline],
                removed=[i for i in baseline if i not in links],
            )
        except Exception as exc:
            fail(row, "index links", exc)
    report["complete"] = not report["incomplete"]
    return report


def markdown(report):
    lines = [
        "# Guideline watch",
        "",
        report["date"] + " · " + ("Complete" if report["complete"] else "INCOMPLETE"),
        "PubMed entry date from " + (report["since"] or "the start of indexing"),
    ]
    rows = report["sources"] + report["candidates"]

    def section(title, items):
        lines.extend(["", "## " + title, ""])
        lines.extend("- " + item for item in items)

    def label(row):
        return row.get("id") or "PMID " + row["pmid"]

    section(
        "Retractions and withdrawals",
        (
            f"{label(r)} {n['type']} {n.get('pmid') or ''} {n.get('citation') or ''}"
            for r in rows
            for n in notices(r)
            if re.search("retract|withdraw|remov", n["type"], re.IGNORECASE)
        ),
    )
    if report["incomplete"]:
        section("Incomplete checks", report["incomplete"])
    section("New PubMed identifiers", (f"{r['id']} PMID {r['new_pmid']}" for r in rows if r.get("new_pmid")))
    section(
        "Shared DOIs",
        (
            f"PMID {r['pmid']} shares {r['doi']} with PMID {', '.join(r['shared_with'])}"
            for r in rows
            if r.get("shared_with")
        ),
    )
    section("Missing publication years", (label(r) for r in rows if r.get("year", 0) is None))
    section("Changed web documents", (f"{r['id']} {r['url']} {r['state']}" for r in rows if r.get("changed")))
    section(
        "Failed document checks",
        (f"{r['id']} {r['url']}" for r in rows if r.get("mode") == "auto" and "state" not in r),
    )
    section(
        "Searches", (f"{s['topic']} / {s['name']} ({len(s['pmids'])} hits)" for s in report["strategies"])
    )
    section(
        "Unindexed citations",
        (
            f"{', '.join(c['topics'])} · {c['title']} {c['journal']} "
            f"{c['publication_date']}. PMID {c['pmid']}. DOI {c['doi'] or 'unlisted'}. "
            + ", ".join(filter(None, c["publication_types"]))
            + " "
            + json.dumps(c["comments"], ensure_ascii=False)
            for c in report["candidates"]
        ),
    )
    section(
        "Indexed citations awaiting a decision",
        (f"{c['id']} · {c['reason']}" for c in report["indexed_candidates"]),
    )
    section(
        "Indexed under other topics",
        (f"{key} · {r['id']} ({r['status']}) · {', '.join(r['topics'])} · {', '.join(r['searches'])}"
         for key, hits in report.get("indexed_under_other_topics", {}).items() for r in hits),
    )
    section(
        "Indexed sources",
        (
            f"{s['id']} · PubMed {json.dumps(s['pubmed'], ensure_ascii=False)} "
            f"Crossref {json.dumps(s['crossref'], ensure_ascii=False)}"
            for s in report["sources"]
        ),
    )
    lines.extend(["", "## Index pages", ""])
    for p in report["pages"]:
        lines.append(p["url"])
        if p.get("baseline") is False:
            lines.append("- New page without baseline")
        for key in ("added", "removed"):
            if key in p:
                lines.append(f"- {key.capitalize()} links ({len(p[key])})")
                lines.extend(f"    - {i['text']} {i['target']}" for i in p[key])
    return "\n".join(lines) + "\n"
