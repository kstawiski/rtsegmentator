"""Record index evidence for the main document and all companion documents."""
from .protocol_validation import index_entry

STATE = ("id", "last_checked", "last_screened_through", "age_days", "unscreened_candidates", "stale",
         "current_sources", "report_date", "report_complete", "attention", "detail", "up_to_date")


def _current_replacements(source, sources):
    todo = list(source["superseded_by"])
    seen, current = set(), set()
    while todo:
        key = todo.pop()
        if key in seen:
            continue
        seen.add(key)
        replacement = index_entry(sources, key)
        if replacement["status"] == "current":
            current.add(key)
        elif replacement["status"] == "superseded":
            todo.extend(replacement["superseded_by"])
    return sorted(current)


def currency_record(protocol, sources, currency):
    warnings = []

    def warn(code, message, **detail):
        warnings.append(dict(code=code, message=message, detail=detail))

    documents = []
    topics = {protocol["topic"]}
    for key in [protocol["source_id"], *protocol.get("additional_sources", [])]:
        source = index_entry(sources, key)
        document = {k: source[k] for k in ("id", "doi", "pmid", "status", "superseded_by",
                                           "year", "topics", "corrections")}
        if source.get("title"):
            document["title"] = source["title"]
        documents.append(document)
        topics.update(source["topics"])
        if source["status"] == "superseded":
            warn("source_superseded", "The source has been replaced.",
                 source_id=key, superseded_by=source["superseded_by"],
                 current_replacements=_current_replacements(source, sources))
        if source["corrections"]:
            warn("source_has_corrections", "Corrections or comments on this document have been published.",
                 source_id=key, corrections=source["corrections"])
        for topic in sorted(source["topics"]):
            newer = [dict({"id": r["id"], "year": r["year"]}, **({"title": r["title"]} if r.get("title") else {}))
                     for r in sources
                     if r["status"] == "current" and topic in r["topics"]
                     and source["year"] is not None and r["year"] is not None
                     and r["year"] > source["year"]]
            newer.sort(key=lambda entry: entry["id"])
            if newer:
                warn("newer_current_source", f"Newer documents exist on this topic: {topic.replace('-', ' ').replace('oar', 'organs at risk')}.",
                     source_id=key, year=source["year"], topic=topic, newer_sources=newer)

    cited = {doc["id"] for doc in documents}
    for source in sources:
        if source["year"] is None and (source["id"] in cited or (
                source["status"] == "current" and topics.intersection(source["topics"]))):
            warn("source_year_unknown", "The publication year is unknown. No year comparison was made.",
                 source_id=source["id"], year=None)

    states = []
    for key in [protocol["topic"], *sorted(topics - {protocol["topic"]})]:
        state = index_entry(currency, key)
        states.append({k: state[k] for k in STATE})
        checked, screened = state["last_checked"], state["last_screened_through"]
        detail = state["detail"]
        for code in state["attention"]:
            if code == "never_checked":
                warn("topic_never_checked", "The topic has no recorded check.", topic=key)
            elif code == "check_stale":
                warn("topic_check_stale", "The topic check is overdue.",
                     topic=key, age_days=state["age_days"], last_checked=checked)
            elif code == "clock_before_last_check":
                warn(code, "The planning date precedes the last check.",
                     topic=key, age_days=state["age_days"], last_checked=checked)
            elif code == "screening_incomplete":
                warn("screening_behind_check", "Screening does not cover the last check.",
                     topic=key, last_checked=checked, last_screened_through=screened)
            elif code == "unscreened_candidates":
                warn(code, "Candidates await screening.", topic=key,
                     count=state["unscreened_candidates"], ids=detail.get(code, []))
            elif code == "unreviewed_corrections":
                warn(code, "A correction or retraction of a current source awaits review.",
                     topic=key, ids=detail.get(code, []))
            elif code == "document_check_stale":
                warn(code, "A web document has no recent confirmed check.",
                     topic=key, ids=detail.get(code, []))
            elif code == "replacement_withdrawn":
                warn(code, "A replacement was withdrawn.", topic=key, ids=detail.get(code, []))
            elif code == "document_changed":
                warn(code, "An automatic document check awaits acceptance.", topic=key, ids=detail.get(code, []))
            elif code == "report_not_ingested":
                warn(code, "The supplied report differs from the latest ingested report.",
                     topic=key, report_date=state["report_date"])
            elif code == "report_incomplete":
                # Keep the planner's existing last_check_incomplete warning below.
                continue
            elif code == "strategies_changed":
                warn(code, "Check the saved searches.", topic=key, strategies=detail.get(code, []))
            elif code == "index_pages_changed":
                warn(code, "Check the watched pages.", topic=key, urls=detail.get(code, []))
            else:
                warn("topic_attention", "The index flags this topic.", topic=key, attention=code)
        if state["report_complete"] is False or "report_incomplete" in state["attention"]:
            warn("last_check_incomplete", "The supplied check report is incomplete or outdated.",
                 topic=key, report_date=state["report_date"])
    return dict(source=documents[0], additional_sources=documents[1:], currency=states[0],
                additional_topics=states[1:], warnings=warnings)
