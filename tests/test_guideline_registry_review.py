"""Offline regressions for recording, screening and watch failures."""

import json
import shutil
import socket
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest

import guideline_registry as registry
import guideline_watch
from guideline_registry.remote import Client, Response, filtered, normalize
from guideline_registry.watch import DATA, check, markdown, read, save


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("Network access attempted")

    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    monkeypatch.setattr("guideline_registry.remote.time.sleep", lambda delay: None)


# Synthetic failure cases from the independent check. Real responses are replayed above.
PAGE = "https://example.test/guidelines"
TODAY = date.today().isoformat()


@pytest.fixture
def small(tmp_path):
    data = tmp_path / "index"
    (data / "index_snapshots").mkdir(parents=True)
    save(
        data / "topics.json",
        [
            dict(
                id="test",
                site="Test",
                setting="Primary",
                description="Example",
                search_strategies=[dict(name="First", query="test[ti]")],
                index_pages=[PAGE],
                current_sources=["pmid-100"],
                last_checked=TODAY,
                last_screened_through=TODAY,
            )
        ],
    )
    save(
        data / "sources.json",
        [
            dict(
                id="pmid-100",
                title="Existing",
                first_author=None,
                issuing_body=None,
                journal="J",
                year=2024,
                doi="10.1000/existing",
                pmid="100",
                pmcid=None,
                document_type="guideline",
                topics=["test"],
                status="current",
                status_reason="Existing",
                supersedes=[],
                superseded_by=[],
                corrections=[],
                added_on="2024-01-01",
                checked_on="2024-01-01",
            )
        ],
    )
    save(data / "index_snapshots/test.json", dict(url=PAGE, links=[dict(text="Guide", target=PAGE)]))
    return data


def fake(
    hits=(),
    *,
    html=None,
    crossref=None,
    comments="",
    published="Spring 2026",
    dois=None,
    document=b"<p>Version 1</p>",
    search=None,
):
    def respond(url):
        if url == PAGE:
            return html if html is not None else f'<a href="{PAGE}">Guide</a>'.encode()
        params = parse_qs(urlsplit(url).query)
        if "esearch" in url:
            if search:
                return search
            ids = "".join(f"<Id>{i}</Id>" for i in hits)
            return f"<eSearchResult><Count>{len(hits)}</Count><IdList>{ids}</IdList></eSearchResult>".encode()
        if "efetch" in url:
            articles = []
            for pmid in params["id"][0].split(","):
                doi = {"100": "10.1000/existing", **(dois or {})}.get(pmid, "10.1000/" + pmid)
                articles.append(f"""<PubmedArticle><MedlineCitation><PMID>{pmid}</PMID>
                  <Article><ArticleTitle>Guide {pmid}</ArticleTitle><Journal><Title>J</Title>
                  <JournalIssue><PubDate><MedlineDate>{published}</MedlineDate></PubDate></JournalIssue>
                  </Journal></Article><CommentsCorrectionsList>{comments}</CommentsCorrectionsList>
                  </MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="doi">{doi}</ArticleId>
                  <ArticleId IdType="pmc">PMC{pmid}</ArticleId></ArticleIdList></PubmedData></PubmedArticle>""")
            return ("<PubmedArticleSet>" + "".join(articles) + "</PubmedArticleSet>").encode()
        if "crossref" in url:
            work = {"DOI": url.split("works/")[1], "title": ["Test"], "published": {"date-parts": [[2024]]}}
            return json.dumps({"message": {**work, **(crossref or {})}}).encode()
        if document is None:
            raise TimeoutError()
        return document

    return Client(respond)


def run(data, client=None, *, since=None, ingest=True):
    path = data.parent / "report.json"
    save(path, check(data, client=client or fake(), since=since))
    if ingest:
        registry.ingest(path, data=data)
    return path


def promote(data, sid, topics="test"):
    registry.screen(
        id=sid, decision="current", topics=topics, document_type="guideline", reason="Test", data=data
    )


@pytest.mark.parametrize(
    "count,extra,message",
    [
        (5, "", "incomplete PubMed"),
        (10005, "", "9,999"),
        (1, "<ErrorList><PhraseNotFound>bad phrase</PhraseNotFound></ErrorList>", "bad phrase"),
    ],
)
def test_invalid_esearch(small, count, extra, message):
    response = f"<eSearchResult><Count>{count}</Count><IdList><Id>100</Id></IdList>{extra}</eSearchResult>"
    rep = check(small, client=fake(search=response.encode()))
    assert not rep["complete"] and message in markdown(rep)


@pytest.mark.parametrize(
    "published,year",
    [("Spring 2026", 2026), ("Winter 1899-1900", 1900), ("Autumn", None), ("Fall 2101", None)],
)
def test_medline_dates(small, published, year):
    rep = read(run(small, fake(["201"], published=published)))
    assert rep["complete"] and rep["candidates"][0]["year"] == year
    assert registry.show(id="pmid-201", data=small)["year"] == year
    if year is None:
        assert "PMID 201" in markdown(rep).split("Missing publication years")[1].split("##")[0]


@pytest.mark.parametrize("status,attempts", [(403, 1), (404, 1), (408, 3), (429, 3), (500, 3), (None, 3)])
def test_retry_policy(small, monkeypatch, status, attempts):
    monkeypatch.setenv("NCBI_API_KEY", "private")
    calls = []

    def respond(url):
        calls.append(url)
        if status:
            raise HTTPError(url, status, url, {}, None)
        raise TimeoutError(url)

    report = check(small, client=Client(respond))
    assert not report["complete"] and len(calls) == 4 * attempts + (status == 404)
    assert "private" not in markdown(report) + json.dumps(report)


@pytest.mark.parametrize("offset", [0, 1, 2])
def test_since_never_records_even_with_new_strategy(small, offset):
    topics = read(small / "topics.json")
    last = date.today() - timedelta(days=5)
    topics[0].update(last_checked=last.isoformat(), last_screened_through=last.isoformat())
    if offset == 0:
        topics[0]["search_strategies"].append(dict(name="S2", query="test[tiab]"))
    save(small / "topics.json", topics)
    path = run(small, since=(last + timedelta(days=offset)).isoformat())
    assert not registry.currency_state(report=path, data=small)[0]["report_complete"]
    with pytest.raises(ValueError, match="without --since"):
        registry.record_check("test", path, data=small)


def test_report_guards_and_digests(small, monkeypatch):
    path = run(small, ingest=False)
    with pytest.raises(ValueError, match="Ingest"):
        registry.record_check("test", path, data=small)
    registry.ingest(path, data=small)
    registry.record_check("test", path, data=small)
    monkeypatch.chdir(small.parent)
    monkeypatch.setenv("GUIDELINE_WATCH_REPORT", str(path))
    save(small.parent / "watch_report.json", {})
    state = registry.currency_state(data=small, max_age_days=0)[0]
    assert state["up_to_date"] and state["report_complete"] is state["report_date"] is None
    assert registry.currency_state(date.today() + timedelta(days=1), 0, data=small)[0]["stale"]
    early = registry.currency_state(date.today() - timedelta(days=1), data=small)[0]
    assert early["stale"] and early["attention"] == ["clock_before_last_check"]
    topics = read(small / "topics.json")
    topics[0]["search_strategies"][0]["query"] += " changed"
    topics[0]["index_pages"].append(PAGE + "/new")
    save(small / "topics.json", topics)
    save(
        small / "index_snapshots/other.json", dict(url=PAGE + "/new", links=[dict(text="Guide", target=PAGE)])
    )
    state = registry.currency_state(data=small, report=path)[0]
    assert state["attention"] == ["index_pages_changed", "report_incomplete", "strategies_changed"]
    assert not state["report_complete"]
    rep = read(path)
    rep.update(sources=[], complete=False, topics=[], date=(date.today() + timedelta(days=1)).isoformat())
    save(path, rep)
    with pytest.raises(ValueError) as caught:
        registry.record_check("test", path, data=small)
    for term in ("incomplete", "Topic absent", "strategies", "page check", "pmid-100", "Future"):
        assert term in str(caught.value)
    rep.update(date="2020-01-01")
    save(path, rep)
    with pytest.raises(ValueError, match="predates"):
        registry.record_check("test", path, data=small)


def test_c2_missing_sources(tmp_path):
    data = shutil.copytree(DATA, tmp_path / "guidelines")
    ids = read(Path(__file__).parent / "fixtures/guideline_watch/c2-source-ids.json")
    topics, records = registry.validate(data)
    sources = [
        dict(id=r["id"], pmid=r["pmid"], doi=r["doi"], pubmed=[], crossref={}, watched=True)
        for r in records
        if r["status"] == "current"
    ]
    for row in sources:
        r = next(r for r in records if r["id"] == row["id"])
        if "watch" in r:
            row.update(url=r["url"], **r["watch"])
    rep = dict(
        complete=True,
        incomplete=[],
        date=TODAY,
        since=None,
        sources=sources,
        candidates=[],
        topics=[t["id"] for t in topics],
        pages=[read(p) for p in (data / "index_snapshots").glob("*.json")],
        strategies=[dict(topic=t["id"], pmids=[], **s) for t in topics for s in t["search_strategies"]],
    )
    path = tmp_path / "c2.json"
    save(path, rep)
    assert all(t["report_complete"] for t in registry.currency_state(data=data, report=path))
    rep["sources"] = [r for r in sources if r["id"] in ids]
    save(path, rep)
    # Current sources absent from the replayed report; the index has grown since, so only the original five are pinned.
    assert {"pmid-40839895", "pmid-33384390", "pmid-32461298", "pmid-39603501", "pmid-39971233"} <= (
        {r["id"] for r in sources} - set(ids))
    state = next(t for t in registry.currency_state(data=data, report=path) if t["id"] == "bladder-directed")
    assert state["report_complete"] is False
    with pytest.raises(ValueError, match="pmid-40839895"):
        registry.record_check("bladder-directed", path, data=data)


def test_index_decoding_and_filter():
    for header, meta, encoding in [
        (None, "", "latin-1"),
        (None, "<meta charset=cp1250>", "cp1250"),
        ("cp1250", "<meta charset=utf-8>", "cp1250"),
    ]:
        title = "Société" if encoding == "latin-1" else "Łódź"
        body = Response((meta + f'<a href="/guide">{title}</a>').encode(encoding))
        body.charset = header
        assert Client(lambda _: body).links(PAGE)[0]["text"] == title
    links = [
        dict(text="Link", target=PAGE + "?x=1&state=a&nonce=b#abc"),
        dict(text="Link", target="https://example.test/cdn-cgi/a"),
        dict(text="Skip", target=PAGE + "/ignore"),
    ]
    assert filtered(links, ["/ignore$"]) == [dict(text="Link", target=PAGE + "?x=1")]


def test_page_changes_and_acceptance(small):
    assert not check(small, client=fake(html=b"<div>Loading</div>"))["complete"]
    path = run(small, fake(html=b'<a href="/privacy">Privacy</a>'))
    assert read(path)["complete"]
    state = registry.currency_state(data=small, report=path)[0]
    assert "screening_incomplete" in state["attention"] and not state["stale"]
    with pytest.raises(ValueError, match="Unaccepted page"):
        registry.record_check("test", path, data=small)
    registry.accept_pages(path, [PAGE], "Reviewed", data=small)
    snapshot = read(small / "index_snapshots/test.json")
    assert snapshot["accepted_on"] == TODAY and snapshot["accept_note"] == "Reviewed"
    registry.record_check("test", path, data=small)
    assert registry.currency_state(data=small)[0]["up_to_date"]
    (small / "index_snapshots/test.json").unlink()
    assert "index_pages_changed" in registry.currency_state(data=small)[0]["attention"]
    with pytest.raises(ValueError, match="missing snapshot"):
        registry.validate(small)


@pytest.mark.parametrize(
    "prefix",
    [
        "doi: ",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "doi.org/",
        "dx.doi.org/",
        "https://",
        "DOI: https://doi.org/",
    ],
)
def test_normalized_duplicate(small, prefix):
    doi = prefix + "10.1000/ExisTing"
    assert normalize(doi) == "10.1000/existing"
    with pytest.raises(ValueError, match="pmid-100"):
        registry.add(doi=doi, topics="test", note="test", client=fake(), data=small)
    with pytest.raises(ValueError, match="pmid-100"):
        registry.add(pmid="999", topics="test", note="test", data=small, client=fake(dois={"999": doi}))


def test_two_pmids_same_doi(small):
    client = fake(["501", "502"], dois={"501": "10.1000/shared", "502": "DOI:10.1000/SHARED"})
    path = run(small, client)
    rep = read(path)
    assert [c["shared_with"] for c in rep["candidates"]] == [["502"], ["501"]]
    assert "PMID 502 shares 10.1000/shared with PMID 501" in markdown(rep)
    registry.ingest(path, data=small)
    records = registry.validate(small)[1]
    assert [r["pmid"] for r in records] == ["100", "501", "502"]
    assert all(r["shared_doi"] == "10.1000/shared" and not r["doi"] for r in records[1:])


def comment(kind):
    return f'<CommentsCorrections RefType="{kind}"><RefSource>J</RefSource><PMID>999</PMID></CommentsCorrections>'


def test_doi_only_lifecycle(small):
    sid = registry.add(doi="DOI:10.1000/abc", note="Test", topics="test", client=fake(), data=small)
    assert registry.show(id=sid, data=small)["found_by"] == ["manual"]
    path = run(small)
    with pytest.raises(ValueError, match=sid):
        registry.record_check("test", path, data=small)
    with pytest.raises(ValueError, match="--id"):
        registry.screen(None, "screened_out", "test", data=small)
    promote(small, sid)
    path = run(small, fake(["499"], dois={"499": "10.1000/abc"}, comments=comment("RetractionIn")))
    rep = read(path)
    assert not rep["candidates"] and sid + " PMID 499" in markdown(rep)
    source = registry.show(pmid="499", data=small)
    assert source["id"] == sid and source["pmcid"] == "PMC499"
    assert source["corrections"][0]["type"] == "RetractionIn"
    assert not source["corrections"][0]["reviewed"]


@pytest.mark.parametrize("kind", ["retraction", "withdrawal", "removal"])
def test_review_corrections_and_noncorrective_relations(small, kind):
    work = {
        "updated-by": [{"type": kind, "DOI": "10.1000/Notice"}],
        "relation": {
            "has-part": [{"id": "supp1"}],
            "is-preprint-of": [{"id": "pre"}],
            "is-translation-of": [{"id": "translation"}],
        },
    }
    path = run(
        small, fake(comments=comment("RetractedIn") + comment("CommentIn"), crossref=work), ingest=False
    )
    text = markdown(read(path))
    assert text.index(kind + " ") < text.index("## Searches") and "supp1" in text
    with pytest.raises(ValueError, match="Missing correction"):
        registry.record_check("test", path, data=small)
    registry.ingest(path, data=small)
    source = registry.show(id="pmid-100", data=small)
    assert len(source["corrections"]) == 2 and source["checked_on"] == TODAY
    assert source["corrections"][1]["citation"] == "10.1000/notice"
    assert registry.currency_state(data=small)[0]["detail"]["unreviewed_corrections"] == ["pmid-100"]
    with pytest.raises(ValueError, match="Unreviewed corrections pmid-100"):
        registry.record_check("test", path, data=small)
    for entry in source["corrections"]:
        registry.review_correction(id="pmid-100", correction=entry["number"], note="Read", data=small)
    registry.ingest(path, data=small)
    registry.record_check("test", path, data=small)
    assert registry.currency_state(data=small)[0]["up_to_date"]
    registry.withdraw(id="pmid-100", reason="Test", data=small)
    assert registry.show(pmid="100", data=small)["status"] == "withdrawn"
    assert not registry.currency_state(data=small)[0]["current_sources"]


def test_new_and_indexed_candidate_corrections(small):
    path = run(small, fake(["300"], comments=comment("ErratumIn") + comment("CommentIn")))
    before = {p: p.read_bytes() for p in small.glob("*.json")}
    registry.ingest(path, data=small)
    assert all(p.read_bytes() == v for p, v in before.items())
    source = registry.show(pmid="300", data=small)
    assert len(source["comments"]) == 2 and source["found_by"] == ["First"]
    assert len(source["corrections"]) == 1 and source["corrections"][0]["type"] == "ErratumIn"
    work = {"updated-by": [{"type": "correction", "DOI": "10.1000/abc"}]}
    path = run(small, fake(comments=comment("RetractionIn"), crossref=work))
    row = next(r for r in read(path)["sources"] if r["id"] == "pmid-300")
    assert row["crossref"] == work and row["pubmed"][0]["type"] == "RetractionIn"
    promote(small, "pmid-300")
    assert len(registry.show(pmid="300", data=small)["corrections"]) == 3
    with pytest.raises(ValueError, match="Unreviewed corrections pmid-100, pmid-300"):
        registry.record_check("test", path, data=small)


def test_multitopic_and_unchecked_promotion(small):
    topics = read(small / "topics.json")
    save(small / "topics.json", topics + [dict(topics[0], id="bed", current_sources=[])])
    path = run(small, fake(["400"]))
    assert set(registry.show(pmid="400", data=small)["topics"]) == {"bed", "test"}
    with pytest.raises(ValueError, match="--topics"):
        registry.screen("400", "current", "test", document_type="guideline", data=small)
    registry.screen("400", "screened_out", "test", data=small)
    with pytest.raises(ValueError, match="already"):
        promote(small, "pmid-400", "bed")
    registry.screen("400", "candidate", "reopen", data=small)
    promote(small, "pmid-400", "bed")
    a, b = registry.currency_state(data=small, report=path)
    assert a["current_sources"] == ["pmid-100"] and b["current_sources"] == ["pmid-400"]
    assert not b["report_complete"] and b["last_screened_through"] is None
    with pytest.raises(ValueError, match="Missing source check pmid-400"):
        registry.record_check("bed", path, data=small)
    registry.record_check("bed", run(small), data=small)


def test_add_and_insert_edition(small):
    for pmid in ("101", "102", "103"):
        assert (
            registry.add(pmid=pmid, note="Test", topics="test", client=fake(), data=small) == "pmid-" + pmid
        )
    promote(small, "pmid-102")
    registry.supersede("pmid-100", "pmid-102", "Latest", data=small)
    registry.supersede("pmid-101", "pmid-102", "Latest", data=small)
    registry.supersede("pmid-100", "pmid-101", "Intermediate", data=small)
    assert registry.show(pmid="100", data=small)["superseded_by"] == ["pmid-102", "pmid-101"]
    assert registry.show(pmid="101", data=small)["supersedes"] == ["pmid-100"]
    with pytest.raises(ValueError, match="cycle"):
        registry.supersede("pmid-102", "pmid-100", "Test", data=small)
    registry.withdraw(pmid="103", reason="Test", data=small)
    assert registry.show(pmid="103", data=small)["status"] == "withdrawn"
    registry.validate(small)


def web(small, mode, pattern=None):
    sid = registry.add(
        url="https://example.test/doc",
        title="Web",
        year=2025,
        version="Version 1",
        issuing_body="Society",
        topics="test",
        note="Test",
        watch=mode,
        version_pattern=pattern,
        client=fake(),
        data=small,
    )
    promote(small, sid)
    return sid


@pytest.mark.parametrize("pattern", [None, r"Version \d+"])
def test_automatic_document(small, pattern):
    sid = web(small, "auto", pattern)
    same = fake(document=b"<style>new</style><p>Version   1</p><script>123</script>")
    path = run(small, same)
    registry.record_check("test", path, data=small)
    new = fake(document=b"<p>Version 2</p>Version 3")
    path = run(small, new)
    assert sid in markdown(read(path)).split("Changed web documents")[1].split("##")[0]
    with pytest.raises(ValueError, match="Unaccepted document " + sid):
        registry.record_check("test", path, data=small)
    registry.accept_document(id=sid, report=path, note="Read", data=small)
    registry.record_check("test", path, data=small)
    state = registry.show(id=sid, data=small)["watch"]["state"]
    assert state == ("Version 2" if pattern else sha256(b"Version 2 Version 3").hexdigest())
    bad = run(small, fake(document=None))
    assert not read(bad)["complete"] and sid in markdown(read(bad)).split("Failed document checks")[1]
    with pytest.raises(ValueError, match="incomplete"):
        registry.record_check("test", bad, data=small)
    if pattern:
        assert not check(small, client=fake(document=b"No version"))["complete"]


def test_manual_document(small):
    sid = web(small, "manual")
    path = run(small, fake(document=None))
    assert read(path)["complete"] and registry.show(id=sid, data=small)["checked_on"] is None
    assert registry.currency_state(data=small)[0]["detail"]["document_check_stale"] == [sid]
    registry.confirm_document(id=sid, note="Read", data=small)
    assert registry.show(id=sid, data=small)["checked_on"] == TODAY
    registry.record_check("test", path, data=small)
    assert registry.currency_state(date.today() + timedelta(days=90), data=small)[0]["up_to_date"]
    assert registry.currency_state(date.today() + timedelta(days=91), data=small)[0]["detail"][
        "document_check_stale"
    ] == [sid]
    registry.validate(small)


@pytest.mark.parametrize(
    "fault",
    [
        "id",
        "pmid",
        "doi",
        "topic_id",
        "unknown",
        "missing_current",
        "extra_current",
        "inverse",
        "replacement",
        "reviewed",
        "review_note",
        "reviewed_on",
        "bad_date",
        "missing_identifier",
        "unknown_field",
    ],
)
def test_validate_broken_state(small, fault):
    topics, records = registry.validate(small)
    r = records[0]
    if fault in ("id", "pmid", "doi"):
        duplicate = dict(r, id="other", pmid="200", doi="10.1000/other", status="candidate")
        duplicate[fault] = "http://dx.doi.org/10.1000/EXISTING" if fault == "doi" else r[fault]
        records.append(duplicate)
    elif fault == "topic_id":
        topics.append(dict(topics[0], description="Other"))
    elif fault == "unknown":
        r["topics"].append("unknown")
    elif fault == "missing_current":
        topics[0]["current_sources"] = []
    elif fault == "extra_current":
        topics[0]["current_sources"].append("other")
    elif fault == "inverse":
        records.append(
            dict(r, id="other", pmid="200", doi=None, status="superseded", superseded_by=[r["id"]])
        )
    elif fault == "replacement":
        r["status"] = "superseded"
        topics[0]["current_sources"] = []
    elif fault == "bad_date":
        topics[0]["last_checked"] = "2026-02-30"
    elif fault == "missing_identifier":
        r.update(doi=None, pmid=None)
    elif fault == "unknown_field":
        r["extra"] = "bad"
    else:
        entry = dict(
            type="ErratumIn", pmid=None, citation="J", reviewed=False, reviewed_on=None, review_note=None
        )
        del entry[fault]
        r["corrections"].append(entry)
    save(small / "topics.json", topics)
    save(small / "sources.json", records)
    with pytest.raises(ValueError):
        registry.validate(small)
    with pytest.raises(ValueError):
        registry.withdraw(id="pmid-100", reason="Test", data=small)
    assert read(small / "sources.json") == records


def test_cli_refusals_and_post_validation(small, capsys):
    before = (small / "sources.json").read_bytes()
    with pytest.raises(SystemExit):
        guideline_watch.main(
            ["screen", "--data", str(small), "--pmid", "123", "--decision", "candidate", "--reason", "test"]
        )
    assert "Traceback" not in capsys.readouterr().err
    with pytest.raises(ValueError, match="unknown topics"):
        registry.add(pmid="201", note="Test", topics="invalid", client=fake(), data=small)
    assert (small / "sources.json").read_bytes() == before


def test_matched_erratum_and_distinct_doi(small):
    comment_xml = comment("ErratumIn").replace(">J<", ">J doi: 10.1000/Erratum.<")
    work = {
        "updated-by": [
            {"type": "erratum", "DOI": "10.1000/erratum"},
            {"type": "erratum", "DOI": "10.1000/erratum2"},
        ]
    }
    run(small, fake(comments=comment_xml, crossref=work))
    entries = registry.show(pmid="100", data=small)["corrections"]
    assert len(entries) == 2
    assert entries[1]["citation"] == "10.1000/erratum2"


def test_shared_with_indexed_citation(small):
    path = run(small, fake(["502"], dois={"502": "10.1000/existing"}))
    registry.ingest(path, data=small)
    assert registry.show(pmid="502", data=small)["shared_doi"] == "10.1000/existing"
    assert registry.show(pmid="100", data=small)["doi"] == "10.1000/existing"


def test_pdf_text_watch(monkeypatch):
    import subprocess

    calls = []

    def extract(cmd, **kwargs):
        calls.append((cmd, kwargs["input"]))
        return subprocess.CompletedProcess(cmd, 0, stdout=b"Version\n  2")

    monkeypatch.setattr(subprocess, "run", extract)
    assert Client(lambda _: b"%PDF-1.7").document(PAGE, r"Version \d+") == "Version 2"
    assert calls[0][0][0] == "pdftotext" and calls[0][1] == b"%PDF-1.7"


def test_hidden_and_inline_markup():
    body = b"""<head><title>Title</title></head><div hidden><div>Skip</div>Skip</div>
               <input hidden><span style="display: none">Skip</span>
               <p>Ver<b>sion</b> 1</p><div>Guide</div>"""
    assert Client(lambda _: body).document(PAGE) == sha256(b"Version 1 Guide").hexdigest()


def test_pubmed_error_redacts_key(monkeypatch, small):
    monkeypatch.setenv("NCBI_API_KEY", "test key")
    rep = check(
        small, client=fake(search=b"<r><ErrorList><PhraseNotFound>test+key</PhraseNotFound></ErrorList></r>")
    )
    assert "PhraseNotFound" in markdown(rep)
    assert "test+key" not in json.dumps(rep)


def test_new_pmid_from_doi_lookup_without_strategy_hits(small):
    sid = registry.add(doi="10.1000/abc", note="Test", topics="test", client=fake(), data=small)
    client = fake(dois={"499": "10.1000/abc"})
    client.search = lambda query, since, today: ["499"] if query.endswith("[doi]") else []
    report = read(run(small, client))
    assert not report["strategies"][0]["pmids"]
    assert registry.show(id=sid, data=small)["pmid"] == "499"


def test_stale_and_incomplete_screening(small):
    topics = read(small / "topics.json")
    topics[0].update(last_screened_through="2020-01-01")
    save(small / "topics.json", topics)
    state = registry.currency_state(data=small)[0]
    assert "screening_incomplete" in state["attention"] and not state["stale"]
    topics[0].update(last_checked=None, last_screened_through=None)
    save(small / "topics.json", topics)
    state = registry.currency_state(data=small)[0]
    assert "never_checked" in state["attention"] and state["stale"]


def test_first_page_check(small, monkeypatch):
    other = PAGE + "/new"
    topics = read(small / "topics.json")
    save(small / "topics.json", topics + [dict(topics[0], id="bed", current_sources=[])])
    registry.add_page(other, "test", data=small)
    client = fake()
    client.links = lambda url: [dict(text="Guide", target=url)]
    monkeypatch.setattr(guideline_watch, "check", lambda **kw: check(client=client, **kw))
    output = small.parent / "run"
    assert guideline_watch.main(["check", "--data", str(small), "--output", str(output)]) == 0
    report = read(output / "watch_report.json")
    assert report["pages"][1]["baseline"] is False
    assert "New page without baseline" in markdown(report)
    registry.ingest(output, data=small)
    registry.record_check("bed", output, data=small)
    assert registry.currency_state(data=small)[1]["up_to_date"]
    with pytest.raises(ValueError, match="Unaccepted page"):
        registry.record_check("test", output, data=small)
    with pytest.raises(ValueError, match="nonempty"):
        registry.accept_pages(output, [other], " ", data=small)
    with pytest.raises(ValueError, match="No successful"):
        registry.accept_pages(output, [other + "/missing"], "Read", data=small)
    registry.accept_pages(output, [other], "First review", data=small)
    snapshot, = (read(p) for p in (small / "index_snapshots").glob("*.json") if p.name != "test.json")
    assert snapshot == dict(url=other, links=report["pages"][1]["links"],
                            accepted_on=TODAY, accept_note="First review")
    registry.record_check("test", output, data=small)
    assert registry.currency_state(data=small)[0]["up_to_date"]


def test_failed_first_fetch_cannot_create_snapshot(small):
    (small / "index_snapshots/test.json").unlink()
    path = run(small, fake(html=b"<div>Loading</div>"))
    assert not read(path)["complete"]
    with pytest.raises(ValueError, match="No successful"):
        registry.accept_pages(path, [PAGE], "Review", data=small)
    assert not list((small / "index_snapshots").iterdir())


def test_retopic_and_clinical_protocol(small):
    topics = read(small / "topics.json")
    save(small / "topics.json", topics + [dict(topics[0], id="bed", current_sources=[])])
    sid = registry.add(pmid="200", topics="test", note="Review", client=fake(), data=small)
    registry.retopic(sid, "bed", "Narrower scope", data=small)
    assert registry.validate(small)[0][1]["current_sources"] == []
    args = ["--data", str(small), "--id", sid]
    guideline_watch.main(["screen", *args, "--decision", "current", "--topics", "bed",
                          "--document-type", "clinical protocol", "--reason", "Reviewed"])
    guideline_watch.main(["retopic", *args, "--topics", "test", "--reason", "Now primary"])
    (first, second), (_, r) = registry.validate(small)
    assert first["current_sources"] == ["pmid-100", sid] and second["current_sources"] == []
    assert r["topic_history"] == [
        dict(changed_on=TODAY, topics=["test"], reason="Narrower scope"),
        dict(changed_on=TODAY, topics=["bed"], reason="Now primary"),
    ]
    assert r["document_type"] == "clinical protocol" and r["status_reason"] == "Reviewed"
    for value in ("missing", "", "bed,bed", "test"):
        with pytest.raises(ValueError):
            registry.retopic(sid, value, "Scope", data=small)
    registry.withdraw(id=sid, reason="Withdrawn", data=small)
    with pytest.raises(ValueError, match="withdrawn"):
        registry.retopic(sid, "bed", "Scope", data=small)


def test_duplicate_correction_on_ingest(small):
    doi = "10.1000/erratum"
    work = {"updated-by": [{"type": "erratum", "DOI": doi}],
            "relation": {"erratum": [{"id": doi}]},
            "update-to": [{"type": "erratum", "DOI": doi}]}
    run(small, fake(crossref=work))
    assert len(registry.show(pmid="100", data=small)["corrections"]) == 2
    registry.review_correction(pmid="100", correction=1, note="Read", data=small)
    rows = read(small / "sources.json")
    rows[0]["corrections"].append(dict(type="Crossref updated-by erratum", citation=doi, pmid=None,
                                      reviewed=False, reviewed_on=None, review_note=None))
    save(small / "sources.json", rows)
    comments = comment("ErratumIn").replace(">J<", ">J doi: 10.1000/Erratum.<")
    path = run(small, fake(comments=comments, crossref=work))
    registry.ingest(path, data=small)
    forward, reverse = registry.show(pmid="100", data=small)["corrections"]
    assert forward["pmid"] == "999" and forward["review_note"] == "Read"
    assert reverse["type"] == "Crossref update-to erratum" and not reverse["reviewed"]


@pytest.mark.parametrize("code,agency", [(404, "Other"), (404, "Crossref"), (404, None),
                                         (404, ""), (404, "mismatch"), (403, "Other"), (503, "Other")])
def test_crossref_agency(small, code, agency):
    client = fake(comments=comment("ErratumIn"))
    respond = client.read
    lookups = []

    def read_url(url):
        if "api.crossref.org" in url:
            raise HTTPError(url, code, "", {}, None)
        if "doi.org" in url:
            lookups.append(url)
            if agency is None:
                raise TimeoutError()
            doi = "10.1000/other" if agency == "mismatch" else "10.1000/existing"
            return json.dumps([dict(DOI=doi, RA=agency)]).encode()
        return respond(url)

    client.read = read_url
    path = run(small, client)
    assert bool(lookups) == (code == 404)
    assert set(lookups) <= {"https://doi.org/doiRA/10.1000/existing"}
    r = registry.show(pmid="100", data=small)
    assert r["corrections"][0]["pmid"] == "999"
    if code == 404 and agency == "Other":
        assert read(path)["complete"]
        assert r["crossref"] == dict(status="not_registered_here", agency=agency)
        registry.review_correction(pmid="100", correction=1, note="Reviewed", data=small)
        registry.record_check("test", path, data=small)
        run(small)
        assert "crossref" not in registry.show(pmid="100", data=small)
    else:
        assert not read(path)["complete"] and "crossref" not in r
        assert r["checked_on"] == "2024-01-01"


def two_topics(data):
    topic, = read(data / "topics.json")
    save(data / "topics.json", [topic, dict(topic, id="other", current_sources=[])])


def test_stored_cross_topic_hits(tmp_path):
    data = shutil.copytree(DATA, tmp_path / "index")
    # Replay of three hits found under a second topic. The report is stamped now, later than any stored ingest.
    report = tmp_path / "report.json"
    rows = [
        dict(topic="bladder-nodes", name="Guidelines and consensus by site or organ", pmids=["21821489"]),
        dict(topic="rectum-gtv", name="Guidelines and consensus by site or organ", pmids=["37787973"]),
    ]
    save(report, dict(date=TODAY, created_at=datetime.now(timezone.utc).isoformat(),
                      topics=["bladder-nodes", "rectum-gtv"], strategies=rows, sources=[], pages=[]))
    # The two records are decided in the index. Reopen them under their first topic alone, as they stood before the hits.
    for sid, first in (("pmid-21821489", "bladder-directed"), ("pmid-37787973", "rectum-ctv")):
        registry.screen(id=sid, decision="candidate", reason="Review requested", data=data)
        registry.retopic(sid, first, "Narrowed for the replay", data=data)
    registry.ingest(report, data=data)
    states = {s["id"]: s for s in registry.currency_state(data=data)}
    for key, ids in [("bladder-nodes", ["pmid-21821489"]), ("rectum-gtv", ["pmid-37787973"])]:
        assert set(ids) <= set(states[key]["detail"]["unscreened_candidates"])
        assert not states[key]["up_to_date"] and states[key]["last_screened_through"] is None
        for sid in ids:
            history = registry.show(id=sid, data=data)["topic_history"][-1]
            assert key not in history["topics"] and key in history["reason"]
            assert any(s["name"] in history["reason"] for s in read(report)["strategies"] if s["topic"] == key)


def test_cross_topic_decisions_and_open_hit(small):
    two_topics(small)
    for pmid in ("101", "102", "103"):
        registry.add(pmid=pmid, note="Test", topics="test", client=fake(), data=small)
    registry.screen("101", "screened_out", "Outside", data=small)
    registry.supersede("pmid-102", "pmid-100", "Replaced", data=small)
    before = read(small / "sources.json")
    rep = check(small, topic="other", client=fake(["100", "101", "102", "103"]))
    hits = rep["indexed_under_other_topics"]["other"]
    assert {h["status"] for h in hits} == {"current", "superseded", "screened_out"}
    section = markdown(rep).split("## Indexed under other topics")[1].split("##")[0]
    assert all("other · " + h["id"] in section for h in hits)
    path = small.parent / "report.json"
    save(path, rep)
    registry.ingest(path, data=small)
    assert read(small / "sources.json")[:3] == before[:3]
    registry.retopic("pmid-103", "test", "Narrow", data=small)
    with pytest.raises(ValueError, match="Unscreened search hit pmid-103"):
        registry.record_check("other", path, data=small)


@pytest.mark.parametrize("failed", [False, True])
def test_supplied_report_status(small, failed, capsys):
    registry.record_check("test", run(small), data=small)
    assert registry.currency_state(data=small)[0]["up_to_date"]
    path = run(small, fake(["101"], comments=comment("RetractionIn"),
                           html=b"" if failed else b'<a href="/new">New</a>'), ingest=False)
    guideline_watch.main(["status", "--data", str(small), "--report", str(path)])
    state, = json.loads(capsys.readouterr().out)
    assert state == registry.currency_state(data=small, report=path)[0]
    assert not state["up_to_date"] and "report_not_ingested" in state["attention"]
    assert state["report_complete"] is not failed
    assert ("report_incomplete" in state["attention"]) == failed
    if failed:
        registry.ingest(path, data=small)
        assert "report_incomplete" in registry.currency_state(data=small, report=path)[0]["attention"]


def test_pending_changes_and_order(small):
    sid = web(small, "auto")
    old = small.parent / "old.json"
    shutil.copyfile(run(small), old)
    registry.record_check("test", old, data=small)
    changed = run(small, fake(html=b'<a href="/two">New</a>', document=b"Version 2"))
    assert read(old)["created_at"] < read(changed)["created_at"]
    with pytest.raises(ValueError, match="older"):
        registry.ingest(old, data=small)
    with pytest.raises(ValueError, match="latest"):
        registry.accept_pages(old, [PAGE], "Old", data=small)
    with pytest.raises(ValueError, match="latest"):
        registry.accept_document(id=sid, report=old, note="Old", data=small)
    with pytest.raises(ValueError, match="Cannot advance"):
        registry.record_check("test", old, data=small)
    run(small, fake(html=b"", document=None))
    detail = registry.currency_state(data=small)[0]["detail"]
    assert detail["document_changed"] == [sid] and detail["index_pages_changed"] == [PAGE]
    fresh = run(small)
    assert not registry.currency_state(data=small)[0]["detail"]
    registry.record_check("test", fresh, data=small)
    assert registry.currency_state(data=small)[0]["up_to_date"]


def test_legacy_and_shared_page_order(small):
    two_topics(small)
    path = small.parent / "legacy.json"
    legacy = check(small, client=fake())
    legacy.pop("created_at")
    save(path, legacy)
    registry.ingest(path, data=small)
    registry.ingest(path, data=small)
    save(path, dict(legacy, since=TODAY))
    with pytest.raises(ValueError, match="unordered"):
        registry.ingest(path, data=small)
    save(path, check(small, topic="other", client=fake()))
    new = small.parent / "new.json"
    save(new, check(small, topic="test", client=fake(html=b'<a href="/new">New</a>')))
    registry.ingest(new, data=small)
    with pytest.raises(ValueError, match="older"):
        registry.ingest(path, data=small)
    assert all(PAGE in s["detail"]["index_pages_changed"] for s in registry.currency_state(data=small))


def test_non_crossref_channel(small):
    records = read(small / "sources.json")
    records[0]["pmid"] = None
    save(small / "sources.json", records)
    client = fake()
    def missing(doi):
        raise HTTPError(doi, 404, "", {}, None)
    client.crossref = missing
    client.agency = lambda doi: "DataCite"
    path = run(small, client)
    assert not read(path)["complete"] and "No correction channel" in markdown(read(path))
    with pytest.raises(ValueError, match="incomplete"):
        registry.record_check("test", path, data=small)
    records[0].update(url=PAGE, version="1", watch=dict(mode="manual"))
    save(small / "sources.json", records)
    assert check(small, client=client)["complete"]


def test_unbaselined_page_allows_curation(small):
    sid = web(small, "auto")
    path = run(small, fake(comments=comment("ErratumIn")))
    two_topics(small)
    registry.add_page(PAGE + "/missing", "test", data=small)
    assert PAGE + "/missing" in registry.currency_state(data=small)[0]["detail"]["index_pages_changed"]
    with pytest.raises(ValueError, match="missing snapshot"):
        registry.validate(small)
    registry.accept_document(id=sid, report=path, note="Read", data=small)
    registry.review_correction(pmid="100", correction=1, note="Read", data=small)
    registry.retopic(sid, "other", "Changed", data=small)
    registry.withdraw(id=sid, reason="Done", data=small)
    new = registry.add(pmid="200", topics="test", note="Read", client=fake(), data=small)
    promote(small, new)
    registry.supersede("pmid-100", new, "Update", data=small)
    assert registry.show(id=new, data=small)["supersedes"] == ["pmid-100"]
    manual = registry.add(url=PAGE, version="1", year=2024, title="Manual", issuing_body="Body",
                          watch="manual", note="Read", topics="test", data=small)
    registry.confirm_document(id=manual, note="Read", data=small)


@pytest.mark.parametrize("pubmed,kind,brackets", [
    ("ErratumIn", "updated-by corrigendum", False),
    ("RetractionIn", "updated-by retraction", False),
    ("ErratumIn", "is-corrected-by", False),
    ("ErratumIn", "updated-by Erratum", False),
    ("ErratumIn", "erratum", True),
    ("ExpressionOfConcernIn", "has-expression-of-concern", True),
    ("UpdateIn", "is-updated-by", True),
])
def test_forward_notice_families(small, pubmed, kind, brackets):
    doi = "10.1016/j.ijrobp.2025.01.005"
    citation = f"J (doi:{doi})." if brackets else f"J doi: {doi}."
    run(small, fake(comments=comment(pubmed).replace(">J<", f">{citation}<")))
    registry.review_correction(pmid="100", correction=1, note="Read", data=small)
    if kind.startswith("updated-by "):
        work = {"updated-by": [{"type": kind.split()[1], "DOI": doi.upper()}]}
    else:
        work = {"relation": {kind: [{"id": doi.upper()}]}}
    run(small, fake(crossref=work))
    notice, = registry.show(pmid="100", data=small)["corrections"]
    assert notice["review_note"] == "Read" and notice["citation"] == citation
    work = {"relation": {kind: [{"id": doi + "0"}], "is-retracted-by" if pubmed != "RetractionIn"
                         else "is-corrected-by": [{"id": doi}]}}
    run(small, fake(crossref=work))
    assert len(registry.show(pmid="100", data=small)["corrections"]) == 3


def replacement_pair(data):
    two_topics(data)
    new = registry.add(pmid="200", topics="test", client=fake(), note="Test", data=data)
    promote(data, new, "test,other")
    registry.supersede("pmid-100", new, "New edition", data=data)
    return new


def test_replacement_coverage_and_withdrawal(small, capsys):
    new = replacement_pair(small)
    with pytest.raises(ValueError, match="pmid-100.*uncovered"):
        registry.retopic(new, "other", "Narrow", data=small)
    with pytest.raises(ValueError, match="pmid-100"):
        registry.reassess(new, "candidate", "Read", data=small)
    guideline_watch.main(["withdraw", "--data", str(small), "--id", new, "--reason", "Withdrawn"])
    output = capsys.readouterr().out
    assert new in output and "pmid-100" in output
    for state in registry.currency_state(data=small):
        assert state["detail"]["replacement_withdrawn"] == ["pmid-100", new]
    records = read(small / "sources.json")
    records[1]["topics"] = ["other"]
    save(small / "sources.json", records)
    for function in (registry.validate, registry.currency_state):
        with pytest.raises(ValueError, match="uncovered"):
            function(data=small)


def test_currency_validates_snapshot(small):
    save(small / "index_snapshots/test.json", dict(url=PAGE, links=[dict(target=PAGE, text="Guide")],
                                                  ignore_patterns=[".*"]))
    with pytest.raises(ValueError, match="empty index"):
        registry.currency_state(data=small)


@pytest.mark.parametrize("decision", ["candidate", "screened_out", "current"])
def test_screen_topic_history(small, decision):
    two_topics(small)
    sid = registry.add(pmid="200", topics="test", note="Read", client=fake(), data=small)
    topics = read(small / "topics.json")
    for topic in topics:
        topic["last_screened_through"] = TODAY
    save(small / "topics.json", topics)
    registry.screen(id=sid, topics="other", decision=decision, document_type="guideline", reason="Scope", data=small)
    assert registry.show(id=sid, data=small)["topic_history"] == [
        dict(topics=["test"], changed_on=TODAY, reason="Scope")]
    assert all(s["last_screened_through"] is None for s in registry.currency_state(data=small))


def test_revision_watch(small, monkeypatch, capsys):
    version, revision = r"Version \d+", r"Edit \d+"
    client = fake(document=b"Version 1 Edit 1 Edit 2")
    monkeypatch.setattr("guideline_registry.index.Client", lambda: client)
    guideline_watch.main(["add", "--data", str(small), "--url", PAGE + "/doc", "--watch", "auto", "--topics", "test",
                          "--title", "Guide", "--year", "2024", "--issuing-body", "Body", "--version", "1",
                          "--version-pattern", version, "--revision-pattern", revision, "--note", "Read"])
    sid = capsys.readouterr().out.strip()
    promote(small, sid)
    state = registry.show(id=sid, data=small)["watch"]["state"]
    assert state["version"] == "Version 1"
    assert state["revision_digest"] == sha256(json.dumps(["Edit 1", "Edit 2"]).encode()).hexdigest()
    for document in [b"Version 1 Edit 2 Edit 1", b"Version 2 Edit 1 Edit 2", b"Version 1 Edit 1 Edit 3"]:
        path = run(small, fake(document=document))
        assert sid in registry.currency_state(data=small)[0]["detail"]["document_changed"]
        with pytest.raises(ValueError, match="Unaccepted document"):
            registry.record_check("test", path, data=small)
    assert not check(small, client=fake())["complete"]
    registry.accept_document(id=sid, report=path, note="Read", data=small)
    registry.record_check("test", path, data=small)


def test_pattern_change_requires_acceptance(small):
    sid = web(small, "auto")
    old = run(small)
    guideline_watch.main(["set-patterns", "--data", str(small), "--id", sid,
                          "--version-pattern", r"Version \d+", "--revision-pattern", r"Edit \d+"])
    with pytest.raises(ValueError, match="automatic check"):
        registry.accept_document(id=sid, report=old, note="Wrong pattern", data=small)
    path = run(small, fake(document=b"Version 1 Edit 1"))
    with pytest.raises(ValueError, match="Unaccepted"):
        registry.record_check("test", path, data=small)
    registry.accept_document(id=sid, report=path, note="Read", data=small)
    registry.record_check("test", path, data=small)
    assert registry.currency_state(data=small)[0]["up_to_date"]


@pytest.mark.parametrize("decision", ["candidate", "screened_out"])
def test_reassessment_and_annotation(small, decision):
    two_topics(small)
    args = ["--data", str(small), "--id", "pmid-100"]
    guideline_watch.main(["annotate", *args, "--year", "2025", "--issuing-body", "Society",
                          "--document-type", "recommendation", "--note", "Metadata"])
    guideline_watch.main(["reassess", *args, "--decision", decision, "--topics", "other", "--reason", "Scope"])
    record = registry.show(pmid="100", data=small)
    annotation, reassessment = record["history"]
    assert annotation == dict(action="annotate", reason="Metadata", changed_on=TODAY,
                              previous=dict(year=2024, issuing_body=None, document_type="guideline"))
    assert reassessment["previous"] == dict(status="current", status_reason="Existing", supersedes=[])
    assert reassessment["reason"] == "Scope" and reassessment["changed_on"] == TODAY
    assert record["status"] == decision and record["topics"] == ["other"]
    a, b = registry.currency_state(data=small)
    assert not a["current_sources"] and not b["current_sources"]
    if decision == "candidate":
        assert b["last_screened_through"] is None
    registry.annotate("pmid-100", "New", year=2026, data=small)
    if decision == "screened_out":
        registry.retopic("pmid-100", "test", "Narrow", data=small)
        guideline_watch.main(["screen", *args, "--decision", "screened_out", "--reason", "New reason", "--reword"])
        r = registry.show(pmid="100", data=small)
        assert r["history"][-1] == dict(action="reword", reason="New reason", changed_on=TODAY,
                                        previous=dict(status_reason="Scope"))
        assert r["status"] == "screened_out" and r["status_reason"] == "New reason"
        assert r["topic_history"][-1]["topics"] == ["other"]


def test_review_note_history(small):
    run(small, fake(comments=comment("ErratumIn")))
    for note in ("First", "Second"):
        registry.review_correction(pmid="100", correction=1, note=note, data=small)
    r = registry.show(pmid="100", data=small)
    assert r["corrections"][0]["review_note"] == "Second"
    entry, = r["history"]
    assert entry["previous"]["correction"]["review_note"] == "First"
    assert entry["changed_on"] == TODAY and entry["reason"] == "Second"


def test_empty_baseline_guard(small):
    snapshot = small / "index_snapshots/test.json"
    save(snapshot, dict(url=PAGE, links=[dict(text="Guide", target=PAGE)], ignore_patterns=["privacy"]))
    path = run(small, fake(html=b'<a href="/privacy">Privacy</a>'))
    assert read(path)["pages"][0]["links"] == []
    with pytest.raises(ValueError, match="empty index"):
        registry.accept_pages(path, [PAGE], "Read", data=small)
    with pytest.raises(ValueError, match="nonempty"):
        registry.accept_pages(path, [PAGE], " ", allow_empty=True, data=small)
    guideline_watch.main(["accept-pages", "--data", str(small), "--page", PAGE, "--report", str(path),
                          "--allow-empty", "--note", "Reviewed empty list"])
    assert read(snapshot)["links"] == []
    registry.validate(small)
    registry.record_check("test", path, data=small)


def test_sitemap_replacement(small, monkeypatch):
    url = PAGE + "/map.xml"
    xml = b"""<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
    <url><loc>https://example.test/prostate</loc><lastmod>2026-01-01</lastmod></url>
    <url><loc>https://example.test/other</loc></url></urlset>"""
    monkeypatch.setattr(guideline_watch, "Client", lambda: Client(lambda _: xml))
    output = small.parent / "first"
    args = ["--data", str(small), "--page", url]
    guideline_watch.main(["add-page", *args, "--topics", "test"])
    guideline_watch.main(["check-page", *args, "--output", str(output)])
    guideline_watch.main(["accept-pages", *args, "--report", str(output), "--ignore-pattern", "/other",
                          "--note", "Reviewed"])
    registry.remove_page(PAGE, data=small)
    topic = registry.validate(small)[0][0]
    assert topic["index_pages"] == [url] and topic["last_screened_through"] is None
    snapshot, = (small / "index_snapshots").glob("*.json")
    assert read(snapshot)["links"] == [dict(target="https://example.test/prostate", text="2026-01-01")]


def test_changed_search_and_page_names(small):
    topics = read(small / "topics.json")
    topics[0]["search_strategies"].append(dict(name="Second", query="extra[ti]"))
    save(small / "topics.json", topics)
    registry.record_check("test", run(small), data=small)
    topics = read(small / "topics.json")
    topics[0]["search_strategies"][1]["query"] = "extra[tiab]"
    save(small / "topics.json", topics)
    registry.add_page(PAGE + "/new", "test", data=small)
    detail = registry.currency_state(data=small)[0]["detail"]
    assert detail["strategies_changed"] == ["Second"]
    assert detail["index_pages_changed"] == [PAGE + "/new"]


def test_report_time_conflict_does_not_partly_ingest(small):
    two_topics(small)
    path = run(small)
    previous = registry.validate(small)
    conflict = check(small, client=fake(["200"]))
    conflict["created_at"] = read(path)["created_at"]
    save(path, conflict)
    with pytest.raises(ValueError, match="older or unordered"):
        registry.ingest(path, data=small)
    assert registry.validate(small) == previous


def test_reassess_parallel_replacement(small):
    new = replacement_pair(small)
    other = registry.add(pmid="300", topics="test", client=fake(), note="Read", data=small)
    promote(small, other)
    registry.supersede("pmid-100", other, "Parallel", data=small)
    registry.reassess(new, "screened_out", "Scope", data=small)
    assert registry.show(pmid="100", data=small)["superseded_by"] == [other]
    assert registry.show(id=new, data=small)["history"][-1]["previous"]["supersedes"] == ["pmid-100"]


def test_reword_current_and_link_screened_edition(small):
    registry.add(pmid="101", note="Test", topics="test", client=fake(), data=small)
    registry.screen(pmid="101", decision="screened_out", reason="Older edition", data=small)
    guideline_watch.main(["screen", "--data", str(small), "--id", "pmid-100", "--decision", "current",
                          "--reason", "Updated rationale", "--reword"])
    with pytest.raises(ValueError, match="replacement edition"):
        registry.supersede("pmid-101", "pmid-100", "Old", data=small)
    registry.supersede("pmid-101", "pmid-100", "Replaced by pmid-100", data=small)
    new = registry.show(pmid="100", data=small)
    assert new["history"][-1]["previous"]["status_reason"] == "Existing"
    assert new["status"] == "current" and new["status_reason"] == "Updated rationale"
    assert new["supersedes"] == ["pmid-101"]
    old = registry.show(pmid="101", data=small)
    assert old["status"] == "superseded" and old["superseded_by"] == ["pmid-100"]
