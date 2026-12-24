import json
import shutil
import socket
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import jsonschema
import pytest

import guideline_registry as registry
import guideline_watch
from guideline_registry.remote import Client, article, normalize
from guideline_registry.watch import DATA, check, markdown, match, read, save

FIXTURES = Path(__file__).parent / "fixtures" / "guideline_watch"
FLOOR = set("""32861817 37506982 37201758 37251620 33186618 37633499 37729971
37808453 40154847 38986900 40914494 41783373 36410547 40151044 39971233
27528121 29496279 22483697 34118357 42744092""".split())


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("Network access attempted")

    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.delenv("GUIDELINE_WATCH_REPORT", raising=False)
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    monkeypatch.setattr("guideline_registry.remote.time.sleep", lambda delay: None)


@pytest.fixture
def data(tmp_path):
    return shutil.copytree(DATA, tmp_path / "guidelines")


@pytest.fixture(scope="module")
def citations():
    return {article(a)["pmid"]: a
            for path in FIXTURES.glob("citations-*.xml") for a in ET.parse(path).getroot()}


def validate(data):
    registry.validate(data)
    for name in ("topics", "sources"):
        schema = read(DATA.parent / "schemas" / f"guideline-{name}-1.0.schema.json")
        jsonschema.Draft202012Validator.check_schema(schema)
        jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker()).validate(
            read(data / f"{name}.json"))


def test_index_and_recall(citations):
    validate(DATA)
    topics = read(DATA / "topics.json")
    records = read(DATA / "sources.json")
    by_id = {r["id"]: r for r in records}
    assert len(records) == len(by_id) == len({r["pmid"] or r["id"] for r in records})
    assert len(topics) == len({t["id"] for t in topics})
    hits = set()
    topic_hits = {}
    for t in topics:
        assert len(t["search_strategies"]) == 3
        topic_hits[t["id"]] = set()
        for index, strategy in enumerate(t["search_strategies"]):
            stem = t["id"] + ("", "-broad", "-society")[index]
            # Replay the frozen search only. Check the exact additive change
            # separately so we never attribute old responses to new queries.
            query = strategy["query"]
            if index == 2:
                addition = (' OR "American Radium Society"[ti] OR "appropriate use criteria"[ti]'
                            ' OR "NCCN Clinical Practice Guidelines"[ti]')
                assert "Delphi[ti]" + addition in query
                query = query.replace(addition, "")
            fingerprint = sha256(query.encode()).hexdigest()
            assert read(FIXTURES / "queries.json")[stem] == fingerprint
            response = (FIXTURES / (stem + ".xml")).read_bytes()
            if index == 1:
                translated = ET.fromstring(response).findtext("QueryTranslation")
                for term in ("[Title/Abstract]", "[MeSH Terms]", "Practice Guideline",
                             "consensus development conference*", "Consensus Statement"):
                    assert term in translated
            if index == 2:
                translated = ET.fromstring(response).findtext("QueryTranslation")
                assert "Practice Guideline" in translated and "Consensus Statement" in translated
            client = Client(lambda url: response)
            topic_hits[t["id"]].update(client.search(query, None, None))
        hits.update(topic_hits[t["id"]])
        assert t["current_sources"] == [r["id"] for r in records
                                        if t["id"] in r["topics"] and r["status"] == "current"]
        assert t["current_sources"]
    assert FLOOR <= hits
    for pmid, relevant in read(FIXTURES / "recall.json").items():
        assert any(pmid in topic_hits[key] for key in relevant), pmid
    for sid, relevant in read(FIXTURES / "seed-current.json").items():
        assert by_id[sid]["status"] == "current"
        assert by_id[sid]["topics"] == relevant
    for old, new in (("22339742", "33118330"), ("15601330", "21199428"),
                     ("27516051", "34955419"), ("34955419", "41314142"),
                     ("27521030", "34955411"), ("30307776", "42946126")):
        assert by_id["pmid-" + old]["status"] == "superseded"
        assert "pmid-" + new in by_id["pmid-" + old]["superseded_by"]
    manual = {r["pmid"] for r in records if r["pmid"] and r.get("found_by") == ["manual"]}
    assert len(manual) == 34
    assert {"40874396", "37854671", "41988960"} <= manual
    assert by_id["frogg-prostate-bed-2025"]["topics"] == [
        "prostate-bed", "prostate-recurrence", "prostate-nodes"
    ]
    assert [n["pmid"] for n in by_id["pmid-27254838"]["corrections"]] == ["27717654"]
    assert hits | manual == set(citations) == {r["pmid"] for r in records if r["pmid"]}
    for r in records:
        assert set(r["topics"]) <= {t["id"] for t in topics}
        if "url" in r:
            expected = read(FIXTURES / "web-documents.json")[r["id"]]
            assert r["document_type"] == expected.get(
                "document_type", "clinical protocol" if "eviq.org.au" in r["url"] else "guideline")
            assert expected.items() <= r.items()
            assert r["watch"]["mode"] == ("manual" if "uroweb.org" in r["url"] else "auto")
            assert r["checked_on"]
            continue
        if r["pmid"]:
            raw = citations[r["pmid"]]
            assert raw.find(".//Abstract") is None
            item = article(raw)
        else:
            raw = read(FIXTURES / "crossref-frogg.json")
            author = raw["author"][0]
            item = dict(title=raw["title"][0], doi=normalize(raw["DOI"]), pmid=None, pmcid=None,
                        first_author=author["given"] + " " + author["family"],
                        year=raw["published"]["date-parts"][0][0], journal=raw["container-title"][0])
        for key in ("first_author", "title", "pmid", "pmcid", "doi", "year", "journal"):
            assert item[key] == r[key]
        for key, inverse in (("supersedes", "superseded_by"), ("superseded_by", "supersedes")):
            for sid in r[key]:
                assert r["id"] in by_id[sid][inverse]
    assert {r["id"] for r in records if "url" in r} == set(read(FIXTURES / "web-documents.json"))
    assert by_id["pmid-39971233"]["status"] == "current"
    for pmid in "42232852 17321620 35243017 43034599 32613091 3809178".split():
        assert by_id["pmid-" + pmid]["status"] == "screened_out"
    assert by_id["pmid-41314142"]["corrections"][0]["pmid"] == "41702238"
    assert by_id["pmid-22483697"]["corrections"][0]["type"] == "ErratumIn"


@pytest.fixture
def replay(data, citations):
    # Limit this replay to the real atlas DOI and the matching HTML excerpt.
    topics = read(data / "topics.json")
    topic = next(t for t in topics if t["id"] == "pelvic-oar")
    topic["current_sources"] = ["pmid-22483697"]
    topic["index_pages"] = topic["index_pages"][:1]
    save(data / "topics.json", [topic])
    records = read(data / "sources.json")
    save(data / "sources.json", [r for r in records if r["pmid"] == "22483697"])
    page = topic["index_pages"][0]
    snapshot = data / "index_snapshots" / "ciro-genitourinary.json"
    links = Client(lambda _: (FIXTURES / "nrg.html").read_bytes()).links(page)
    save(snapshot, dict(url=page, links=links[:1] + [dict(text="Old", target=page)]))

    def respond(url):
        params = parse_qs(urlsplit(url).query)
        if "esearch" in url:
            queries = [s["query"] for s in topic["search_strategies"]]
            index = queries.index(params["term"][0])
            return (FIXTURES / ("pelvic-oar.xml", "pelvic-oar-broad.xml", "pelvic-oar-society.xml")[index]).read_bytes()
        if "efetch" in url:
            root = ET.Element("PubmedArticleSet")
            root.extend(citations[pmid] for pmid in params["id"][0].split(","))
            return ET.tostring(root)
        if url == page:
            return (FIXTURES / "nrg.html").read_bytes()
        assert url.endswith("10.1016/j.ijrobp.2012.01.023")
        return (FIXTURES / "crossref-atlas.json").read_bytes()

    return respond


def test_replay(replay, data, monkeypatch, tmp_path, capsys):
    before = {p: p.read_bytes() for p in data.rglob("*.json")}
    monkeypatch.setattr(guideline_watch, "check", lambda **kw: check(client=Client(replay), **kw))
    assert guideline_watch.main(["check", "--data", str(data), "--output", str(tmp_path)]) == 0
    assert all(p.read_bytes() == v for p, v in before.items())
    report = read(tmp_path / "watch_report.json")
    assert report["complete"] and not report["incomplete"]
    assert len(report["pages"][0]["added"]) == 2
    assert report["pages"][0]["removed"][0]["text"] == "Old"
    assert report["sources"][0]["pubmed"][0]["type"] == "ErratumIn"
    assert "ErratumIn" in (tmp_path / "watch_report.md").read_text()
    hits = set().union(*(s["pmids"] for s in report["strategies"]))
    assert len(report["candidates"]) == len(hits) - 1
    book = next(c for c in report["candidates"] if c["pmid"] == "40997200")
    assert book["title"] == "Bladder cancer: diagnosis and management"
    assert "Practice Guideline" in book["publication_types"]
    assert registry.currency_state(data=data, report=tmp_path)[0]["unscreened_candidates"] == 0
    registry.ingest(tmp_path, data=data)
    assert registry.currency_state(data=data, report=tmp_path)[0]["unscreened_candidates"] == len(report["candidates"])
    with pytest.raises(ValueError, match="Unscreened"):
        registry.record_check("pelvic-oar", tmp_path, data=data)
    candidate = report["candidates"][0]
    registry.screen(candidate["pmid"], "screened_out", "Outside scope", report=tmp_path, data=data)
    assert registry.currency_state(data=data, report=tmp_path)[0]["unscreened_candidates"] == len(report["candidates"]) - 1
    validate(data)
    assert guideline_watch.main(["status", "--today", "2027-03-16"]) == 0
    assert json.loads(capsys.readouterr().out) == registry.currency_state("2027-03-16", 90)


def test_crossref_and_doi():
    client = Client(lambda _: (FIXTURES / "crossref-erratum.json").read_bytes())
    assert client.crossref("10.1016/j.ijrobp.2016.08.012")["update-to"][0]["type"] == "erratum"
    source = dict(pmid="123", doi="10.1000/Ab")
    assert match([source], dict(pmid="234", doi="https://doi.org/10.1000/ab")) == source
    assert not match([dict(pmid="1", doi=None)], dict(pmid="2", doi=None))


def test_failures_redact_credentials(data, monkeypatch, replay):
    monkeypatch.setenv("NCBI_API_KEY", "fake-sensitive")
    calls = []

    def fail(url):
        calls.append(url)
        raise OSError(url)

    report = check(data, since="2026-01-01", client=Client(fail))
    assert not report["complete"]
    assert "INCOMPLETE" in markdown(report)
    assert all(r["errors"] for part in ("strategies", "sources", "pages") for r in report[part])
    assert "fake-sensitive" not in json.dumps(report) + markdown(report)
    for url in calls:
        assert ("fake-sensitive" in url) == ("ncbi.nlm.nih.gov" in url)
        assert "email=" not in url
        if "esearch" in url:
            assert "datetype=edat" in url and "mindate=2026-01-01" in url
    partial = check(data, client=Client(lambda u: b"<PubmedArticleSet/>" if "efetch" in u else replay(u)))
    assert not partial["complete"] and partial["sources"][0]["errors"]
    assert partial["strategies"][0]["errors"]


def test_currency_and_guards(data, tmp_path):
    topics = read(data / "topics.json")
    t = topics[0]
    checked = date.fromisoformat(t["last_checked"])
    assert not registry.currency_state(checked + timedelta(days=90), 90, data=data)[0]["stale"]
    assert registry.currency_state(checked + timedelta(days=91), 90, data=data)[0]["stale"]
    t.update(last_checked=None, last_screened_through=None)
    save(data / "topics.json", topics)
    assert registry.currency_state(checked, 90, data=data)[0]["stale"]
    report = dict(complete=True, incomplete=[], date=date.today().isoformat(), since=None,
                  created_at=datetime.now(timezone.utc).isoformat(),
                  candidates=[], topics=[t["id"]], sources=[dict(id=r["id"], pmid=r["pmid"], doi=r["doi"], pubmed=[], crossref={}, watched=True)
                  for r in read(data / "sources.json") if r["id"] in t["current_sources"]],
                  pages=[read(p) for p in (data / "index_snapshots").glob("*.json")],
                  strategies=[dict(topic=t["id"], pmids=[], **s) for s in t["search_strategies"]])
    for r in read(data / "sources.json"):
        if "watch" in r and r["id"] in t["current_sources"]:
            row = next(row for row in report["sources"] if row["id"] == r["id"])
            row.update(url=r["url"], **r["watch"])
    path = tmp_path / "report.json"
    save(path, report)
    registry.screen("17321620", "candidate", "Review requested", data=data)
    with pytest.raises(ValueError, match="Unscreened"):
        registry.record_check(t["id"], path, data=data)
    with pytest.raises(ValueError, match="already"):
        registry.screen("29496279", "screened_out", "test", data=data)
    for r in read(data / "sources.json"):
        if t["id"] in r["topics"] and r["status"] == "candidate":
            registry.screen(id=r["id"], decision="screened_out", reason="Outside scope", data=data)
    for changes in (dict(complete=False), dict(since=checked.isoformat()), dict(sources=[])):
        save(path, {**report, **changes})
        with pytest.raises(ValueError):
            registry.record_check(t["id"], path, data=data)
    save(path, report)
    registry.ingest(path, data=data)
    registry.record_check(t["id"], path, data=data)
    assert read(data / "topics.json")[0]["last_screened_through"] == report["date"]


def test_reopen_exclusion(data):
    topics = read(data / "topics.json")
    topics[0]["last_screened_through"] = topics[0]["last_checked"]
    save(data / "topics.json", topics)
    registry.screen("17321620", "candidate", "Review requested", data=data)
    assert read(data / "topics.json")[0]["last_screened_through"] is None
    with pytest.raises(ValueError, match="already"):
        registry.screen("29496279", "candidate", "Review requested", data=data)


def test_index_baselines():
    baselines = [read(p) for p in (DATA / "index_snapshots").glob("*.json")]
    assert all(b["links"] for b in baselines)
    urls = {b["url"] for b in baselines}
    assert len(urls) == len(baselines)
    for domain, sites in {
        "www.nccn.org": {"prostate", "bladder", "rectum"},
        "kunskapsbanken.cancercentrum.se": {"prostate", "bladder", "rectum"},
        "dccg.dk": {"rectum"},
        "www.sundhed.dk/sitemap-kliniske-retningslinjer.xml": {"prostate"},
        "richtlijnendatabase.nl/richtlijn/prostaatcarcinoom": {"prostate"},
        "rcr-consensus-statements": {"bladder", "rectum"},
    }.items():
        page, = [b for b in baselines if domain in b["url"]]
        assert page["accepted_on"] and page["accept_note"]
        for topic in read(DATA / "topics.json"):
            assert (page["url"] in topic["index_pages"]) == (topic["id"].split("-")[0] in sites)
    topics = read(DATA / "topics.json")
    assert urls == {u for t in topics for u in t["index_pages"]}
    assert all(len(t["index_pages"]) > 1 for t in topics)
    pelvic = next(t for t in topics if t["id"] == "pelvic-oar")
    gi = "https://www.nrgoncology.org/ciro-gastrointestinal"
    assert gi in pelvic["index_pages"]
    assert any(b["url"] == gi and b["accept_note"] and b["accepted_on"] for b in baselines)


def test_screen_supersession(data):
    registry.screen("17321620", "candidate", "Test reopening", data=data)
    with pytest.raises(ValueError, match="uncovered"):
        registry.screen("17321620", "current", "test", topics="prostate-intact", supersedes=["pmid-22483697"], data=data)
    registry.screen("17321620", "current", "test only", topics="prostate-intact", supersedes=["pmid-29496279"], data=data)
    validate(data)
    records = {r["pmid"]: r for r in read(data / "sources.json")}
    assert records["29496279"]["superseded_by"] == ["pmid-17321620"]
    assert records["17321620"]["supersedes"] == ["pmid-29496279"]
    assert "pmid-29496279" not in read(data / "topics.json")[0]["current_sources"]


def test_narrow_rerun_keeps_unresolved(data, replay, tmp_path):
    first = check(data, client=Client(replay))
    def empty_search(url):
        if "esearch" in url:
            return b"<eSearchResult><Count>0</Count><IdList/></eSearchResult>"
        return replay(url)

    for directory in ("first", "second"):
        (tmp_path / directory).mkdir()
    save(tmp_path / "first/watch_report.json", first)
    registry.ingest(tmp_path / "first", data=data)
    second = check(data, client=Client(empty_search))
    assert not second["candidates"] and "carried_over" not in second
    path = tmp_path / "second/watch_report.json"
    save(path, second)
    registry.ingest(path, data=data)
    assert registry.currency_state(data=data)[0]["unscreened_candidates"] == len(first["candidates"])
    with pytest.raises(ValueError, match="Unscreened"):
        registry.record_check("pelvic-oar", path, data=data)
    registry.screen(first["candidates"][0]["pmid"], "screened_out", "Reviewed", data=data)
    third = check(data, client=Client(empty_search))
    assert len(third["indexed_candidates"]) == len(first["candidates"]) - 1


def test_rate_limit_and_truncation(monkeypatch):
    now = [0.]
    requests = []

    def reply(url):
        requests.append(now[0])
        return b"<eSearchResult><Count>2</Count><IdList><Id>1</Id></IdList></eSearchResult>"

    monkeypatch.setattr("guideline_registry.remote.time.monotonic", lambda: now[0])
    monkeypatch.setattr("guideline_registry.remote.time.sleep", lambda seconds: now.append(now.pop() + seconds))
    client = Client(reply)
    for _ in range(5):
        with pytest.raises(ValueError, match="incomplete"):
            client.search("test", None, None)
    assert requests[3] - requests[0] >= 1
    assert requests[4] - requests[1] >= 1


def test_programme_and_sitemap_targets():
    pages = {s["url"]: s for s in map(read, (DATA / "index_snapshots").glob("*.json"))}
    swedish = pages["https://kunskapsbanken.cancercentrum.se/vardprogram/"]
    for site in ("prostatacancer", "tjock-och-andtarmscancer", "urinblase-och-urinvagscancer"):
        assert any(l["target"].endswith(f"/diagnoser/{site}/vardprogram/") for l in swedish["links"])
    danish = pages["https://www.sundhed.dk/sitemap-kliniske-retningslinjer.xml"]
    assert all("/selskaber/daproca-" in l["target"] for l in danish["links"])
    assert any("kurativ-straalebehandling" in l["target"] for l in danish["links"])
    assert "https://www.sfro.fr/ressources/recorad" not in pages
