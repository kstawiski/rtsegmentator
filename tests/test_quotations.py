"""Quotations kept outside the public files, on synthetic protocols."""
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import zipfile

import pytest

import plan_targets
import target_planning
from clinical_llm import explain
from guideline_registry import currency_state, resolve
from guideline_registry.protocol_schema import WITHHELD, check_schema, read_json
from guideline_registry.quotations import (QuotationError, fingerprint, fingerprints, inline_texts, public_form,
                                           read_protocol)
from test_guideline_protocol import conflict_protocol
from test_portal_targets import CASE, api, job, submit, wait

ROOT = Path(__file__).parents[1]
FIXTURES = Path(__file__).parent / "fixtures/guideline_protocols"
NOTICE = "The quotations checked on 2005-04-02 are not stored on this server."
CASES = {"synthetic-switch": dict(facts={"enabled": True}, parameter_selections={"size": 1}),
         "synthetic-pattern": dict(facts={"colour": "red", "shapes": ["circle"]}, parameter_selections={"amount": 2}),
         "synthetic-variants": dict(facts={"enabled": True})}


@pytest.mark.parametrize("path", sorted((ROOT / "guidelines/protocols").glob("*.json")), ids=lambda path: path.name)
def test_published_files_hold_no_quotation(path):
    texts = inline_texts(read_json(path))
    assert not texts, (f"{path.name} holds {len(texts)} quotations. "
                       "Run python plan_targets.py split before you commit.")


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    def run(*args):
        monkeypatch.setattr(sys, "argv", ["plan_targets.py", "--data-dir", str(tmp_path / "guidelines"), *map(str, args)])
        capsys.readouterr()
        plan_targets.main()
        return capsys.readouterr().out
    return run


@pytest.fixture
def data(tmp_path, monkeypatch, run):
    """A registry with verified records, still written with its quotations."""
    monkeypatch.delenv("GUIDELINE_QUOTES_DIR", raising=False)
    data = tmp_path / "guidelines"
    shutil.copytree(FIXTURES, data)
    for name in CASES:
        rewrite(protocol_path(data, name))
        verify(run, data, name)
    return data


def rewrite(path, value=None):
    path.write_text(json.dumps(value or read_json(path), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def protocol_path(data, name="synthetic-switch"):
    return data / f"protocols/{name}.json"


def verify(run, data, name="synthetic-switch"):
    return run("verify", "--protocol", protocol_path(data, name), "--rules-dir", data / "rules", "--today", "2005-04-02")


def contents(directory):
    return {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


def plan(data, name="synthetic-switch"):
    path = protocol_path(data, name)
    sources = read_json(data / "sources.json")
    case = dict(schema=CASE["schema"], schema_version="1.0", protocol_id=name, **CASES[name])
    return resolve(read_protocol(path), case, sources, currency_state("2005-04-02", data=data),
                   vocabulary=read_json(data / "facts.json"), protocol_path=path, today="2005-04-02")


def without_quotations(value):
    if isinstance(value, dict):
        return {k: without_quotations(v) for k, v in value.items() if k not in WITHHELD}
    return [without_quotations(v) for v in value] if isinstance(value, list) else value


def test_split_and_join_restore_the_same_bytes(data, run):
    inline = contents(data / "protocols")
    listing = run("split")
    public, private = contents(data / "protocols"), contents(data / "quotes")
    assert str(data / "quotes/synthetic-switch.json") in listing
    assert b"Expand by 1 mm or 2 mm" in inline[Path("synthetic-switch.json")]
    assert not any(b"Expand by 1 mm or 2 mm" in raw for raw in public.values())
    for name in CASES:
        texts = read_json(data / f"quotes/{name}.json")
        assert all(fingerprint(text) == key for key, text in texts.items())
        assert set(texts) == fingerprints(read_json(protocol_path(data, name))) | fingerprints(
            read_json(f"{protocol_path(data, name)}.verification.json"))
    assert run("split").count("unchanged") == 3
    assert contents(data / "protocols") == public and contents(data / "quotes") == private
    run("join")
    joined = contents(data / "protocols")
    assert {p: raw for p, raw in joined.items() if "verification" not in p.name} == {
        p: raw for p, raw in inline.items() if "verification" not in p.name}
    assert run("join").count("unchanged") == 3
    run("split")
    assert contents(data / "protocols") == public and contents(data / "quotes") == private


def test_split_keeps_a_record_current_and_a_stale_record_stale(data, run):
    # Both directions, and a record without a single quotation.
    path = protocol_path(data)
    record = Path(f"{path}.verification.json")
    saved = read_json(record)
    empty = {key: [] if isinstance(value, list) else value for key, value in saved.items()}
    rewrite(record, empty)
    for command in ("split", "join"):
        run(command, "--protocol", path)
        assert read_json(record)["protocol_sha256"] == sha256(path.read_bytes()).hexdigest()
    rewrite(record, dict(saved, protocol_sha256="0" * 64))
    run("split", "--protocol", path)
    assert read_json(record)["protocol_sha256"] == "0" * 64
    assert plan(data)[1]["evidence_verification"]["status"] == "stale"


def test_split_refuses_a_protocol_that_changes_meanwhile(data, run, monkeypatch, capsys):
    path = protocol_path(data)
    record = Path(f"{path}.verification.json")
    before, write = record.read_bytes(), plan_targets.write_texts

    def edit(*args):
        write(*args)
        path.write_text(path.read_text().replace('"liver"', '"spleen"'))
    monkeypatch.setattr(plan_targets, "write_texts", edit)
    with pytest.raises(SystemExit):
        run("split", "--protocol", path)
    assert "changed during the conversion" in capsys.readouterr().err
    assert "spleen" in path.read_text() and record.read_bytes() == before


def test_an_edit_after_the_split_does_not_inherit_the_record(data, run, monkeypatch):
    path = protocol_path(data)
    replace = Path.replace

    def edit(source, target):
        replace(source, target)
        if target == path:  # Only the seed changes. No reviewed list repeats it.
            path.write_text(path.read_text().replace('"liver"', '"spleen"', 1))
    monkeypatch.setattr(Path, "replace", edit)
    run("split", "--protocol", path)
    assert "spleen" in path.read_text()
    assert plan(data)[1]["evidence_verification"]["status"] == "stale"


@pytest.mark.skipif(os.name == "nt", reason="Windows has no file modes")
def test_quotation_files_are_readable_by_their_owner_only(data, run):
    path = protocol_path(data)
    private, ordinary = data / "quotes" / path.name, data / "ordinary"
    ordinary.touch()
    for write in (lambda: verify(run, data), lambda: run("split", "--protocol", path)):
        private.unlink()
        write()
        assert private.stat().st_mode & 0o777 == 0o600
        for public in (path, Path(f"{path}.verification.json")):
            assert public.stat().st_mode == ordinary.stat().st_mode


@pytest.mark.parametrize("name", CASES)
def test_plan_without_texts(data, run, name):
    spec, expected = plan(data, name)
    assert expected["evidence_verification"]["status"] == "verified"
    run("split")
    digest = read_json(f"{protocol_path(data, name)}.verification.json")["protocol_sha256"]

    def same(record):
        evidence = {k: v for k, v in record["evidence_verification"].items() if k != "notice"}
        return dict(record, spec_sha256=None, evidence_verification=dict(evidence, protocol_sha256=digest))

    full, record = plan(data, name)
    assert same(record) == same(expected) and full == spec
    shutil.rmtree(data / "quotes")
    short, record = plan(data, name)
    assert record["evidence_verification"]["notice"] == NOTICE
    assert record["evidence_verification"]["status"] == "verified"
    assert same(record) == same(without_quotations(expected)) and short == without_quotations(spec)
    assert "sha256:" not in json.dumps([short, record])
    check_schema(record, "target-plan")
    assert NOTICE in explain(record)


def test_mixed_protocol_keeps_its_inline_quotations(data, run):
    inline = read_json(protocol_path(data))
    run("split")
    shutil.rmtree(data / "quotes")
    mixed = dict(read_json(protocol_path(data)), volumes=inline["volumes"])
    rewrite(protocol_path(data), mixed)
    _, record = plan(data)
    assert record["volumes"][0]["rule_refs"][0]["quote"]
    assert record["evidence_verification"]["status"] == "stale"
    assert record["evidence_verification"]["notice"] == "The quotations are not stored on this server."


def test_changed_protocol_is_stale_without_texts(data, run):
    run("split")
    shutil.rmtree(data / "quotes")
    path = protocol_path(data)
    public = path.read_text()
    changed = json.loads(public)
    changed["title"] += " changed"
    rewrite(path, changed)
    status = plan(data)[1]["evidence_verification"]
    assert status["status"] == "stale" and "protocol file" in status["warning"]
    assert status["notice"] == "The quotations are not stored on this server."
    # One other letter in a quotation gives another fingerprint.
    changed = json.loads(public)
    changed["volumes"][0]["rule_refs"][0]["quote"] = fingerprint("Another sentence.")
    rewrite(path, changed)
    assert plan(data)[1]["evidence_verification"]["status"] == "stale"


@pytest.mark.parametrize("damage, message", [
    (lambda texts: texts.update({next(iter(texts)): "Another sentence."}), "does not match its fingerprint"),
    (lambda texts: texts.pop(next(iter(texts))), "missing"),
])
def test_damaged_quotation_file_is_named(data, run, capsys, damage, message):
    run("split")
    path = data / "quotes/synthetic-switch.json"
    texts = read_json(path)
    damage(texts)
    rewrite(path, texts)
    with pytest.raises(SystemExit):
        run("join", "--protocol", protocol_path(data))
    error = capsys.readouterr().err
    assert str(path) in error and message in error
    path.write_text("[]")
    with pytest.raises(QuotationError, match=re.escape(str(path))):
        read_protocol(protocol_path(data))
    with pytest.raises(target_planning.RegistryError, match=re.escape(str(path))):
        target_planning.protocols(data)


def test_quotation_directory_setting(data, run, tmp_path, monkeypatch):
    monkeypatch.setenv("GUIDELINE_QUOTES_DIR", str(tmp_path / "elsewhere"))
    shutil.rmtree(data / "quotes")
    inline = read_json(protocol_path(data))
    run("split")
    assert not (data / "quotes").exists() and len(contents(tmp_path / "elsewhere")) == 3
    assert read_protocol(protocol_path(data)) == inline
    monkeypatch.delenv("GUIDELINE_QUOTES_DIR")
    assert read_protocol(protocol_path(data)) == public_form(inline)


def test_verify_writes_the_public_record_and_needs_the_texts(data, run, capsys):
    path = protocol_path(data)
    record = Path(f"{path}.verification.json")
    assert not inline_texts(read_json(record))
    run("split")
    before = contents(data)
    assert "Expand by 1 mm or 2 mm" in verify(run, data)
    assert contents(data) == before
    shutil.rmtree(data / "quotes")
    with pytest.raises(SystemExit):
        verify(run, data)
    assert "GUIDELINE_QUOTES_DIR" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        run("join")
    assert str(data / "quotes") in capsys.readouterr().err
    assert "verified" in run("validate", "--protocol", path, "--today", "2005-04-02")


def test_list_shows_no_fingerprint(data, run):
    rewrite(protocol_path(data, "synthetic-pattern"), conflict_protocol())
    vocabulary = read_json(data / "facts.json")
    del vocabulary["colour"]
    rewrite(data / "facts.json", vocabulary)
    run("split")
    assert '"quote"' in run("list")
    shutil.rmtree(data / "quotes")
    listing = run("list")
    assert '"rule_id"' in listing and "sha256:" not in listing


def test_portal_with_and_without_texts(api, portal, data, run):
    client, base = api
    portal.targets.data = data
    portal.targets.show_quotes = True
    run("split")
    routes = [("get", "/api/v1/guidelines/protocols"), ("post", base + "/plan")]
    full = [client.request(method, url, json=CASE) for method, url in routes]
    assert all(r.status_code == 200 and '"quote"' in r.text and "sha256:" not in r.text for r in full)
    shutil.rmtree(data / "quotes")  # The catalogue follows without a restart.
    short = [client.request(method, url, json=CASE) for method, url in routes]
    assert not any('"quote"' in r.text or '"clauses"' in r.text or "sha256:" in r.text for r in short)
    assert short[0].json()[1]["evidence_verification"]["notice"] == NOTICE
    assert short[1].json()["evidence_verification"]["notice"] == NOTICE
    record = wait(client, submit(client, base))
    assert record["state"] == "complete"
    assert record["counts"] == dict(complete=2, partial=1, not_constructed=0, manual_only=1)
    assert record["verification_status"] == "verified"
    package = zipfile.ZipFile(io.BytesIO(client.get(f"{base}/{record['id']}/download").content))
    stored = json.loads(package.read("target_plan.json"))
    assert stored["evidence_verification"]["notice"] == NOTICE and "sha256:" not in json.dumps(stored)
