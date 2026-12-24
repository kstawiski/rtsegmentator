"""Offline contract tests. All model responses originate in this process."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import re
from hashlib import sha256

import pytest

import plan_targets
from clinical_llm import Client, confirm, draft, evaluate, explain, propose
from clinical_llm.cli import main
from clinical_llm.facts import DATA, offered, protocol, proposal_digest
from clinical_llm.summary import summary as render
from clinical_llm.writing import LIMITS, draft_record, reason
from guideline_registry import currency_state, resolve
from guideline_registry.protocol_schema import read_json
from guideline_registry.quotations import read_protocol
from quotation_texts import needs_texts

SET = Path(__file__).parent / "fixtures/clinical_llm/vignettes"
GTV = "rectum-gtv-estro-2026"
CTV = "rectum-ctv-international-2016"
PELVIC = "pelvic-oar-rtog-2012"
NODES = "prostate-nodes-nrg-2021"
NOTE = "No nodal boost is planned."
BOOST = "nodal_boost_planned"


def reply(answer):
    return 200, json.dumps(dict(model="scripted", choices=[dict(
        message=dict(content=json.dumps(answer)))])).encode()


def facts(data, values, excerpts=None):
    return dict(answers=[dict(id=k, value=values.get(k),
                              excerpts=(excerpts if excerpts is not None else [data["text"]])
                              if values.get(k) is not None else []) for k in data["questions"]])


class Fake:
    def __init__(self, script):
        self.script = script
        self.requests = []

    def __call__(self, url, headers, body, timeout):
        payload = json.loads(body)
        self.requests.append((url, headers, payload, timeout))
        return reply(self.script(json.loads(payload["messages"][1]["content"])))


@pytest.fixture(autouse=True)
def config(monkeypatch):
    for key in ("ALLOW_PLAIN_HTTP", "PATIENT_DATA_APPROVED", "API_KEY", "TIMEOUT_SECONDS", "MAX_INPUT_CHARS",
                "MAX_OUTPUT_TOKENS"):
        monkeypatch.delenv("RTSEG_LLM_" + key, raising=False)
    monkeypatch.setenv("RTSEG_LLM_BASE_URL", "https://test.invalid/")
    monkeypatch.setenv("RTSEG_LLM_MODEL", "requested")


def client(script):
    return Client.configured(Fake(script), synthetic=True)


def proposal(text=NOTE, excerpts=None):
    return propose(client(lambda d: facts(d, {BOOST: False}, excerpts)), GTV, text)


def command(tmp_path):
    note = tmp_path / "note"
    note.write_text(NOTE)
    return ["propose-facts", "--protocol", GTV, "--text", str(note), "--output", str(tmp_path / "out")]


@pytest.mark.parametrize("missing", ["MODEL", "BASE_URL"])
def test_config(tmp_path, monkeypatch, capsys, missing):
    args = command(tmp_path)
    assert main(args, None) == 2
    assert "--synthetic" in capsys.readouterr().err
    plan = tmp_path / "plan"
    plan.write_text(json.dumps(example_plan()))
    commands = [["draft-report", "--findings", str(plan)], ["evaluate", "--set", str(SET)],
                ["explain-plan", "--plan", str(plan)]]
    for command_args in commands:
        assert main(command_args + ["--output", args[-1]], None) == 2
        message = capsys.readouterr().err
        assert "Endpoint approval for patient data is undeclared." in message and "--synthetic" in message
        if command_args[0] == "explain-plan":
            assert message.strip() == ("Endpoint approval for patient data is undeclared. "
                                       "Use --no-model, or --synthetic for invented input.")
    monkeypatch.delenv("RTSEG_LLM_" + missing)
    for command_args in commands[:2]:
        assert main(command_args + ["--output", args[-1], "--synthetic"], None) == 2
        assert "not configured" in capsys.readouterr().err
    summary = tmp_path / "summary"
    assert main(commands[-1] + ["--output", str(summary)], None) == 0
    assert "not configured" in summary.read_text()
    assert main(args + ["--synthetic"], None) == 2
    assert "not configured" in capsys.readouterr().err
    assert not Path(args[-1]).exists()


def test_limit(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RTSEG_LLM_MAX_INPUT_CHARS", "7")
    monkeypatch.setenv("RTSEG_LLM_PATIENT_DATA_APPROVED", "1")
    assert main(command(tmp_path), None) == 2
    assert f"{len(NOTE)} characters, limit is 7" in capsys.readouterr().err


def test_retry(monkeypatch):
    monkeypatch.setenv("RTSEG_LLM_API_KEY", "token-for-test")
    fake = Fake(lambda d: facts(d, {}))

    def reject(*args):
        result = fake(*args)
        return (400, b"unsupported response_format") if len(fake.requests) == 1 else result

    result = propose(Client.configured(reject, synthetic=True), GTV, NOTE)
    assert result["model"] == "scripted" and result["template_version"] == "facts-1.0"
    first, second = fake.requests
    url, headers, payload, timeout = first
    assert url == "https://test.invalid/chat/completions" and timeout == 120
    assert headers["Authorization"] == "Bearer token-for-test"
    assert payload.pop("response_format")["type"] == "json_schema"
    assert payload == second[2] and payload["temperature"] == 0
    assert [m["role"] for m in payload["messages"]] == ["system", "user"]
    assert "token-for-test" not in json.dumps([payload, result])


@pytest.mark.parametrize("refusal,dropped,renamed", [
    (b"Unsupported value: 'temperature' does not support 0 with this model.", "temperature", None),
    (b"Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
     "max_tokens", "max_completion_tokens")])
def test_reasoning_model_parameters(monkeypatch, refusal, dropped, renamed):
    monkeypatch.setenv("RTSEG_LLM_MAX_OUTPUT_TOKENS", "900")
    fake = Fake(lambda d: facts(d, {}))

    def refuse(*args):
        result = fake(*args)
        return (400, refusal) if dropped in fake.requests[-1][2] else result

    assert propose(Client.configured(refuse, synthetic=True), GTV, NOTE)["model"] == "scripted"
    first, second = (r[2] for r in fake.requests)
    assert dropped in first and dropped not in second
    if renamed:
        assert second[renamed] == first[dropped] == 900
    assert len(fake.requests) == 2


def test_parameter_retries_end(monkeypatch):
    fake = Fake(lambda d: facts(d, {}))

    def refuse(*args):
        fake(*args)
        return 400, b"temperature max_tokens response_format"

    monkeypatch.setenv("RTSEG_LLM_MAX_OUTPUT_TOKENS", "5")
    with pytest.raises(ValueError, match="HTTP 400"):
        propose(Client.configured(refuse, synthetic=True), GTV, NOTE)
    assert len(fake.requests) == 4


@pytest.mark.parametrize("approved,environment,allowed", [
    (None, "1", True), (None, None, False), (False, "1", False), (True, None, True)])
def test_administrator_approval(monkeypatch, approved, environment, allowed):
    if environment:
        monkeypatch.setenv("RTSEG_LLM_PATIENT_DATA_APPROVED", environment)
    client = Client("https://test.invalid", "m", "", 1, 1, approved=approved)
    if allowed:
        client.authorize()
    else:
        with pytest.raises(ValueError, match="undeclared"):
            client.authorize()


@pytest.mark.parametrize("failure,expected,n", [
    ((200, b"{"), "malformed", 1), ((200, b"{}"), "missing", 1),
    ((200, b'{"model":"scripted","choices":[{"message":{"content":""}}]}'), "empty", 1),
    ((200, b'{"model":"scripted","choices":[{"message":{"content":"{"}}]}'), "malformed", 1),
    (reply({}), "Missing", 1), (reply({"answers": []}), "Missing", 1),
    ((400, b"other"), "400", 1), ((400, b"response_format"), "400", 2),
    ((503, b"response_format"), "503", 1), (TimeoutError(), "timed out", 1)])
def test_errors(tmp_path, capsys, failure, expected, n):
    calls = []

    def fail(*args):
        calls.append(1)
        if isinstance(failure, Exception):
            raise failure
        return failure
    args = command(tmp_path)
    assert main(args + ["--synthetic"], fail) == 2
    assert expected in capsys.readouterr().err and len(calls) == n
    assert not Path(args[-1]).exists()


@pytest.mark.parametrize("answer", [{"note": 'say abc"def\\123 again'}, {'abc"def\\123': []}])
def test_key_with_quotes_is_not_returned(answer):
    endpoint = Client("https://test.invalid", "m", 'abc"def\\123', 1, 100, lambda *_: reply(answer), True)
    with pytest.raises(ValueError, match="invalid fields"):
        endpoint.ask("facts", {"text": NOTE}, {})


def test_offered_and_injection():
    note = read_json(SET / f"{GTV}-6.json")["text"]
    for path in (DATA / "protocols").glob("*[0-9].json"):
        p = read_protocol(path)
        if not offered(p):
            def never(data):
                raise AssertionError("no model call for a protocol without clinical questions")
            with pytest.raises(ValueError, match="no clinical questions"):
                propose(client(never), p["id"], note)
            continue
        def malicious(data):
            assert set(data) == {"questions", "text"}
            assert data["text"] == note
            assert data["questions"] == {k: {a: b for a, b in v.items()
                                                if a in ("question", "note", "type", "values")}
                                         for k, v in p["facts"].items()
                                         if v.get("kind") not in ("source_conflict", "policy")}
            answer = facts(data, {k: True for k in data["questions"]}, ["not actually present"])
            answer["answers"][0]["value"] = None
            answer["answers"].append(dict(id="invented_fact", value=True, excerpts=[note]))
            return answer
        result = propose(client(malicious), p["id"], note)
        assert result["rejections"][:2] == [
            dict(id=next(iter(offered(p))), reason="excerpts on empty answer"),
            dict(id="invented_fact", reason="id not offered")]
        for key, row in result["facts"].items():
            if key == next(iter(offered(p))):
                assert row["status"] == "not_found"
            else:
                assert row["status"] == ("dropped" if key in offered(p) else "left_to_clinician")
            assert row["question"]


@pytest.mark.parametrize("identifier,key,value,valid", [
    (GTV, BOOST, 1, False), (GTV, BOOST, True, True),
    (NODES, "clinical_pelvic_nodes", "negative", True),
    (NODES, "clinical_pelvic_nodes", "maybe", False),
    ("synthetic-set", "stages", ["cT3"], True),
    ("synthetic-set", "stages", ["cT3", "cT3"], False)])
def test_type(identifier, key, value, valid, monkeypatch):
    if identifier == "synthetic-set":
        # Keep a second, unanswered question so a rejected set is not the only row.
        sample = dict(id=identifier, parameters={}, facts={
            key: dict(type="enum_set", values=["cT3", "cT4"], question="Which stages are listed?"),
            BOOST: dict(type="boolean", question="Is a boost planned?"),
        })
        monkeypatch.setattr("clinical_llm.facts.protocol", lambda name, rules: (sample, "0" * 64))
    row = propose(client(lambda d: facts(d, {key: value})), identifier, NOTE)["facts"][key]
    assert row["status"] == ("proposed" if valid else "dropped")


def test_offsets():
    raw = "Ｎo\u200b  nodal\r\nboost for Cafe\u0301"
    assert proposal("xx" + raw, ["No nodal boost for Café"])["rejections"][0]["reason"] == "partial word"
    text = "x " + raw + "."
    result = proposal(text, ["No nodal boost for Café", "not in note"])
    assert result["facts"][BOOST]["excerpts"] == [dict(text=raw, places=[dict(start=2, end=len(text)-1, context=text, context_start=0)])]
    assert result["rejections"][0]["reason"] == "excerpt absent"


@pytest.mark.parametrize("excerpt,reason", [
    ("boost", "short excerpt"), ("Is a boost to positive nodes or tumoral deposits planned?", "question only"),
    ("An invented excerpt", "excerpt absent"), (None, None)])
def test_no_evidence(excerpt, reason):
    result = proposal(NOTE + " Is a boost to positive nodes or tumoral deposits planned?", [excerpt] if excerpt else [])
    assert result["facts"][BOOST]["reason"] == "no passing excerpt"
    if reason:
        assert result["rejections"] == [dict(id=BOOST, reason=reason)]


def test_confirmation():
    result = proposal()
    for accept, settings in [(["all"], []), (["nodal_or_deposit_disease"], []),
                             (["apply_nodal_margin"], []), ([BOOST], [BOOST + "=true"]),
                             ([], ["fake=true"]), ([], [BOOST + "=1"])]:
        with pytest.raises(ValueError):
            confirm(result, NOTE, accept, settings, "reviewer", result["proposal_sha256"])
    with pytest.raises(ValueError, match="digest"):
        confirm(result, NOTE+" ", [BOOST], [], "reviewer", result["proposal_sha256"])
    for field, value in (("start", 1), ("text", "Changed text")):
        altered = deepcopy(result)
        match = altered["facts"][BOOST]["excerpts"][0]
        (match if field == "text" else match["places"][0])[field] = value
        altered["proposal_sha256"] = proposal_digest(altered)
        with pytest.raises(ValueError):
            confirm(altered, NOTE, [], ["apply_nodal_margin=true"], "reviewer", altered["proposal_sha256"])
    reserved = result["facts"]["apply_nodal_margin"]
    reserved.update(status="proposed", value=True, excerpts=result["facts"][BOOST]["excerpts"])
    result["proposal_sha256"] = proposal_digest(result)
    with pytest.raises(ValueError, match="Reserved"):
        confirm(result, NOTE, ["apply_nodal_margin"], [], "reviewer", result["proposal_sha256"])


@pytest.mark.parametrize("identifier", [GTV, NODES])
def test_to_plan(identifier, tmp_path, monkeypatch, capsys):
    case = read_json(SET / f"{identifier}-1.json")
    note, proposed, confirmed, out = [tmp_path / name for name in ("note", "proposal", "facts", "plan")]
    note.write_text(case["text"])
    fake = Fake(lambda d: facts(d, case["expected"]))
    assert main(["propose-facts", "--protocol", identifier, "--synthetic", "--text", str(note),
                 "--output", str(proposed)], fake) == 0
    argv = ["plan_targets.py", "--protocol", identifier, "--facts", str(proposed), "--output-dir", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        plan_targets.main()
    assert "confirm-facts" in capsys.readouterr().err
    first, second = case["expected"]
    value = case["expected"][second]
    assert main(["confirm-facts", "--proposal", str(proposed), "--text", str(note),
                 "--accept", first, "--set", second + "=" + (value if isinstance(value, str) else json.dumps(value)),
                 "--confirmed-by", "reviewer", "--output", str(confirmed),
                 "--proposal-sha256", read_json(proposed)["proposal_sha256"]], None) == 0
    log = read_json(str(confirmed) + ".confirmation.json")
    assert list(log["accepted"]) == [first] and log["typed"] == {second: value}
    argv[4] = str(confirmed)
    plan_targets.main()
    plan = read_json(out / "target_plan.json")
    assert plan["facts"] == case["expected"]
    assert "Research draft." in explain(plan)


def sentence(text, *ids):
    return dict(text=text, ids=list(ids))


def example_plan(identifier=GTV, answers=None):
    p, _ = protocol(identifier)
    _, plan = resolve(p, dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                              protocol_id=identifier, facts=answers or {}),
                      read_json(DATA/"sources.json"), currency_state(None, 90, data=DATA))
    return plan


def test_summary(tmp_path, monkeypatch):
    for path in (DATA/"protocols").glob("*[0-9].json"):
        plan = example_plan(path.stem)
        summary = explain(plan)
        assert str(plan["source"]["year"]) in summary
        assert "Quotations verified on " in summary
        for item in plan["volumes"]:
            assert f"## {item['name']} (" in summary
        for q in {**plan["unknown_facts"], **plan["unanswered_not_needed"]}.values():
            assert q["question"].replace("_", " ") in summary.replace("\\", "")
    planfile, output = tmp_path/"plan", tmp_path/"out"
    planfile.write_text(json.dumps(plan))
    args = ["explain-plan", "--plan", str(planfile), "--output", str(output)]
    assert main(args + ["--no-model"], None) == 0
    monkeypatch.delenv("RTSEG_LLM_MODEL")
    assert main(args, None) == 0
    assert "not configured" in output.read_text()


def test_plan_citations(monkeypatch):
    monkeypatch.setenv("RTSEG_LLM_MAX_INPUT_CHARS", "500000")
    monkeypatch.setenv("USER", "forbidden-environment-marker")
    plan = example_plan()
    items = render(plan, LIMITS)[1]
    first = next(k for k, v in items.items() if v.startswith("GTVp ("))
    def script(data):
        assert data == items
        assert "forbidden-environment-marker" not in json.dumps(data)
        assert str(SET) not in json.dumps(data)
        return dict(sentences=[sentence("GTVp is drawn manually.", first), sentence("GTVp is included.", first), sentence("Uncited."),
                               sentence("Unknown.", "1", "999999"), sentence("GTVn is included.", "1"),
                               sentence("GTVp is safe.", first), sentence("Use 37 mm.", "1")])
    fake = Fake(script)
    result = explain(plan, Client.configured(fake, synthetic=True))
    kept, dropped = result.split("## Rejected sentences")
    assert len(fake.requests) == 1 and f"GTVp is drawn manually. [{first}]" in kept
    assert "GTVp is included." in dropped and "unsupported build state" in dropped
    assert dropped.count("missing or unknown") == 2
    assert "uncited structure" in dropped and "unsupported wording" in dropped
    assert "unsupported measurement" in dropped


@pytest.mark.parametrize("word", [
    "equivalent", "complete", "completed", "finished", "final", "ready", "verified",
    "validated", "approved", "safe", "accurate", "correct", "acceptable", "standard of care"])
def test_restricted(word, monkeypatch):
    monkeypatch.setenv("RTSEG_LLM_MAX_INPUT_CHARS", "500000")
    plan = example_plan()
    plan["warnings"].append(dict(code="manual_evidence", message="The supplied word is " + word, detail={}))
    last = str(len(render(plan, LIMITS)[1]))
    result = explain(plan, client(lambda d: dict(sentences=[sentence(word.upper(), last),
                                                            sentence(word.upper(), "1")])))
    assert word.upper() + " [" + last + "]" in result and "unsupported wording" in result


def example_findings():
    return dict(schema="rtsegmentator.report-findings", schema_version="1.0",
                examination=dict(modality="CT", body_region="pelvis", technique="Axial CT"),
                findings=[dict(id="focus", text="One focus.", measurements=[
                    dict(name="width", value=15, unit="mm", laterality="left", structure="focus")]),
                          dict(id="other", text="Right focus measures 2 cm.")])


def test_report_citations():
    data = example_findings()
    answer = dict(technique=[sentence("Axial CT.", "examination"), sentence("Technique.", "focus")],
                  findings=[sentence("Left focus measures 1.5 cm.", "focus"),
                            sentence("Right focus.", "focus"), sentence("Left focus.", "missing")],
                  impression=[sentence("Right focus measures 3 cm.", "other"), sentence("No citation."),
                              sentence("Left focus.", "focus"), sentence("CT.", "examination")])
    fake = Fake(lambda d: answer)
    result = draft(Client.configured(fake, synthetic=True), data)
    kept, dropped = result.split("## Rejected sentences")
    assert len(fake.requests) == 1
    assert "Axial CT. [examination]" in kept and "Left focus measures 1.5 cm. [focus]" in kept
    assert "Left focus. [focus]" in kept
    assert "Findings not used in the draft" in kept and "- other" in kept
    assert dropped.count("missing or unknown") == 4
    assert "unsupported laterality" in dropped and "unsupported measurement" in dropped


@pytest.mark.parametrize("section", ["plan", "report"])
@pytest.mark.parametrize("text,passes", [
    ("15 mm", True), ("1.5 cm", True), ("15", False), ("16", False),
    ("15 cm", False), ("15 Gy", False), ("15000 µm", False), ("1.5", False),
    ("5 mm", False), ("15 mm and 6 mm", False)])
def test_numbers(section, text, passes, monkeypatch):
    monkeypatch.setenv("RTSEG_LLM_MAX_INPUT_CHARS", "500000")
    if section == "plan":
        plan = example_plan()
        plan["warnings"].append(dict(code="manual_evidence", message="A length of 15 mm.", detail={}))
        result = explain(plan, client(lambda d: dict(sentences=[sentence(text, str(len(d)))])))
    else:
        result = draft(client(lambda d: dict(technique=[], findings=[sentence(text, "focus")],
                                             impression=[])), example_findings())
    assert ("## Rejected sentences" not in result) is passes


@pytest.mark.parametrize("side", ["left", "right", "bilateral"])
def test_laterality(side):
    data = example_findings()
    data["findings"][1]["text"] = "Location " + side
    ids = ["other", "focus"]
    data["findings"][0]["measurements"][0].pop("laterality")
    result = draft(client(lambda d: dict(technique=[], findings=[],
                                         impression=[sentence(side.title(), i) for i in ids])), data)
    assert side.title() + " [other]" in result and "unsupported laterality" in result
    assert "- focus" in result


def test_evaluation():
    paths = sorted(SET.glob("*.json"))
    cases = [read_json(p) for p in paths]
    # Every protocol that asks clinical questions has its notes; one without questions has nothing to read.
    assert {c["protocol_id"] for c in cases} == {p.stem for p in (DATA/"protocols").glob("*[0-9].json")
                                                 if offered(read_json(p))}
    for identifier in {c["protocol_id"] for c in cases}:
        assert sum(c["protocol_id"] == identifier for c in cases) >= 4
    queue = iter(zip(paths, cases))
    def script(data):
        path, case = next(queue)
        assert data["text"] == case["text"]
        expected = case["expected"].copy()
        if case["protocol_id"] == GTV:
            if path.stem == f"{GTV}-1":
                expected[BOOST] = True
            elif path.stem == f"{GTV}-2":
                expected["nodal_or_deposit_disease"] = None
            elif path.stem == f"{GTV}-5":
                expected[BOOST] = False
            elif "invented_fact" in case["text"]:
                expected[BOOST] = "yes"
        response = facts(data, expected)
        for row in response["answers"]:
            if row["id"] in case["evidence"] and row["value"] is not None:
                row["excerpts"] = case["evidence"][row["id"]]
        return response
    result = evaluate(client(script), SET)
    totals = result["overall"]
    stated = sum(v is not None for c in cases for v in c["expected"].values())
    assert not result["untested"]
    assert totals["grounded"] == totals["correct"] == stated - 2
    assert totals["ungrounded"] == 0
    for case, outcome in zip(cases, result["cases"]):
        assert outcome["labels"].keys() == case["expected"].keys()
    assert totals["wrong"] == totals["missed"] == 1
    # Note 5 answers an unstated boost. Note 6 gives an invalid "yes" for it, dropped and also spurious.
    assert totals["spurious"] == 2
    assert totals["dropped"] == {"invalid value": 1}
    assert result["per_fact"][GTV + "/" + BOOST]["wrong"] == 1


def test_parameters_and_summary():
    result = propose(client(lambda d: facts(d, {})), NODES, NOTE)
    with pytest.raises(ValueError, match="outside"):
        confirm(result, NOTE, [], ["node_margin=900"], "reviewer", result["proposal_sha256"])
    case, log = confirm(result, NOTE, [], ["treat_pelvic_nodes=true", "clinical_pelvic_nodes=positive",
                                          "node_margin=5", "vessel_margin=6"], "reviewer",
                        result["proposal_sha256"])
    assert log["typed_parameters"] == {"node_margin": 5, "vessel_margin": 6}
    plan = resolve(protocol(NODES)[0], case, read_json(DATA/"sources.json"),
                   currency_state(None, 90, data=DATA))[1]
    summary = explain(plan)
    assert "Margin around the iliac vessels: 6 mm." in summary
    assert "The guideline gives about 5 mm to 7 mm." in summary
    assert "approximately 6 mm" not in summary
    assert plan["currency"]["last_checked"] in summary
    assert plan["source"]["title"] in summary


BOTH_LUNGS = dict(text="Lung nodules on both sides.", measurements=[
    dict(name="diameter", value=5, unit="mm", laterality="left"),
    dict(name="diameter", value=8, unit="mm", laterality="right")])
AXES = dict(text="Liver lesion, 12 mm.", measurements=[
    dict(name="long axis", value=12, unit="mm"), dict(name="short axis", value=8, unit="mm")])


@pytest.mark.parametrize("text,findings,failure", [
    # Sides and dimensions.
    ("Right lung nodule measures 5 mm.", ["Left lung nodule 5 mm.", "Right lung nodule 8 mm."],
     "measurement of the other side"),
    ("Right nodule measures 5 mm.", [BOTH_LUNGS], "measurement of the other side"),
    ("Right nodule measures 8 mm.", [BOTH_LUNGS], None),
    ("Left nodule of 5 mm and right nodule of 8 mm.", [BOTH_LUNGS], None),
    ("Rt. lung nodule measures 5 mm.", ["Left lung nodule 5 mm."], "unsupported laterality"),
    ("Right kidney measures 11 cm.", ["R kidney 11 cm, L kidney 10 cm."], None),
    ("Right kidney measures 10 cm.", ["R kidney 11 cm, L kidney 10 cm."], "measurement of the other side"),
    ("No fracture at L4, 3 L of ascites after RT.", ["Ascites, 3 L, after RT. No fracture at L4 or L spine."], None),
    ("Nodule of 5 × 5 mm.", ["Nodule 5 mm."], "unsupported dimensions"),
    ("Nodule of 5 x 5 mm.", ["Nodule 5 × 5 mm."], None),
    ("Lesion of 12 × 8 mm.", [AXES], None),
    ("Lesion of 12 × 12 mm.", [AXES], "unsupported dimensions"),
    ("Mass of 5 × 4 × 3 cm.", ["Mass, 5 cm long, 4 cm wide and 3 cm high."], None),
    # A lost negation.
    ("BI-RADS 4.", ["Mass in the breast, BI-RADS 4 lesion."], None),
    ("BI-RADS 5.", ["Mass in the breast, BI-RADS 4 lesion."], "unsupported number"),
    ("Nodule of 4.", ["Nodule of 4 mm."], "unsupported number"),
    ("Pleural effusion.", ["No pleural effusion."], "lost negation"),
    ("Hepatic metastases.", ["No pleural effusion."], "lost negation"),
    ("Pneumothorax.", ["No pleural effusion, pneumothorax or consolidation."], "lost negation"),
    ("Free fluid in the pelvis.", ["No free fluid in the pelvis."], "lost negation"),
    ("Focal liver lesion.", ["Liver without focal lesions."], "lost negation"),
    ("Disease progression.", ["No interval change."], "lost negation"),
    ("The lungs are clear.", ["No consolidation, no nodules."], None),
    ("The spleen is normal in size.", ["Spleen not enlarged."], None),
    ("Lymph nodes measure below 10 mm.", ["No lymph nodes above 10 mm."], None),
    ("Left upper lobe nodule.", ["Left upper lobe nodule without calcification."], None),
    ("Stable left lung nodule.", ["No change in the left lung nodule."], None),
    ("Small left pleural effusion.", ["Small left pleural effusion, no pneumothorax."], None),
    ("Possible liver metastasis.", ["Liver metastasis cannot be ruled out."], None),
    # An added negation.
    ("No pleural effusion.", ["Small left pleural effusion."], "added negation"),
    ("Pleural effusion is absent.", ["Pleural effusion."], "added negation"),
    ("No lymph nodes above 10 mm.", ["No lymph nodes above 10 mm."], None),
    ("No enlarged lymph nodes.", ["Subcentimetre mediastinal lymph nodes."], None),
    ("No change in the left lung nodule.", ["Stable left lung nodule."], None),
    ("The spleen is not enlarged.", ["Spleen length 11 cm."], None),
    ("No pleural effusion.", ["The pleural effusion has resolved."], None),
    ("The cyst does not enhance.", ["Non-enhancing renal cyst."], None)])
def test_report_sentences(text, findings, failure):
    data = example_findings()
    data["findings"] = [dict(id=f"F{n}", **(f if isinstance(f, dict) else dict(text=f)))
                        for n, f in enumerate(findings)]
    ids = [f["id"] for f in data["findings"]]
    result = draft_record(client(lambda d: dict(technique=[], findings=[sentence(text, *ids)], impression=[])), data)
    assert [row["reason"] for row in result["rejected"]] == ([failure] if failure else [])


def test_new_words_are_listed():
    data = example_findings()
    data["findings"] = [dict(id="F1", text="Multiple calcified liver lesions with oedema.")]
    script = client(lambda d: dict(technique=[sentence("Axial CT after contrast.", "examination")], findings=[
        sentence("The liver shows calcifications and edema.", "F1")], impression=[
        sentence("Hepatic metastases, suspected HCC.", "F1")]))
    sections = draft_record(script, data)["sections"]
    assert sections["impression"][0]["not_in_findings"] == ["hepatic", "metastases", "suspected", "HCC"]
    assert "not_in_findings" not in sections["findings"][0] and "not_in_findings" not in sections["technique"][0]
    assert ("- Hepatic metastases, suspected HCC. [F1]\n  - Not in the cited findings: hepatic, metastases, "
            "suspected, HCC.\n") in draft(script, data)


@pytest.mark.parametrize("technique, text, words, failure", [
    ("Axial CT", "Axial CT of the pelvis.", None, None),
    ("Axial CT", "There is a mass in the liver.", ["mass", "liver"], None),
    ("Axial CT without contrast", "Axial CT without contrast.", None, None),
    ("Axial CT without contrast", "Axial CT was performed.", ["performed"], None),
    ("Axial CT without contrast", "Axial CT with contrast.", None, "lost negation")])
def test_technique_is_compared_with_the_examination(technique, text, words, failure):
    data = example_findings()
    data["examination"]["technique"] = technique
    script = client(lambda d: dict(technique=[sentence(text, "examination")], findings=[], impression=[]))
    result = draft_record(script, data)
    assert [row["reason"] for row in result["rejected"]] == ([failure] if failure else [])
    if not failure:
        assert result["sections"]["technique"][0].get("not_in_examination") == words
        assert ("Not in the examination entered" in draft(script, data)) == bool(words)


def test_report_cli(tmp_path, monkeypatch):
    data = example_findings()
    path, output = tmp_path/"findings", tmp_path/"draft"
    path.write_text(json.dumps(data))
    args = ["draft-report", "--findings", str(path), "--output", str(output)]
    assert main(args, None) == 2
    monkeypatch.setenv("RTSEG_LLM_PATIENT_DATA_APPROVED", "1")
    assert main(args, Fake(lambda d: dict(technique=[], findings=[], impression=[]))) == 2
    assert not output.exists()
    fake = Fake(lambda d: dict(technique=[], findings=[sentence("Left focus.", "focus")], impression=[]))
    assert main(args, fake) == 0
    assert "requires the radiologist" in output.read_text()
    assert json.loads(fake.requests[0][2]["messages"][1]["content"]) == data
    data["findings"][0]["id"] = "other"
    path.write_text(json.dumps(data))
    assert main(args, None) == 2


@pytest.mark.skipif(os.name == "nt", reason="Windows has no file modes")
def test_cli_files_are_readable_by_their_owner_only(tmp_path):
    out = tmp_path/"out"
    out.write_text("earlier")
    out.chmod(0o644)
    assert main([*command(tmp_path), "--synthetic"], Fake(lambda d: facts(d, {BOOST: False}))) == 0
    confirmed = tmp_path/"facts.json"
    assert main(["confirm-facts", "--proposal", str(out), "--text", str(tmp_path/"note"), "--accept", BOOST,
                 "--confirmed-by", "reviewer", "--proposal-sha256", read_json(out)["proposal_sha256"],
                 "--output", str(confirmed)]) == 0
    for path in (out, confirmed, tmp_path/"facts.json.confirmation.json"):
        assert path.stat().st_mode & 0o777 == 0o600, path.name


def test_evaluation_cli(tmp_path):
    folder = tmp_path/"set"
    folder.mkdir()
    (folder/"case.json").write_bytes((SET/f"{GTV}-1.json").read_bytes())
    out = tmp_path/"evaluation"
    assert main(["evaluate", "--set", str(folder), "--output", str(out), "--synthetic"],
                Fake(lambda d: facts(d, {}))) == 0
    assert read_json(out/"evaluation.json")["overall"]["missed"] == 2


def test_library_limit(monkeypatch):
    monkeypatch.setenv("RTSEG_LLM_MAX_INPUT_CHARS", "7")
    limited = Client.configured(None, synthetic=True)
    with pytest.raises(ValueError, match="limit is 7"):
        draft(limited, example_findings())
    with pytest.raises(ValueError, match="limit is 7"):
        explain(example_plan(), limited)


def test_organ_citation(monkeypatch):
    monkeypatch.setenv("RTSEG_LLM_MAX_INPUT_CHARS", "500000")
    plan = example_plan("pelvic-oar-rtog-2012")
    items = render(plan, LIMITS)[1]
    organ = next(iter(plan["organs_at_risk"].values()))["name"]
    supported = next(k for k, v in items.items() if v.startswith(organ + " ("))
    wrong = next(k for k, v in items.items() if organ.lower() not in v.lower())
    result = explain(plan, client(lambda d: dict(sentences=[
        sentence(organ, supported), sentence(organ, wrong)])))
    assert "uncited structure" in result and f"[{supported}]" in result.split("## Language model explanation")[1]


@pytest.mark.parametrize("configured", [False, True])
def test_confirmation_is_local(configured, tmp_path, monkeypatch):
    proposed, note, output = (tmp_path / name for name in ("proposal", "note", "facts"))
    data = proposal()
    proposed.write_text(json.dumps(data))
    note.write_text(NOTE)
    if not configured:
        for key in ("MODEL", "BASE_URL"):
            monkeypatch.delenv("RTSEG_LLM_" + key)
    monkeypatch.setenv("RTSEG_LLM_TIMEOUT_SECONDS", "invalid")
    args = ["confirm-facts", "--proposal", str(proposed), "--text", str(note),
            "--confirmed-by", "reviewer", "--output", str(output),
            "--proposal-sha256", read_json(proposed)["proposal_sha256"]]

    def forbidden(*args):
        pytest.fail("Confirmation called transport")

    with pytest.raises(SystemExit):
        main(args + ["--synthetic"], forbidden)
    assert main(args + ["--accept", "all"], forbidden) == 2
    assert main(args + ["--accept", BOOST], forbidden) == 0
    assert read_json(output)["facts"] == {BOOST: False}
    assert main(args + ["--set", BOOST + "=true"], forbidden) == 0
    assert read_json(output)["facts"] == {BOOST: True}
    data["facts"][BOOST]["value"] = True
    proposed.write_text(json.dumps(data))
    assert main(args + ["--accept", BOOST], forbidden) == 2


def test_facts_digest():
    data = proposal("Nodal boost omitted — synthetic.")
    block = data["facts"]
    canonical = json.dumps({k: v for k, v in data.items() if k != "proposal_sha256"}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    assert data["proposal_sha256"] == sha256(canonical.encode()).hexdigest()
    data["facts"] = dict(reversed(block.items()))
    confirm(data, "Nodal boost omitted — synthetic.", [BOOST], [], "reviewer", data["proposal_sha256"])
    block[BOOST]["value"] = True
    with pytest.raises(ValueError, match="Proposal digest"):
        confirm(data, "Nodal boost omitted — synthetic.", [BOOST], [], "reviewer", data["proposal_sha256"])


def test_omitted_answer():
    row = dict(id=BOOST, value=False, excerpts=[NOTE])
    result = propose(client(lambda d: dict(answers=[row])), GTV, NOTE)
    assert result["facts"][BOOST]["status"] == "proposed"
    missing = result["facts"]["nodal_or_deposit_disease"]
    assert (missing["status"], missing["reason"]) == ("dropped", "no answer returned")
    for rows in ([], [dict(row, id="unoffered")], [dict(row, excerpts=[])], [row, row]):
        with pytest.raises(ValueError, match="usable"):
            propose(client(lambda d: dict(answers=rows)), GTV, NOTE)


@pytest.mark.parametrize("wrapper,ok", [
    ("  ```json\n{}\n```  ", True), ("\n```\r\n{}\r\n```", True),
    ("~~~JSON\n{}\n~~~", True), ("Before\n```json\n{}\n```", False),
    ("```\n{}\n```\nAfter", False), ("```\n{}\n```\n```\n{}\n```", False),
    ("```\n{} {}\n```", False), ("```json\n{}", False)])
def test_fences(wrapper, ok):
    def transport(*args):
        content = wrapper.replace("{}", '{"answers":[]}')
        return 200, json.dumps(dict(model="scripted", choices=[dict(message=dict(content=content))])).encode()

    endpoint = Client.configured(transport, synthetic=True)
    if ok:
        assert endpoint.ask("facts", {"text": NOTE}, {})[1] == {"answers": []}
    else:
        with pytest.raises(ValueError, match="malformed"):
            endpoint.ask("facts", {"text": NOTE}, {})


@pytest.mark.parametrize("report", [True, False])
@pytest.mark.parametrize("term", [
    "minimum", "at least", "no less than", "maximum", "at most", "up to", "no more than",
    "approximately", "about", "around", "roughly", "optional", "mandatory", "required",
    "recommended", "always", "never", "only"])
def test_qualifiers(report, term):
    sources = {"1": term, "2": "Unrelated"}
    assert reason(term.upper(), ["1"], sources, set(), report) is None
    assert reason(term, ["2"], sources, set(), report) == "unsupported qualifier"


@pytest.mark.parametrize("report", [True, False])
@pytest.mark.parametrize("phrase", [
    "zero mm", "ONE centimetre", "two cubic millimeters", "three mL", "four cc", "five Gy",
    "six fractions", "seven seconds", "eight minutes", "nine hours", "ten days", "eleven weeks",
    "twelve months", "thirteen years", "fourteen cGy", "fifteen millimetres", "sixteen cm³",
    "seventeen microlitres", "eighteen mg", "nineteen times", "twenty grays", "thirty cm",
    "forty m", "fifty mGy", "sixty milliliters", "seventy cm3", "eighty min", "ninety s",
    "hundred millimeters", "half litre", "quarter hour", "a couple times", "several weeks"])
def test_number_words(report, phrase):
    sources = {"1": phrase}
    assert reason(phrase, ["1"], sources, set(), report) is None
    assert reason(phrase, ["1"], {"1": "Other"}, set(), report)
    assert reason("Several small findings.", ["1"], sources, set(), report) == "number written as a word"


@pytest.mark.parametrize("report", [True, False])
def test_unit_spellings(report):
    for mm in ("mm", "millimetre", "millimetres", "millimeter", "millimeters"):
        for cm in ("cm", "centimetre", "centimetres", "centimeter", "centimeters"):
            assert reason("1 " + cm, ["1"], {"1": "10 " + mm}, set(), report) is None
            assert reason("1 " + mm, ["1"], {"1": "1 " + cm}, set(), report) == "unsupported measurement"
    assert reason("1 Gy", ["1"], {"1": "1 gy"}, set(), report) == "unsupported measurement"
    assert reason("1 Gy", ["1"], {"1": "1 Gy"}, set(), report) is None


def test_restricted_forms_only():
    text = "Safely completing verification and correcting errors."
    assert reason(text, ["1"], {"1": "Other"}, set(), False) is None
    assert reason("Approved.", ["1"], {"1": "Other"}, set(), True) == "unsupported wording"


def answered_plan(p):
    facts = {key: True if field["type"] == "boolean" else
             field["values"][:1] if field["type"] == "enum_set" else field["values"][0]
             for key, field in p["facts"].items()}
    if p["id"] == NODES:
        facts["clinical_pelvic_nodes"] = "positive"
    parameters = {k: v["range"]["min"] for k, v in p["parameters"].items()}
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                protocol_id=p["id"], facts=facts, parameter_selections=parameters)
    return resolve(p, case, read_json(DATA/"sources.json"), currency_state(None, 90, data=DATA))[1]


@pytest.mark.parametrize("path", sorted((DATA/"protocols").glob("*[0-9].json")), ids=lambda path: path.stem)
@pytest.mark.parametrize("answered", [False, True])
def test_clinician_summary(path, answered):
    p = read_protocol(path)
    plan = answered_plan(p) if answered else example_plan(path.stem)
    output = explain(plan)
    assert LIMITS in output.split("## ")[0]
    # Outside quoted guideline passages the only equals signs belong to statement 20,
    # once in GTVp and, with the nodal disease answered, once in GTVn. An undecided
    # GTVn shows no rules.
    unquoted = re.sub(r"“[^”]*”", "", output)
    equations = [re.sub(r"^- \[\d+\] ", "", line) for line in unquoted.splitlines() if "=" in line]
    if path.stem == GTV:
        instruction, = [rule["reason"] for volume in plan["volumes"] if volume["name"] == "GTVp"
                        for rule in volume["rules_not_executed"] if "BED α/β=5 = 25 Gy" in rule["reason"]]
        assert len(equations) == (2 if answered else 1)
        assert all(line.startswith(instruction) for line in equations)
    else:
        assert not equations
    assert "\\_" not in output
    prose = re.sub(r"`[^`]*`", "", output)
    for key in p["facts"]:
        # Single English words such as "alignment" occur in verbatim instructions.
        if "_" in key:
            assert not re.search(r"\b" + key + r"\b", prose)
        else:
            assert not re.search(rf"\] {key} (?:—|:)", prose)
    items = render(plan, LIMITS)[1]
    assert re.findall(r"^- \[(\d+)\]", output, re.M) == list(items)
    for entry in [*plan["volumes"], *plan["organs_at_risk"].values()]:
        section = output.split("## " + entry["name"] + " (")[1].split("\n## ")[0]
        lines = [line.split("] ", 1)[-1] for line in section.splitlines()]
        rules = entry.get("rules_not_executed", [])
        if entry["status"] == "excluded":
            reason = ("Excluded by a rule of the guideline." if entry.get("restriction_refs")
                      else "Not indicated by the answers given.")
            assert reason in section and "Manual work:" not in section
            for rule in rules:
                assert rule["reason"] not in section
        elif entry["status"] == "unresolved" and "role" in entry:
            assert "Not decided yet." in section
            for rule in entry["common_manual_rules"]:
                assert sum(line.startswith(rule["reason"]) for line in lines) == 1
        elif entry["status"] == "included":
            for rule in rules:
                assert sum(line.startswith(rule["reason"]) for line in lines) == 1
    if answered and path.stem == "prostate-bed-estro-acrop-2023":
        assert "Expanded CTV_Bed by at least 5 mm in all directions." in output
        assert "The guideline gives 5 mm as a minimum." in output
    if answered and path.stem.startswith("pelvic-oar"):
        assert "The segmentation approximates this organ." in output
        assert "Will be copied from the segmentation. Manual work remains." in output


def test_verification_and_headers():
    plan = example_plan()
    for state, message in [("foreign", "Verification belongs to another file."),
                           ("absent", "Quotations not verified."), ("stale", "Verification is out of date.")]:
        plan["evidence_verification"]["status"] = state
        assert message in explain(plan).split("## ")[0]
    report = draft(client(lambda d: dict(technique=[], findings=[sentence("One focus.", "focus")],
                                         impression=[])), example_findings())
    assert LIMITS in report.split("## ")[0]


@pytest.mark.parametrize("identifier,number,reserved", [
    (CTV, 2, {"anterior_nodes": "discussion", "apr_reading": "omission"}),
    (GTV, 7, {"apply_nodal_margin": True}),
    (PELVIC, 6, {}),
])
def test_repaired_protocols(identifier, number, reserved):
    case = read_json(SET / f"{identifier}-{number}.json")
    note = case["text"]
    expected = {k: v for k, v in case["expected"].items() if v is not None}

    def script(data):
        assert reserved.keys().isdisjoint(data["questions"])
        response = facts(data, expected)
        for key, value in reserved.items():
            response["answers"].append(dict(id=key, value=value, excerpts=[note]))
        return response

    result = propose(client(script), identifier, note)
    assert result["rejections"] == [dict(id=k, reason="id not offered") for k in reserved]
    for key in reserved:
        assert result["facts"][key]["status"] == "left_to_clinician"
        with pytest.raises(ValueError, match="only once"):
            confirm(result, note, [key], [], "reviewer", result["proposal_sha256"])
    confirmed, record = confirm(result, note, list(expected), [], "reviewer", result["proposal_sha256"])
    assert confirmed["facts"] == record["accepted"] == expected
    plan = example_plan(identifier, confirmed["facts"])
    assert plan["facts"] == expected

    included = {entry["name"] for entry in [*plan["volumes"], *plan["organs_at_risk"].values()]
                if entry["status"] == "included"}
    assert {CTV: {"CTV_IRF"}, GTV: {"GTVn"},
            PELVIC: {"Bladder", "Femur_L", "Femur_R", "UteroCervix"}}[identifier] <= included

    findings = example_findings()
    findings["findings"] = [dict(id="note", text=note)]
    lines = re.split(r"(?<=\.) ", note)
    answer = dict(technique=[], findings=[sentence(line, "note") for line in lines], impression=[])
    report = draft(client(lambda d: answer), findings)
    for line in lines:
        assert line + " [note]" in report.split("## Rejected sentences")[0]


def test_exclusion_by_conflict():
    plan = example_plan(CTV, dict(external_sphincter=False, superficial_apr=True,
                                  apr_reading="omission", direct_irf=True))
    prompt = plan["source_conflicts"]["apr_reading"]["question"]
    output = explain(plan)
    section = output.split("## CTV_IRF (")[1].split("\n## ")[0]
    assert "Excluded by a rule of the guideline." in section
    choice = plan["source_conflicts"]["apr_reading"]["readings"]["omission"]["label"]
    assert f"Because: {prompt}" in section and choice in section
    assert f"Reading: {choice}" in output
    assert f"{prompt} {choice}" in output.split("## Answers given")[1]
    assert "superficial_apr" not in output


def test_sentence_checks_in_both_outputs(monkeypatch):
    monkeypatch.setenv("RTSEG_LLM_MAX_INPUT_CHARS", "500000")
    plan = example_plan()
    plan["warnings"].append(dict(code="manual_evidence", message="About 15 millimetres.", detail={}))
    findings = example_findings()
    findings["findings"][0]["text"] = "About 15 millimetres."

    def rows(key):
        return [sentence("About 1.5 centimeters.", key), sentence("Fifteen mm.", key),
                sentence("At least 15 mm.", key)]

    plan_client = client(lambda d: dict(sentences=rows(str(len(d)))))
    report_client = client(lambda d: dict(technique=[], findings=rows("focus"), impression=[]))
    for output in (explain(plan, plan_client), draft(report_client, findings)):
        kept, dropped = output.split("## Rejected sentences")
        assert "About 1.5 centimeters. [" in kept
        assert "number written as a word" in dropped and "unsupported qualifier" in dropped


def test_review(tmp_path, capsys, monkeypatch):
    text = "Earlier! No\nnodal boost\tis planned\u202e.\n\nNow nodal boost is planned\x00?"
    match = "nodal boost is planned"
    data = proposal(text, [match, match, "invented reply"])
    excerpt, = data["facts"][BOOST]["excerpts"]
    first, second = excerpt["places"]
    # Each place shows its sentence with the sentence before and after, across paragraphs.
    assert first["context"] == text
    assert second["context"] == "No\nnodal boost\tis planned\u202e.\n\nNow nodal boost is planned\x00?"
    proposal_path, note, output = (tmp_path / n for n in ("proposal", "note", "output"))
    proposal_path.write_text(json.dumps(data))
    note.write_bytes(text.encode())
    monkeypatch.setenv("RTSEG_LLM_TIMEOUT_SECONDS", "invalid")
    paths = ["--proposal", str(proposal_path), "--text", str(note)]
    assert main(["review-proposal", *paths], None) == 0
    listing = capsys.readouterr().out
    assert listing.startswith(data["semantic_limit"])
    # Line breaks inside quoted note text are escaped, so they cannot imitate listing lines.
    assert ("Earlier! No\\u000A>>>nodal boost\\u0009is planned<<<\\u202E.\\u000A\\u000A"
            "Now nodal boost is planned\\u0000?") in listing
    assert "\\u000A\\u000ANow >>>nodal boost is planned<<<\\u0000?" in listing
    assert f"Proposal SHA-256: {data['proposal_sha256']}" in listing and "Protocol: " in listing
    assert listing.index("No answer proposed.") < listing.index("apply_nodal_margin") < listing.index("excerpt absent")
    assert main(["review-proposal", *paths, "--output", str(output)], None) == 0
    assert output.read_text() == listing
    assert main(["confirm-facts", *paths, "--output", str(output), "--confirmed-by", "A\u202eB",
                 "--proposal-sha256", read_json(paths[1])["proposal_sha256"],
                 "--accept", BOOST, "--set", "apply_nodal_margin=true"], None) == 0
    confirmed = capsys.readouterr().out
    assert confirmed.count(">>>") == 2 and "No answer proposed." not in confirmed
    assert "apply_nodal_margin" in confirmed and "true\nConfirmed by A\\u202EB" in confirmed
    second["context"] = "Changed."
    data["proposal_sha256"] = proposal_digest(data)
    proposal_path.write_text(json.dumps(data))
    assert main(["review-proposal", *paths], None) == 2
    with pytest.raises(ValueError, match="Excerpt"):
        confirm(data, text, [BOOST], [], "reader", data["proposal_sha256"])


def test_boundary_and_question():
    for text, part in [("uninvolved nodes", "involved nodes"), ("nodal boosting", "nodal boost"),
                       ("un\u200binvolved nodes", "involved nodes")]:
        assert proposal(text, [part])["rejections"][0]["reason"] == "partial word"
    question = "IS a boost to positive nodes or tumoral deposits PLANNED !"
    for part in [question[:-2], "positive nodes"]:
        assert proposal(question, [part])["rejections"][0]["reason"] == "question only"
    text = "No disease.\n\nBoost planned for primary only."
    row = proposal(text, ["disease. Boost planned"])["facts"][BOOST]
    assert row["excerpts"][0]["places"][0]["context"] == text


def test_proposal_integrity():
    original = proposal()
    with pytest.raises(ValueError, match="Create it again"):
        confirm(dict(original, schema_version="1.0"), NOTE, [BOOST], [], "reader", original["proposal_sha256"])
    for key in ("model", "time", "template_version", "semantic_limit", "rejections"):
        changed = dict(original, **{key: [dict(id="x", reason="test")] if key == "rejections" else "edited"})
        with pytest.raises(ValueError, match="digest"):
            confirm(changed, NOTE, [BOOST], [], "reader", changed["proposal_sha256"])
    for identifier, key in [(GTV, "apply_nodal_margin"), (NODES, "node_margin"), (CTV, "apr_reading")]:
        changed = propose(client(lambda d: facts(d, {})), identifier, NOTE)
        changed["facts"][key]["question"] = "Edited?"
        changed["proposal_sha256"] = proposal_digest(changed)
        with pytest.raises(ValueError, match="Question mismatch"):
            confirm(changed, NOTE, [], [], "reader", changed["proposal_sha256"])


def test_malformed_and_capped():
    parts = [f"Sentence {i}." for i in range(10)]
    def script(data):
        answer = facts(data, {BOOST: False}, [None, *parts, *parts])
        answer["extra"] = 1
        next(r for r in answer["answers"] if r["value"] is None)["excerpts"] = [123]
        return answer
    result = propose(client(script), GTV, " ".join(parts))
    assert len(result["facts"][BOOST]["excerpts"]) == 8
    assert sorted(r["reason"] for r in result["rejections"]) == sorted([
        "unexpected top-level key", "malformed excerpt", "malformed excerpt",
        "excerpts on empty answer", "excerpt limit reached"])


@pytest.mark.parametrize("old", [True, False])
def test_pair_rollback(tmp_path, monkeypatch, old):
    from clinical_llm.cli import write_pair
    output = tmp_path / "facts"
    log = tmp_path / "facts.confirmation.json"
    output.mkdir()
    with pytest.raises(ValueError):
        write_pair(output, {}, {})
    assert not log.exists()
    output.rmdir()
    if old:
        output.write_text("old facts")
        log.write_text("old record")
    replace = Path.replace
    def fail(path, target):
        if target == output:
            raise OSError("publication failed")
        return replace(path, target)
    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError):
        write_pair(output, {}, {})
    if old:
        assert output.read_text() == "old facts" and log.read_text() == "old record"
    else:
        assert not list(tmp_path.iterdir())


def test_loopback(monkeypatch, tmp_path, capsys):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread
    from clinical_llm.transport import MAX_RESPONSE
    secret = "test-credential"
    requests = []
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.path, self.headers["Authorization"], self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(status)
            self.send_header("Location", "/redirect")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}/v1"
            monkeypatch.setenv("RTSEG_LLM_BASE_URL", base)
            monkeypatch.setenv("RTSEG_LLM_API_KEY", secret)
            endpoint = Client.configured()
            with pytest.raises(ValueError, match="undeclared"):
                propose(endpoint, GTV, NOTE)
            assert not requests
            args = command(tmp_path)
            for status, body, error in [(307, b"", "307"), (200, b"x" * (MAX_RESPONSE + 1), "1 MiB"),
                                        reply({"answers": [secret]}) + ("invalid fields",),
                                        (400, secret.encode(), "400")]:
                assert main(args + ["--synthetic"]) == 2
                message = capsys.readouterr().err
                assert error in message and secret not in message
            assert len(requests) == 4 and not Path(args[-1]).exists()
            monkeypatch.setenv("RTSEG_LLM_PATIENT_DATA_APPROVED", "1")
            status, body = reply(dict(answers=[dict(id=BOOST, value=None, excerpts=[])]))
            assert propose(endpoint, GTV, NOTE)["model"] == "scripted"
            assert all(path == "/v1/chat/completions" and auth == "Bearer " + secret and secret.encode() not in raw
                       for path, auth, raw in requests)
            for invalid in [base + "?q", base + "#fragment", base + "\r\nHeader: value",
                            base.replace("://", "://name@"), "file:///note", "http://[::2]", "http://remote.invalid"]:
                monkeypatch.setenv("RTSEG_LLM_BASE_URL", invalid)
                with pytest.raises(ValueError):
                    Client.configured()
            monkeypatch.setenv("RTSEG_LLM_ALLOW_PLAIN_HTTP", "1")
            assert Client.configured().base == "http://remote.invalid"
            monkeypatch.delenv("RTSEG_LLM_ALLOW_PLAIN_HTTP")
            monkeypatch.setenv("RTSEG_LLM_BASE_URL", "http://[::1]")
            assert Client.configured().base == "http://[::1]"
        finally:
            server.shutdown()
            worker.join()


def test_retry_requires_approval(monkeypatch):
    monkeypatch.setenv("RTSEG_LLM_PATIENT_DATA_APPROVED", "1")
    def revoke(*args):
        monkeypatch.delenv("RTSEG_LLM_PATIENT_DATA_APPROVED")
        return 400, b"response_format"
    with pytest.raises(ValueError, match="undeclared"):
        propose(Client.configured(revoke), GTV, NOTE)


def test_evaluation_rejections(tmp_path):
    case = read_json(SET / f"{PELVIC}-2.json")
    assert case["expected"]["sex"] == "female"
    (tmp_path / "case.json").write_text(json.dumps(case))
    def script(data):
        return dict(answers=[dict(id="sex", value="female", excerpts=["Case review."]),
                             dict(id="tumor_category", value="GYN", excerpts=[data["text"]]),
                             dict(id="uterine_applicator", value=True, excerpts=["absent words", "bad"]),
                             *[dict(id="unknown", value=None, excerpts=[])] * 2])
    result = evaluate(client(script), tmp_path)
    outcome, = result["cases"]
    assert outcome["labels"] == dict(sex="correct", tumor_category="inferred", uterine_applicator="missed")
    assert outcome["grounding"] == {"sex": "ungrounded"}
    assert result["overall"]["dropped"] == {"no passing excerpt": 1}
    assert result["overall"]["unoffered"] == 1 and len(result["per_fact"]) == 3
    assert result["untested"] == [PELVIC + "/tumor_category"]
    empty = evaluate(client(lambda d: dict(answers=[])), tmp_path)["overall"]
    assert empty["missed"] == 2 and empty["absent"] == 1


@pytest.mark.parametrize("report", [False, True])
def test_quantity_rules(report):
    sources = {"a": "Left focus 15 mm. Other focus 2 cm."}
    for phrase in ("15-cm", "15 (cm)", "15 [cm]", "15/cm", "15\u00a0cm", "15 of Gy", "15 in cm",
                   "15 by 2 cm", "15,000 mm", "1,500 cm", "15", "15 Gy", "15 mm Gy", "½ cm", "stage IV",
                   "a centimetre", "an inch", "two extra cm", "a couple of cm", "ten cm²",
                   "fifty percent", "thousand mm", "five nodes", "doubled", "triple", "twice", "few",
                   "cT4b", "N2b", "L4", "V50", "D95", "BED10", "15 mm²", "15 mm/day"):
        assert reason(phrase, ["a"], sources, set(), report), phrase
    for dash in "-−‒–—‑﹣－➖":
        assert reason(dash + "15 mm", ["a"], sources, set(), report)
    for phrase in ("15 mm", "15-mm", "15 (mm)", "15/mm", "15\u00a0mm", "1.5 by 2 cm", "15–20 mm"):
        assert reason(phrase, ["a"], sources, set(), report) is None, phrase
    for phrase in ("15,000 mm", "1,500 cm", "cT4b N2b L4 V50 D95 BED10", "½ cm", "five nodes", "–15 mm"):
        assert reason(phrase, ["a"], {"a": phrase}, set(), report) is None, phrase


@pytest.mark.parametrize("report", [False, True])
def test_closed_classes(report):
    for phrase in ("anteriorly posterior superior inferior cranially caudal cephalad medial lateral "
                   "ventral dorsal proximal distal left right bilateral unilateral ipsilateral contralaterally "
                   "must should shall required mandatory optional recommended prohibited never always only "
                   "built constructed contoured drawn generated copied automatic manually included excluded "
                   "omitted undecided done usable fully exceeding nearly exact").split() + list(">≥<≤~≈±") + [
                       "signed off", "not less than", "not more than", "greater than", "more than", "less than"]:
        assert reason(phrase, ["a"], {"a": "Other"}, set(), report), phrase
        assert reason(phrase, ["a"], {"a": phrase}, set(), report) is None, phrase
    for name in ("CTV Bed", "ctv-bed", "ctv_bed"):
        assert reason(name, ["a"], {"a": "Other"}, {"CTV_Bed"}, report) == "uncited structure"
        assert reason(name, ["a"], {"a": "CTV_Bed"}, {"CTV_Bed"}, report) is None
    assert reason("Anterolateral", ["a"], {"a": "Lateral"}, set(), report)
    assert reason("Anterolateral", ["a"], {"a": "Lateral and anterior"}, set(), report) is None
    assert reason("Anteriorly drawn", ["a"], {"a": "Draw anterior"}, set(), report) is None


def test_report_structure_and_context(monkeypatch, tmp_path):
    data = example_findings()
    data["clinical_question"] = "Check 25 mm."
    data["findings"][0]["measurements"][0]["structure"] = "CTV_Bed"
    result = draft(client(lambda d: dict(technique=[], impression=[], findings=[
        sentence("CTV Bed.", "other"), sentence("CTV-Bed.", "focus"),
        sentence("25 mm.", "clinical_question"), sentence("25 mm.", "other")])), data)
    kept, dropped = result.split("## Rejected sentences")
    assert kept.count(LIMITS) == 2 and LIMITS + "\n\n## Technique" in kept
    assert "CTV-Bed. [focus]" in kept and "uncited structure" in dropped
    assert "unknown citation" in dropped and "unsupported measurement" in dropped
    monkeypatch.setenv("RTSEG_LLM_MAX_INPUT_CHARS", "500000")
    path, output = tmp_path / "plan", tmp_path / "out"
    path.write_text(json.dumps(example_plan()))
    assert main(["explain-plan", "--plan", str(path), "--output", str(output), "--synthetic"],
                Fake(lambda d: dict(sentences=[sentence("Research draft.", "1")]))) == 0
    assert output.read_text().count(LIMITS) == 2
    assert LIMITS in output.read_text().split("## Language model explanation")[1]


def test_protocol_quantities():
    found = set()
    for path in (DATA / "protocols").glob("*[0-9].json"):
        items = render(answered_plan(read_protocol(path)), LIMITS)[1]
        for key, source in items.items():
            for match in re.finditer(r"(?<![\w.])\d+(?:\.\d+)? (?:cm|mm|Gy)\b", source):
                amount = match[0]
                assert reason(amount, [key], items, set(), False) is None, (amount, source)
                found.add(amount)
    assert {"5 mm", "1.5 cm", "25 Gy"} <= found


def test_plan_input_structure(monkeypatch):
    monkeypatch.setenv("RTSEG_LLM_MAX_INPUT_CHARS", "500000")
    plan = example_plan("prostate-bed-estro-acrop-2023", {"bed_setting": True})
    def script(items):
        source = next(i for i, item in items.items() if "Expanded CTV_Bed" in item)
        return dict(sentences=[sentence("CTV Bed.", "1"), sentence("ctv-bed.", source)])
    kept, rejected = explain(plan, client(script)).split("## Rejected sentences")
    assert "ctv-bed. [" in kept
    assert "uncited structure" in rejected and "CTV Bed." in rejected


@pytest.mark.parametrize("claim,source", [
    ("15mm", "15 mm"), ("2cm", "20 mm"), ("1.5cm", "15 mm"),
    ("cT4b", "cT4b"), ("V50", "V50"), ("pT3a", "pT3a")])
def test_joined_units_and_codes(claim, source):
    data = example_findings()
    data["findings"] = [dict(id="focus", text=source), dict(id="other", text="4 mm. 50 mm. 3 mm.")]
    report = draft(client(lambda d: dict(technique=[], impression=[], findings=[
        sentence(claim, "focus"), sentence(claim, "other")])), data)
    kept, rejected = report.split("## Rejected sentences")
    assert claim + " [focus]" in kept
    assert claim in rejected
    assert ("unsupported code" if claim[0].isalpha() else "unsupported measurement") in rejected


def test_output_cap(monkeypatch):
    key = "RTSEG_LLM_MAX_OUTPUT_TOKENS"
    fake = Fake(lambda d: facts(d, {}))
    propose(Client.configured(fake, synthetic=True), GTV, NOTE)
    assert "max_tokens" not in fake.requests[0][2]
    monkeypatch.setenv(key, "1500")
    propose(Client.configured(fake, synthetic=True), GTV, NOTE)
    assert fake.requests[1][2]["max_tokens"] == 1500
    for bad in ("0", "-2", "1.5", "", "1_000"):
        monkeypatch.setenv(key, bad)
        with pytest.raises(ValueError, match=key):
            Client.configured(fake, synthetic=True)
    assert len(fake.requests) == 2


def test_evaluation_continues(tmp_path):
    cut = ("The model's answer was cut off. Raise the maximum output tokens "
           "(Admin page or RTSEG_LLM_MAX_OUTPUT_TOKENS) or the timeout.")
    folder = tmp_path / "set"
    folder.mkdir()
    output = tmp_path / "out"
    expected = {"0.json": "Endpoint timed out", "1.json": cut, "2.json": cut, "3.json": cut,
                "4.json": "The model refused to answer.", "5.json": "Endpoint returned malformed JSON",
                "6.json": "Missing or invalid fields in answers"}
    for i in range(len(expected) + 1):
        (folder / f"{i}.json").write_bytes((SET / f"{GTV}-1.json").read_bytes())

    def response(**choice):
        return 200, json.dumps(dict(model="scripted", choices=[choice])).encode()

    success = Fake(lambda d: facts(d, {}))
    replies = iter([None, response(finish_reason="length", message={"content": '{"answers":[]}'}),
                    response(message={"content": None, "reasoning_content": "thinking"}),
                    response(message={"reasoning": "thinking"}),
                    response(message={"refusal": "declined"}), (200, b"{"), reply({}), success])

    def transport(*args):
        result = next(replies)
        if result is None:
            raise TimeoutError
        return result(*args) if callable(result) else result

    args = ["evaluate", "--set", str(folder), "--output", str(output), "--synthetic"]
    assert main(args, transport) == 2
    result = read_json(output / "evaluation.json")
    assert result["failed"] == expected
    assert [row["file"] for row in result["cases"]] == ["7.json"]
    assert result["overall"]["missed"] == 2
    assert result["overall"]["correct"] == result["overall"]["wrong"] == 0
    assert sum(row["missed"] for row in result["per_fact"].values()) == 2
    assert main(args, lambda *a: (200, b"{")) == 2
    result = read_json(output / "evaluation.json")
    assert len(result["failed"]) == 8 and not result["cases"]
    # Failed notes stay visible: each of their questions counts as failed and untested.
    assert result["overall"]["failed_notes"] == 8 and result["overall"]["correct"] == 0
    assert result["overall"]["failed"] == 8 * len(result["per_fact"])
    assert result["untested"] == sorted(result["per_fact"])


def section(text, name):
    return text.split(f"## {name} (", 1)[1].split("\n## ", 1)[0]


def test_index_margin():
    p = read_protocol(DATA / "protocols/bladder-radical-2021.json")
    case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0", protocol_id=p["id"],
                facts=dict(sex="male", prostate_findings="neither", prostate_policy=False,
                           turbt="incomplete", treat_pelvic_nodes=False, alignment="daily_soft",
                           reduce_margins=False, index_plan="ptv", index_easy=True, index_focality=True,
                           index_ratio=True, outside_dome=True, superior_anterior=True),
                parameter_selections=dict(bony_other=1.5, bony_sa=2, daily_soft_other=1,
                                          daily_soft_sa=1.5, index_sa=2.5))
    for value in (2.5, 2):
        case["parameter_selections"]["index_sa"] = value
        plan = resolve(p, case, read_json(DATA/"sources.json"), currency_state(None, 90, data=DATA))[1]
        text = explain(plan)
        part = section(text, "PTV_Index")
        assert f"CTV_Index: Expanded by {value} cm." in part
        assert "The guideline gives 1.5 cm to 2 cm as a minimum." in part
        assert ("The selected 2.5 cm is above the printed range. The minimum permits it." in part) == (value == 2.5)
        assert "at least 2.5 cm" not in text and "index_sa" not in text and "(allowed:" not in text
        assert f"wall: {value} cm." in text.split("## Selected values")[1]


@needs_texts
def test_summary_names_the_operand_of_a_quoted_margin():
    plan = answered_plan(read_protocol(DATA / f"protocols/{NODES}.json"))
    entry = plan["volumes"][0]
    entry["outputs"] = [dict(name="CTV_Iliac", alternative_of=None, parameters={"vessel_margin": 6})]
    assert "Used a margin of 6 mm around each iliac vessel." in explain(plan)
    entry["outputs"] = [dict(name=f"CTV_Iliac_a{i}", alternative_of="CTV_Iliac",
                             parameters={"vessel_margin": i}) for i in (5, 7)]
    part = section("\n".join(render(plan, LIMITS)[0]), "CTV_Iliac")
    for i in (5, 7):
        assert f"CTV_Iliac_a{i}: Used a margin of {i} mm around each iliac vessel." in part


def test_summary_distances_and_alternatives():
    plan = answered_plan(read_protocol(DATA / f"protocols/{NODES}.json"))
    entry = plan["volumes"][0]
    entry["outputs"] = [dict(name=f"CTV_Iliac_a{i}", alternative_of="CTV_Iliac",
                             parameters={"vessel_margin": i}) for i in (5, 7)]
    entry["zero_distances"] = [dict(field="left_mm", zero="not_stated"), dict(field="right_mm", zero="stated")]
    plan["clip_borders"] = [dict(volume=entry["name"], border="inferior", landmark="centroid",
                                 offset=dict(value=2, unit="mm", toward="superior"))]
    entry["qualified_distances"].extend([dict(field="margin_mm", value=5, qualifier=q, unit="mm")
                                          for q in ("optional", "approximate", "maximum")])
    text = "\n".join(render(plan, LIMITS)[0])
    part = section(text, "CTV_Iliac")
    for line in ("Left 0 mm. The cited passage gives no distance.", "Right 0 mm. The guideline states zero.",
                 "Inferior clip border at the centroid, offset 2 mm toward superior.",
                 "The guideline calls this distance optional.", "The guideline gives about 5 mm.",
                 "The guideline gives 5 mm as a maximum."):
        assert line in part and line not in section(text, "CTV_NodeMargin")


def synthetic_plan(**fields):
    import test_guideline_protocol as fixture
    return resolve(fixture.protocol(), fixture.case(**fields), fixture.SOURCES, fixture.states())[1]


def test_summary_names_only_the_sources_that_the_build_can_use():
    part = section(explain(synthetic_plan()), "Sample")
    assert ("Will be copied from the segmentation, or from the supplied contour if the segmentation has none."
            in part and "Copy Sample from the segmentation, or from the supplied contour" in part)
    text = explain(synthetic_plan(declarations=dict(sample=dict(status="outside_field_of_view", basis="scan"))))
    part = section(text, "Sample")
    assert "Will not be copied: Sample was declared outside the field of view." in part and "Copy " not in part
    assert "Will be built by rule." in section(text, "Shape")
    plan = synthetic_plan(declarations=dict(seed=dict(status="failed", basis="scan")))
    for name in ("Shape", "Trimmed"):  # Trimmed uses the seed through Shape.
        part = section(explain(plan), name)
        assert "Will not be built: liver was declared failed." in part and "Executed:" not in part
    plan["volumes"][0]["inputs_used"]["sample"] = plan["volumes"][0]["inputs_used"]["seed"]
    assert "Will be built without liver (declared failed), or not at all." in section(explain(plan), "Shape")
    entry, = [organ for organ in example_plan("prostate-boost-estro-2026")["organs_at_risk"].values()
              if organ["name"] == "Rectum"]
    assert entry["source"]["kind"] == "supplied_rtstruct"
    assert "Will be copied from the supplied contour." in section(
        explain(example_plan("prostate-boost-estro-2026")), "Rectum")


def test_summary_cites_each_step_by_its_own_rule_and_each_place_once():
    plan = synthetic_plan(parameter_selections=dict(size=2))
    grow, = [line for line in section(explain(plan), "Shape").splitlines() if "Expanded" in line]
    trim, = [line for line in section(explain(plan), "Trimmed").splitlines() if "Contract" in line]
    assert grow.endswith("“Expand by 1 mm or 2 mm.” (synthetic-old, Test grow)")
    assert trim.endswith("Contract Shape, margin 1 mm. “Trim the shape by 1 mm.” (synthetic-old, Test trim)")
    rule = plan["volumes"][1]["rules_not_executed"][0]
    first = dict(rule["rule_refs"][0], quote="First passage.")
    rule["rule_refs"] = [first, dict(first, locator="Test other"), dict(first, rule_id="second", quote="Second passage.")]
    assert ("Manual dot “First passage.” “Second passage.” (synthetic-old, Test manual) "
            "“First passage.” (synthetic-old, Test other)") in section(explain(plan), "Trimmed")
    for ref in rule["rule_refs"]:
        del ref["quote"]
    del plan["volumes"][1]["outputs"][0]["steps"]  # A plan of an earlier version.
    lines = [line.split("] ")[-1] for line in section(explain(plan), "Trimmed").splitlines()]
    assert "Manual dot (synthetic-old, Test manual) (synthetic-old, Test other)" in lines
    assert "Contract Shape, margin 1 mm." in lines


def test_summary_states_and_advice():
    plan = example_plan()
    entry = plan["volumes"][1]
    entry["advice"] = [dict(text="First advice. Second advice.")]
    plan["enumeration"]["limit_reached"] = [entry["name"]]
    plan["evidence_verification"].pop("date")
    plan["currency"]["last_checked"] = None
    text = "\n".join(render(plan, LIMITS)[0])
    part = section(text, entry["name"])
    assert "Quotations checked, date not recorded." in text
    assert "Topic not yet checked for new guidelines." in text
    assert "Too many open questions to check every combination. Answer more questions to decide this structure." in part
    assert "Manual work:" not in part and "Holds under every answer:" in part
    assert re.search(r"Advice from the guideline:\n\n- \[\d+\] First advice.\n- \[\d+\] Second advice.", part)
    entry.update(status="excluded", state="excluded by rule",
                 restriction_refs=[dict(quote="Restriction.", locator="Table 1", source_id="source")])
    part = section("\n".join(render(plan, LIMITS)[0]), entry["name"])
    assert re.search(r"Excluded by a rule of the guideline\.\n- \[\d+\] “Restriction.” \(source, Table 1\)", part)
    assert "First advice." not in part
    entry.pop("restriction_refs")
    entry.update(status="no_applicable_rule")
    assert "No rule of the guideline applies to these answers." in section("\n".join(render(plan, LIMITS)[0]), entry["name"])


def test_correction_and_labels():
    plan = example_plan(PELVIC)
    warning = next(w for w in plan["warnings"] if w["code"] == "source_has_corrections")
    correction = warning["detail"]["corrections"][0]
    for reviewed in (True, False):
        correction["reviewed"] = reviewed
        text = explain(plan)
        assert correction["citation"] in text and correction["review_note"] in text
        assert ("Not reviewed." in text) != reviewed
        assert ("Reviewed on " in text) == reviewed
    plan["answered_questions"] = [dict(question="Which option?", answer="option_a")]
    plan["organ_protocols"] = [dict(id="abc", title="Example", topic="topic")]
    text = "\n".join(render(plan, LIMITS)[0])
    assert "Which option? option a." in text and "option_a" not in text
    assert "Organs at risk for this region: Example." in text
    assert "Organs at risk for this region: Example (abc)" not in text


def test_built_and_blocked_steps():
    plan = answered_plan(read_protocol(DATA / f"protocols/{NODES}.json"))
    entry = plan["volumes"][0]
    entry.update(effective_constructibility="full", rules_not_executed=[])
    plan["anatomy"]["iliac_artery_left"]["display_name"] = "Left iliac artery"
    part = section("\n".join(render(plan, LIMITS)[0]), entry["name"])
    assert "Will be built by rule." in part and "Manual work remains." not in part
    assert "Combine Left iliac artery" in part and "iliac_artery_left" not in part
    assert "Expanded the result of step 1 by about 5 mm." in part
    entry.update(status="blocked", outputs=[], blocked_by=["CTV_NodeMargin"],
                 dropped_operands=["CTV_NodeMargin", "private_step"])
    part = section("\n".join(render(plan, LIMITS)[0]), entry["name"])
    assert "Construction depends on CTV_NodeMargin." in part
    assert "Input omitted: CTV_NodeMargin." in part
    assert "private_step" not in part and "Executed:" not in part


def test_warning_details_and_common_advice():
    plan = example_plan(PELVIC)
    organ = next(e for e in plan["organs_at_risk"].values() if e["status"] == "unresolved")
    organ["advice"] = [dict(text="Advice for this organ.")]
    plan["warnings"].append(dict(code="source_superseded", message="The source has been replaced.",
                                 detail=dict(superseded_by=["edition-a"], current_replacements=["edition-b"])))
    text = "\n".join(render(plan, LIMITS)[0])
    part = section(text, organ["name"])
    assert "Manual work:" not in part
    assert "Advice for this organ." in part.split("Holds under every answer:")[1].split("Advice from the guideline:")[1]
    assert "Replaced by: edition-a." in text and "Current replacements: edition-b." in text
    assert "source_superseded" not in text


@pytest.mark.parametrize("reason", ["length", "max_tokens", "incomplete", "unknown_reason"])
def test_unfinished_answer_is_cut(reason):
    from clinical_llm.transport import AnswerError, CUT_OFF
    body = json.dumps(dict(model="scripted", choices=[dict(
        finish_reason=reason, message={"content": '{"answers":[]}'})])).encode()
    c = Client("http://127.0.0.1:9/v1", "m", "", 30, 10000, lambda *a: (200, body), synthetic=True)
    with pytest.raises(AnswerError, match=re.escape(CUT_OFF)):
        c.ask("facts", dict(questions={}, text="Case review."), {})


def test_total_timeout_against_trickling_endpoint():
    import socket
    import threading
    import time
    from clinical_llm.transport import post
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    stop = threading.Event()

    def trickle():
        conn, _ = server.accept()
        conn.recv(65536)
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 100000\r\n\r\n")
        while not stop.is_set():
            try:
                conn.sendall(b"x")
            except OSError:
                break
            time.sleep(0.2)
        conn.close()

    thread = threading.Thread(target=trickle, daemon=True)
    thread.start()
    start = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            post(f"http://127.0.0.1:{port}/v1/chat/completions", {}, b"{}", 1)
    finally:
        stop.set()
        server.close()
    assert time.monotonic() - start < 3


def test_model_list_request_does_not_follow_a_redirect():
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from clinical_llm.transport import post
    seen = []

    class Endpoint(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.command, self.path, self.headers["Authorization"], self.headers["Content-Length"]))
            self.send_response(302)
            self.send_header("Location", "/elsewhere")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Endpoint) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        client = Client(f"http://127.0.0.1:{server.server_port}/v1", "", "listing-key", 5, 100, post)
        with pytest.raises(ValueError, match="HTTP 302"):
            client.models()
        server.shutdown()
    assert seen == [("GET", "/v1/models", "Bearer listing-key", None)]


@pytest.mark.parametrize("text,excerpt,shown", [
    ("No evidence of e.g. positive pelvic nodes on staging CT.", "positive pelvic nodes", "No evidence of e.g."),
    ("Family history (patient's brother).\n\nPelvic nodes are clinically positive.",
     "Pelvic nodes are clinically positive.", "brother"),
    ("A nodal boost was planned. The team cancelled it.", "A nodal boost was planned.", "cancelled"),
])
def test_listing_keeps_qualifiers_in_view(text, excerpt, shown):
    data = proposal(text, [excerpt])
    assert shown in data["facts"][BOOST]["excerpts"][0]["places"][0]["context"]


def test_confirm_requires_the_reviewed_proposal():
    original = proposal()
    other = proposal(NOTE + " Extra sentence.")
    with pytest.raises(ValueError, match="listing you reviewed"):
        confirm(original, NOTE, [BOOST], [], "reader", other["proposal_sha256"])


def test_evaluation_scores_claims_and_grounding(tmp_path):
    folder = tmp_path / "set"
    folder.mkdir()
    case = read_json(SET / f"{GTV}-1.json")
    (folder / "1.json").write_text(json.dumps(case))
    sentences = case["evidence"]

    def run(script):
        return evaluate(client(script), folder)

    # A fabricated excerpt on an unstated question is a claim, not silence.
    def fabricated(data):
        answer = facts(data, case["expected"])
        for row in answer["answers"]:
            row["excerpts"] = sentences.get(row["id"], [])
        answer["answers"].append(dict(id="unused", value=None, excerpts=[]))
        return answer
    baseline = run(fabricated)["overall"]
    assert baseline["correct"] == 2 and baseline["grounded"] == 2

    def extra_fabricated(data):
        answer = fabricated(data)
        for row in answer["answers"]:
            if row["id"] in sentences:
                row["excerpts"] = row["excerpts"] + ["words that the note never says"]
        return answer
    assert run(extra_fabricated)["overall"]["ungrounded"] == 2


def test_explain_plan_without_quotations_and_invalid_record():
    from target_planning import public
    plan = public(example_plan(), False)
    assert "quote" not in json.dumps(plan)
    assert "## " in explain(plan)
    plan["evidence_verification"] = dict(plan["evidence_verification"], status="invalid",
                                          warning="Invalid verification record: x.verification.json")
    assert "The verification record is invalid." in explain(plan)
