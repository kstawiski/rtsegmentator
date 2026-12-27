"""Offline stdio sessions with a synthetic portal and real target ZIP verification."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

from jsonschema import Draft202012Validator
import pytest

from test_result_manifest import finished_job, live_portal, write_rtstruct

import rtseg_client as portal
from rtseg_mcp_server import PREVIEW, Tools
from rtseg_mcp_server.protocol import Session, VERSIONS
from rtseg_mcp_server.results import REVIEW, encode

JOB = "demo-7"
BID = "b" * 32
SPEC = {"name": "demo"}
DIGEST = hashlib.sha256(encode(SPEC).encode()).hexdigest()
COUNTS = dict(complete=0, partial=1, not_constructed=1, manual_only=1)
CASE = dict(job_id=JOB, protocol_id="demo", answers=dict(flag=True, side="left", flags=["x"]),
            selected_values=dict(size=1))
ENTRY = dict(id="demo", title="Example", site="demo", setting="test", topic="demo",
             source=dict(id="example", year=2021, status="current", title="Example source"),
             encoder_notes="Demo notes",
             currency=dict(status="outdated", last_checked="2021-01-01", stale=True,
                           newer_current_sources=[dict(id="new")]),
             evidence_verification={"status": "absent"},
             facts=[dict(key="flag", type="boolean", kind="clinical", question="Flag?", note="Demo"),
                    dict(key="side", type="enum", values=["left", "right"]),
                    dict(key="flags", type="enum_set", values=["x", "y"])],
             parameters=[dict(name="size", range=dict(min=1, max=3)), dict(name="step", options=[2, 4])],
             supplied_sources=[dict(input="demo", roi="demo", required=True)],
             model_sources=[dict(input="bone", roi="Bone", required=False, status="missing")])
PLAN = dict(plan_sha256=DIGEST, protocol_id="demo", source={"id": "example"}, spec_sha256=DIGEST,
            currency=ENTRY["currency"], evidence_verification=ENTRY["evidence_verification"],
            organs_at_risk={"organ": dict(name="Organ", status="included", definition_match="unavailable")},
            volumes=[dict(name="A", status="included", outputs=[], instruction="Draw manually.",
                          condition={"all": [{"known": "side"}, {"not": {"equals": {"fact": "flag", "value": False}}}]},
                          rule_refs=[dict(rule_id="r", locator="p. 1", source_id="example")])])
STRUCTURES = [dict(name="A", partial=True, reason="omission", outcome="constructed_with_omissions"),
              dict(name="B", partial=False, reason="missing", outcome="not_constructed")]
BUILD = dict(id=BID, state="complete", counts=COUNTS)
DETAIL = dict(**BUILD, structures=STRUCTURES, plan=PLAN,
              facts=dict(schema="rtsegmentator.clinical-facts", schema_version="1.0", protocol_id="demo",
                         facts=CASE["answers"], parameter_selections=CASE["selected_values"]))
INIT = dict(protocolVersion=VERSIONS[-1], capabilities={}, clientInfo=dict(name="demo", version="1"))
BASE = {"health", "models", "job_status", "protocols", "target_sources", "protocol_questions",
        "plan_targets", "plan_structure", "build_targets", "build_status", "builds"}


def archive(path):
    result = dict(spec_sha256=DIGEST, structures=STRUCTURES, inputs={})
    members = {"target_spec.json": encode(SPEC), "target_plan.json": encode(PLAN),
               "target_result.json": encode(result), "clinical_facts.json": "{}", "README.txt": "demo",
               "targets.rtstruct.dcm": "synthetic", "targets.rtstruct.dcm.orientation.json": "{}"}
    files = [dict(path=k, size=len(v), sha256=hashlib.sha256(v.encode()).hexdigest()) for k, v in members.items()]
    manifest = dict(schema="rtsegmentator.target-manifest", schema_version="1.0", job_id=JOB, build_id=BID,
                    counts=COUNTS, files=files, model_rtstructs=[], protocol_id="demo", source_id="example",
                    evidence_verification=ENTRY["evidence_verification"], spec_sha256=DIGEST,
                    plan_sha256=hashlib.sha256(members["target_plan.json"].encode()).hexdigest())
    with zipfile.ZipFile(path, "w") as z:
        for k, v in members.items():
            z.writestr(k, v)
        z.writestr(portal.MANIFEST_NAME, encode(manifest))


class Fake(portal.RTsegClient):
    def __init__(self):
        self.calls = []
        self.plan = PLAN
        self.failure = None

    def _request(self, method, path, **kw):
        self.calls.append((method, path, kw))
        if self.failure:
            raise self.failure
        base = f"/api/v1/jobs/{JOB}/targets"
        if path == base + "/" + BID + "/download":
            archive(kw["sink"])
            return kw["sink"]
        if path == base and method == "POST":
            assert not kw["idempotent"]
            return dict(id=BID, state="queued")
        return {"/api/v1/health": dict(status="ok", worker=True),
                "/api/v1/models": dict(tasks=[dict(name="demo")]),
                f"/api/v1/jobs/{JOB}": dict(id=JOB, status="complete", patient="private"),
                "/api/v1/guidelines/protocols": [ENTRY], base + "/protocols": [ENTRY],
                base + "/plan": self.plan, base: [BUILD], base + "/" + BID: DETAIL}[path]

    def upload_files(self, files, *, open_file):
        path, = files
        with open_file(path) as stream:
            assert stream.read() == b"synthetic"
        return "session"

    def assess(self, session_id):
        assert session_id == "session"
        return dict(upload_id="up", series=[dict(key="one", patient="private"),
                                           dict(key="two", unavailable_reason="missing")])

    def submit(self, upload_id, series_keys, models):
        assert (upload_id, series_keys, models) == ("up", ["one"], ["demo"])
        return dict(jobs=[dict(id=JOB, series_key="private")])


def request(method, params=None, rid=1):
    msg = dict(jsonrpc="2.0", method=method)
    if rid is not None:
        msg["id"] = rid
    if params is not None:
        msg["params"] = params
    return encode(msg).encode() + b"\n"


def call(name, args, rid=2):
    return request("tools/call", dict(name="rtseg_" + name, arguments=args), rid)


def session(env=None, version=VERSIONS[-1]):
    s = Session(Tools(Fake(), env or {}))
    result = s.receive(request("initialize", dict(INIT, protocolVersion=version)))["result"]
    assert result["protocolVersion"] == (version if version in VERSIONS else VERSIONS[-1])
    assert result["capabilities"] == {"tools": {}}
    assert s.receive(request("notifications/initialized", rid=None)) is None
    return s


def invoke(s, name, args=None, failed=False):
    result = s.receive(call(name, {} if args is None else args))["result"]
    assert result["isError"] is failed, result
    item, = result["content"]
    assert item["type"] == "text"
    data = json.loads(item["text"])
    if s.version == VERSIONS[-1]:
        assert data == result["structuredContent"]
    else:
        assert "structuredContent" not in result
    return data


@pytest.mark.parametrize("version", [*VERSIONS, "other"])
def test_negotiation(version):
    s = session(version=version)
    assert invoke(s, "health")["worker"]
    assert s.receive(request("ping"))["result"] == {}
    assert s.receive(request("initialize", INIT))["error"]["code"] == -32600
    assert s.receive(request("unknown"))["error"]["code"] == -32601
    assert s.receive(call("missing", {}))["error"]["code"] == -32602
    assert s.receive(call("health", {}, None)) is None
    assert len(s.tools.client.calls) == 1


@pytest.mark.parametrize("line,code", [
    (b"{", -32700), (b"\xff", -32700), (b'{"a":1,"a":2}', -32700), (b"NaN", -32700),
    (b"[]", -32600), (b"{}", -32600), (request("ping", rid=True), -32600),
    (request("initialize", {}), -32602), (request("tools/list"), -32002), (call("health", {}), -32002)])
def test_invalid_request(line, code):
    s = Session(Tools(Fake(), {}))
    assert s.receive(line)["error"]["code"] == code
    assert not s.tools.client.calls


@pytest.mark.parametrize("roots,submit", [(False, "0"), (False, "1"), (True, "yes"), (True, "1")])
def test_schemas_and_visibility(tmp_path, roots, submit):
    s = session(dict(RTSEG_MCP_ROOTS=str(tmp_path) if roots else "", RTSEG_MCP_ALLOW_SUBMIT=submit))
    names = BASE | ({"verify_targets", "download_targets"} if roots else set())
    if roots and submit == "1":
        names.add("submit_series")
    listing = s.receive(request("tools/list"))["result"]["tools"]
    assert {t["name"] for t in listing} == {"rtseg_" + name for name in names}
    for t in listing:
        schema = t["inputSchema"]
        Draft202012Validator.check_schema(schema)
        if t["name"] == "rtseg_build_targets":
            assert ("rtstruct_path" in schema["properties"]) == roots
        assert schema["additionalProperties"] is False
        assert any(e.validator == "additionalProperties" for e in
                   Draft202012Validator(schema).iter_errors({"url": "private"}))
        invoke(s, t["name"][6:], {"url": "private"}, True)
    if "submit_series" not in names:
        assert s.receive(call("submit_series", {}))["error"]["code"] == -32602
    assert not s.tools.client.calls


def preview(s):
    plan = invoke(s, "plan_targets", CASE)
    assert plan["plan"]["volumes"][0]["condition"] == PLAN["volumes"][0]["condition"]
    return dict(CASE, plan_token=plan["plan_token"], confirmed_by="Dr Example")


def test_all_tools(tmp_path):
    s = session(dict(RTSEG_MCP_ROOTS=str(tmp_path), RTSEG_MCP_ALLOW_SUBMIT="1"))
    job = dict(job_id=JOB)
    build = dict(**job, build_id=BID)
    assert invoke(s, "health")["status"] == "ok"
    assert invoke(s, "models")["models"] == [dict(name="demo", title="demo", modality="", structures="")]
    status = invoke(s, "job_status", job)
    assert status["status"] == "complete" and "patient" not in status
    summary, = invoke(s, "protocols")["protocols"]
    assert summary == dict(id="demo", title="Example", site="demo", setting="test", topic="demo",
                           source=dict(id="example", year=2021, status="current"),
                           currency=dict(last_checked="2021-01-01", stale=True, newer_current_sources=1),
                           evidence_verification=dict(status="absent", date=None), question_count=3)
    sources, = invoke(s, "target_sources", job)["protocols"]
    assert sources["model_sources"][0]["available"] is False
    assert sources["supplied_sources"] == [dict(name="demo", roi="demo", required=True, available=None)]
    questions = invoke(s, "protocol_questions", {"protocol_id": "demo"})
    assert questions["questions"] == ENTRY["facts"]
    for key in ("source", "encoder_notes", "currency", "evidence_verification", "parameters", "supplied_sources", "model_sources"):
        assert questions[key] == ENTRY[key]
    args = preview(s)
    body = json.loads(s.tools.client.calls[-1][2]["body"])
    assert body == dict(schema="rtsegmentator.clinical-facts", schema_version="1.0", protocol_id="demo",
                        facts=CASE["answers"], parameter_selections=CASE["selected_values"])
    detail = invoke(s, "build_targets", dict(args, answers=dict(reversed(list(CASE["answers"].items())))))
    assert detail == invoke(s, "build_status", build)
    assert detail["plan_token"] == args["plan_token"]
    assert detail["structures"] == STRUCTURES and detail["counts"] == COUNTS
    assert detail["plan"] == invoke(s, "plan_targets", CASE)["plan"]
    assert next(iter(detail.values())) == REVIEW
    assert invoke(s, "builds", job)["builds"] == [dict(
        BUILD, outcome="1 contour was built. 1 structure needs manual work. 1 structure was not constructed.")]
    path = dict(path=str(tmp_path / "out.zip"))
    downloaded = invoke(s, "download_targets", dict(**build, **path))
    assert downloaded == invoke(s, "verify_targets", path)
    assert downloaded["verified"] and downloaded["counts"] == COUNTS and downloaded["path"] == path["path"]
    directory = tmp_path / "series"
    directory.mkdir()
    image = directory / "file.dcm"
    image.write_bytes(b"synthetic")
    assert invoke(s, "submit_series", dict(path=str(directory), models=["demo"])) == dict(job_ids=[JOB])
    invoke(s, "build_targets", dict(args, rtstruct_path=str(image)))
    assert b"synthetic" in s.tools.client.calls[-2][2]["body"]
    assert b'"confirmed_by": "Dr Example"' in s.tools.client.calls[-2][2]["body"]


def test_token_and_confirmation():
    s = session()
    args = preview(s)
    other = session()
    assert invoke(other, "build_targets", args, True)["error"] == PREVIEW
    for changes in (dict(job_id="other"), dict(protocol_id="other"), dict(answers=dict(flag=False)),
                    dict(selected_values=dict(size=2)), dict(plan_token="unknown")):
        assert invoke(s, "build_targets", dict(args, **changes), True)["error"] == PREVIEW
    invoke(s, "build_targets", CASE, True)
    for name in ("  ", "x"*201, "a\nb", "a\t", "a\x80"):
        invoke(s, "build_targets", dict(args, confirmed_by=name), True)
    assert len(s.tools.client.calls) == 2
    s.tools.client.plan = dict(PLAN, spec_sha256="c" * 64, plan_sha256="d" * 64)
    assert invoke(s, "build_targets", args, True)["error"] == PREVIEW
    assert all(path.endswith(("plan", "protocols")) for _, path, _ in s.tools.client.calls)
    newer = invoke(s, "plan_targets", CASE)
    assert newer["plan_token"] != args["plan_token"]
    assert invoke(s, "build_targets", args, True)["error"] == PREVIEW


@pytest.mark.parametrize("field,value", [
    ("answers", {"flag": "yes"}), ("answers", {"flag": 1}), ("answers", {"side": "other"}),
    ("answers", {"flags": "x"}), ("answers", {"flags": ["x", "x"]}), ("answers", {"flags": ["z"]}),
    ("selected_values", {"size": True}), ("selected_values", {"size": 4}), ("selected_values", {"step": 3})])
def test_bad_values(field, value):
    s = session()
    error = invoke(s, "plan_targets", dict(CASE, **{field: value}), True)
    assert error["allowed"] and error.get("question", error.get("parameter")) == next(iter(value))
    assert all(path.endswith("protocols") for _, path, _ in s.tools.client.calls)


def test_unknown_and_omitted():
    s = session()
    invoke(s, "plan_targets", dict(CASE, answers={"flag": "unknown", "flags": []}, selected_values={}))
    for change in (dict(answers={"bad": True}), dict(selected_values={"bad": 1}), dict(protocol_id="missing"),
                   dict(job_id="../private"), dict(job_id="bad\n")):
        invoke(s, "plan_targets", dict(CASE, **change), True)


@pytest.mark.parametrize("exc,message", [
    (portal.ClientError("private"), "The portal could not be reached."),
    (portal.ClientError("private", 409, "private"), "The portal rejected the request."),
    (portal.ClientError("private", 503, "private"), "The portal reported a server error."),
    (portal.ClientError("private", 200, "private"), "The portal returned an invalid response."),
    (json.JSONDecodeError("private", "private", 0), "The portal returned an invalid response."),
    (RuntimeError("private"), "The tool operation failed.")])
def test_fixed_errors(exc, message, capsys):
    s = session()
    s.tools.client.failure = exc
    assert invoke(s, "health", failed=True) == {"error": message}
    assert capsys.readouterr() == ("", "")


def test_paths(tmp_path):
    root = tmp_path / "allowed"
    root.mkdir()
    outside = tmp_path / "private"
    outside.write_bytes(b"private")
    (root / "link").symlink_to(tmp_path)
    (root / "image").symlink_to(outside)
    s = session(dict(RTSEG_MCP_ROOTS=str(root), RTSEG_MCP_ALLOW_SUBMIT="1"))
    args = preview(s)
    for path in (outside, tmp_path / "missing", root / "link" / "private", root / ".." / "private", root / "image"):
        assert invoke(s, "verify_targets", {"path": str(path)}, True) == {"error": "Path is not allowed."}
        invoke(s, "build_targets", dict(args, rtstruct_path=str(path)), True)
    for parent in (tmp_path, root / "link", root / "..", root / ".." / "allowed"):
        invoke(s, "download_targets", dict(job_id=JOB, build_id=BID, path=str(parent / "new")), True)
    invoke(s, "submit_series", dict(path=str(root), models=["demo"]), True)
    assert len(s.tools.client.calls) == 2
    assert not (tmp_path / "new").exists() and not (root / "new").exists()
    assert outside.read_bytes() == b"private"


def test_no_overwrite(tmp_path):
    s = session(dict(RTSEG_MCP_ROOTS=str(tmp_path)))
    path = tmp_path / "existing.zip"
    path.write_bytes(b"before")
    args = dict(job_id=JOB, build_id=BID, path=str(path))
    assert invoke(s, "download_targets", args, True)["error"] == "The destination already exists."
    assert not s.tools.client.calls
    invoke(s, "verify_targets", {"path": str(path)}, True)
    assert path.read_bytes() == b"before"
    path.unlink()
    s.tools.client.failure = portal.ManifestError("private")
    assert invoke(s, "download_targets", args, True)["error"] == "Target ZIP verification failed."
    assert not list(tmp_path.iterdir())


def test_result_limit():
    s = session()
    args = preview(s)
    s.tools.limit = 300
    cut = invoke(s, "plan_targets", CASE)
    assert cut["cut"] and "plan_token" not in cut and not s.tools.previews
    assert "rtseg_plan_targets" in cut["notice"]
    # The review sentence, counts and outcome never drop out: too small a limit is refused.
    assert "rtseg_build_status" in invoke(s, "build_status", dict(job_id=JOB, build_id=BID), True)["error"]
    s.tools.limit = 400
    status = invoke(s, "build_status", dict(job_id=JOB, build_id=BID))
    assert status["cut"] and status["counts"] == COUNTS and "rtseg_build_status" in status["notice"]
    assert status["review"] == REVIEW
    s.tools.limit = 300
    invoke(s, "build_targets", args, True)


@pytest.mark.parametrize("name", ["protocols", "target_sources"])
def test_complete_catalog_or_error(monkeypatch, name):
    s = session()
    entries = [dict(ENTRY, id=f"demo-{i}", encoder_notes="long" * 5000) for i in range(7)]
    monkeypatch.setattr(s.tools.client, "protocols", lambda job=None: entries)
    args = {} if name == "protocols" else dict(job_id=JOB)
    result = invoke(s, name, args)
    assert [p["id"] for p in result["protocols"]] == [p["id"] for p in entries]
    s.tools.limit = len(encode(result)) - 1
    assert invoke(s, name, args, True) == {"error": "Protocol list exceeds the result limit."}


def test_plan_structure():
    s = session()
    ref = dict(rule_id="r", source_id="example", locator="p", quote="long" * 500)
    volume = dict(PLAN["volumes"][0], rules_not_executed=[dict(reason="Draw.", rule_refs=[ref])])
    s.tools.client.plan = dict(PLAN, volumes=[volume])
    args = dict(CASE, structure_name="A")
    assert invoke(s, "plan_structure", args)["structure"] == volume
    assert not s.tools.previews
    build = preview(s)
    assert invoke(s, "plan_structure", dict(args, structure_name="Organ"))["structure"] == PLAN["organs_at_risk"]["organ"]
    for change in (dict(structure_name="missing"), dict(answers={"flag": "yes"})):
        invoke(s, "plan_structure", dict(args, **change), True)
    s.tools.limit = 1000
    result = invoke(s, "plan_structure", args)
    assert len(encode(result)) <= 1000 and result["cut"] and "rtseg_plan_structure" in result["notice"]
    assert result["structure"]["rules_not_executed"] == [
        dict(reason="Draw.", rule_refs=[dict(rule_id="r", source_id="example", locator="p")])]
    assert s.tools.previews[JOB, "demo"][0] == build["plan_token"]
    assert all(path.endswith(("plan", "protocols")) for _, path, _ in s.tools.client.calls)


def test_build_retains_compact_plan(monkeypatch):
    s = session()
    args = preview(s)
    monkeypatch.setattr(s.tools.client, "target_status", lambda *_: dict(DETAIL, extra="x" * 60000))
    for name, request_args in [("build_targets", args), ("build_status", dict(job_id=JOB, build_id=BID))]:
        result = invoke(s, name, request_args)
        assert result["plan_token"] == args["plan_token"] and result["plan"]["spec_sha256"] == DIGEST
        assert result["structures"] == STRUCTURES and result["counts"] == COUNTS
        assert result["cut"] and "rtseg_build_status" in result["notice"]


def test_stdio_subprocess():
    source = (b"{\n" + request("initialize", INIT) + request("notifications/initialized", rid=None)
              + request("tools/list", rid=2) + call("health", {"header": "private"}, 3)
              + request("ping", rid=4))
    run = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "rtseg_mcp.py")],
                         env=dict(PYTHONDONTWRITEBYTECODE="1", RTSEG_URL="http://example.invalid",
                                  RTSEG_CLIENT_HEADERS="Example: private"),
                         input=source, capture_output=True, check=True, timeout=20)
    assert not run.stderr and b"private" not in run.stdout
    rows = [json.loads(line) for line in run.stdout.splitlines()]
    assert [r["id"] for r in rows] == [None, 1, 2, 3, 4]
    assert rows[3]["result"]["isError"] and rows[4]["result"] == {}


def test_created_but_status_unavailable(monkeypatch):
    s = session()
    args = preview(s)
    monkeypatch.setattr(s.tools.client, "target_status", lambda *_: {"state": "queued"})
    failure = invoke(s, "build_targets", args, True)
    assert failure == dict(error="Build started but status is unavailable.", build_id=BID)
    assert invoke(s, "build_status", dict(job_id=JOB, build_id=BID), True) == {
        "error": "The portal returned an invalid response."}


def test_intervening_destination(tmp_path, monkeypatch):
    s = session(dict(RTSEG_MCP_ROOTS=str(tmp_path)))
    path = tmp_path / "result.zip"
    download = s.tools.client.download_targets

    def competing_download(*args, **kwargs):
        result = download(*args, **kwargs)
        path.write_bytes(b"keep")
        return result

    monkeypatch.setattr(s.tools.client, "download_targets", competing_download)
    failure = invoke(s, "download_targets", dict(job_id=JOB, build_id=BID, path=str(path)), True)
    assert failure["error"] == "The destination already exists."
    assert path.read_bytes() == b"keep"


def test_subprocess_fake_portal():
    script = """
import runpy, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]).parent))
from rtseg_mcp_server.protocol import serve
from rtseg_mcp_server import Tools
fake = runpy.run_path(sys.argv[1])["Fake"]()
serve(Tools(fake, {}), sys.stdin.buffer, sys.stdout.buffer)
"""
    source = (request("initialize", INIT) + request("notifications/initialized", rid=None)
              + call("plan_targets", CASE))
    run = subprocess.run([sys.executable, "-c", script, str(Path(__file__).resolve())],
                         cwd=Path(__file__).resolve().parents[1], input=source,
                         capture_output=True, check=True, timeout=20)
    init, reply = map(json.loads, run.stdout.splitlines())
    assert init["id"] == 1 and not run.stderr
    assert reply["result"]["structuredContent"]["plan"]["volumes"][0]["rule_refs"] == ["example, p. 1 (r)"]


def test_upload_rechecks_each_member(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    member = root / "demo.dcm"
    member.write_bytes(b"synthetic")
    outside = tmp_path / "private"
    outside.write_bytes(b"private")
    s = session(dict(RTSEG_MCP_ROOTS=str(root), RTSEG_MCP_ALLOW_SUBMIT="1"))

    def changed(files, *, open_file):
        member.unlink()
        member.symlink_to(outside)
        with open_file(files[0]):
            pytest.fail("Opened an external file")

    monkeypatch.setattr(s.tools.client, "upload_files", changed)
    failure = invoke(s, "submit_series", dict(path=str(root), models=["demo"]), True)
    assert failure["error"] == "Path is not allowed."


DATA = Path(__file__).resolve().parents[1] / "guidelines"


@pytest.fixture
def real_job(portal, synthetic_ct):
    from target_planning import protocols
    import numpy as np
    from rt_utils import RTStructBuilder

    portal.targets.data = DATA
    sources = {}
    for entry in protocols(DATA):
        for item in entry["model_sources"]:
            sources.setdefault(item["task"], set()).add(item["roi"])
    job, _ = finished_job(portal, synthetic_ct, models=sorted(sources), empty=())
    shutil.copytree(synthetic_ct, job / "input", dirs_exist_ok=True)
    for task, names in sources.items():
        rt = RTStructBuilder.create_new(dicom_series_path=str(synthetic_ct))
        for i, name in enumerate(sorted(names)):
            mask = np.zeros((32, 32, 12), dtype=bool)
            start = 4 + 4 * (i % 4)
            mask[start:start + 6, 6:18, 3:9] = True
            rt.add_roi(mask=mask, name=name)
        rt.save(str(job / f"output/{task}_RTSTRUCT.dcm"))
        (job / f"output/{task}_RTSTRUCT.dcm.orientation.json").write_text('{"orientation":"checked"}')
    portal.finalize_results(job)
    portal.save_metadata(job, status="complete", created=time.time())
    return job


def completed(call_tool, ids):
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        status = call_tool("build_status", ids)
        if status["state"] in ("complete", "failed"):
            return status
        time.sleep(0.05)
    pytest.fail("Build did not finish.")


def test_real_plans_fit_default_limit(real_job, live_portal, tmp_path):
    from target_planning import plan, protocols

    data = DATA
    catalog = protocols(data)
    identifiers = {p.stem for p in (data / "protocols").glob("*.json")
                   if not p.name.endswith(".verification.json")}
    assert {e["id"] for e in catalog} == identifiers and len(identifiers) >= 7
    s = session(dict(RTSEG_MCP_ROOTS=str(tmp_path)))
    s.tools.client = portal.RTsegClient(live_portal)
    job = real_job.name
    for name, args in (("protocols", {}), ("target_sources", dict(job_id=job))):
        protocols_view = invoke(s, name, args)["protocols"]
        assert {p["id"] for p in protocols_view} == identifiers
        for item in protocols_view:
            currency = next(e["currency"] for e in catalog if e["id"] == item["id"])
            for key in ("attention", "report_complete", "up_to_date"):
                assert item["currency"][key] == currency[key]
    for entry in catalog:
        sizes = []
        values = {q["key"]: [True, False] if q["type"] == "boolean" else q["values"] for q in entry["facts"]}
        answered = {q["key"]: values[q["key"]][:1] if q["type"] == "enum_set" else values[q["key"]][0]
                    for q in entry["facts"]}
        for answers in ({}, answered):
            args = dict(job_id=job, protocol_id=entry["id"], answers=answers, selected_values={})
            response = s.receive(call("plan_targets", args))["result"]
            content = response["content"][0]["text"]
            sizes.append(len(content))
            assert len(content) <= 60000 and '"quote":' not in content
            result = json.loads(content)
            # Only the manual checks name a rule by its own key; citations carry it in their text.
            assert '"rule_id":' not in json.dumps({k: v for k, v in result["plan"].items() if k != "manual_evidence"})
            assert result == response["structuredContent"] and not response["isError"]
            assert "cut" not in result and len(result["plan_token"]) == 64
            compact = result["plan"]
            assert compact["facts"] == answers
            build_args = dict(args, plan_token=result["plan_token"], confirmed_by="Dr Example")
            spec, full = plan(data, dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                                         protocol_id=entry["id"], facts=answers))
            supplied = {src["roi"] for item in (spec or {}).get("inputs", {}).values()
                        for src in [item["source"], *item.get("alternatives", [])]
                        if src["kind"] == "supplied_rtstruct"}
            if supplied:
                build_args["rtstruct_path"] = str(write_rtstruct(real_job / "input", tmp_path / "input.dcm",
                                                                 sorted(supplied)))
            started = invoke(s, "build_targets", build_args)
            ids = dict(job_id=job, build_id=started["id"])
            build = completed(lambda name, args: invoke(s, name, args), ids)
            assert build == invoke(s, "build_status", ids)
            assert build["state"] == "complete", build.get("detail")
            for later in (compact, started["plan"], build["plan"]):  # At midnight the age changes, but not the token.
                later["currency"].pop("age_days")
            assert compact == started["plan"] == build["plan"] and build["plan_token"] == result["plan_token"]
            assert len(encode(build)) <= 60000 and "cut" not in build
            assert all(q["values"] == values[k] for k, q in compact["unknown_facts"].items())
            if answers:
                assert not compact["unknown_facts"]
            whole = {r["name"]: r for r in [*full["volumes"], *full["organs_at_risk"].values()]}
            for record in [*compact["volumes"], *compact["organs_at_risk"].values()]:
                assert {"name", "status", "state", "role", "dicom_type", "unknown_facts"} <= record.keys()
                origin = whole[record["name"]]
                assert record["state"] == origin["state"]
                assert record.get("constructibility") == origin.get("constructibility")
                for key in ("condition", "include_when"):
                    assert (key in record) == (key in origin)
                    if key in origin:
                        assert isinstance(record[key], dict)
                for rule in record.get("rules_not_executed", []):
                    assert rule["reason"] and all(", " in ref and "(" in ref for ref in rule["rule_refs"])
        print(entry["id"], *sizes)


def test_compact_clinical_fields():
    s = session()
    ref = dict(source_id="example", locator="p. 1", rule_id="r2", quote="private")
    volume = dict(PLAN["volumes"][0], variant="chosen", role="demo", dicom_type="CTV", state="value to choose",
                  constructibility="partial", effective_constructibility="partial",
                  part_of_target=dict(name="Group"), unknown_facts=["side"],
                  qualified_distances=[dict(value=[1, 3], unit="mm", qualifier="approximate")],
                  unresolved_parameters=["size"],
                  rules_not_executed=[dict(rule_refs=[ref], reason="Draw manually.")])
    conflict = dict(question="Use the left or right reading?", note="Left applies first.",
                    readings=dict(left=dict(rule_refs=[ref]), right=dict(rule_refs=volume["rule_refs"])))
    plan = dict(PLAN, volumes=[volume], unknown_facts={"side": dict(question="Side?")},
                unanswered_not_needed={"flag": dict(question="Flag?")}, source_conflicts=dict(side=conflict),
                warnings=[dict(code="example")], encoder_notes="Read this.", visual_references=["A"],
                parameter_selections={"step": 2})
    s.tools.client.plan = plan
    result = invoke(s, "plan_targets", dict(CASE, answers={}, selected_values={"step": 2}))
    compact = result["plan"]
    assert "private" not in encode(result) and "rtseg_plan_structure" in compact["details"]
    for key in ("warnings", "encoder_notes", "visual_references", "parameter_selections"):
        assert compact[key] == plan[key]
    assert compact["unanswered_not_needed"] == {"flag": dict(question="Flag?", type="boolean", kind="clinical",
                                                             values=[True, False])}
    assert compact["unresolved_parameters"] == ["size"]
    assert compact["unknown_facts"]["side"]["values"] == ["left", "right"]
    assert compact["source_conflicts"]["side"]["note"] == conflict["note"]
    assert compact["source_conflicts"]["side"]["question"] == conflict["question"]
    record, = compact["volumes"]
    for key in ("variant", "role", "dicom_type", "state", "constructibility", "effective_constructibility",
                "part_of_target", "unknown_facts", "qualified_distances", "unresolved_parameters"):
        assert record[key] == volume[key]
    assert record["rule_refs"] == ["example, p. 1 (r)"]
    rule, = record["rules_not_executed"]
    assert list(rule.values()) == ["Draw manually.", ["example, p. 1 (r2)"]]


def test_compact_citation_uses_place():
    from rtseg_mcp_server.compact import concise

    ref = dict(source_id="example", rule_id="r2", locator="uro.txt, text L144", place="Table 4")
    plain = dict(source_id="example", rule_id="r", locator="p. 1")
    assert concise({"rule_refs": [ref, plain]})["rule_refs"] == ["example, Table 4 (r2)", "example, p. 1 (r)"]


def compact_citations(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "rule_refs":
                yield from item
            else:
                yield from compact_citations(item)
    elif isinstance(value, list):
        for item in value:
            yield from compact_citations(item)


def kept_refs(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "rule_refs":
                yield from item
            elif key not in ("condition", "include_when"):
                yield from kept_refs(item)
    elif isinstance(value, list):
        for item in value:
            yield from kept_refs(item)


def without_refs(condition):
    if isinstance(condition, dict):
        return {key: without_refs(item) for key, item in condition.items() if key != "rule_refs"}
    if isinstance(condition, list):
        return [without_refs(item) for item in condition]
    return condition


def citations(refs):
    return list(dict.fromkeys(f'{ref["source_id"]}, {ref.get("place") or ref["locator"]} ({ref["rule_id"]})'
                              for ref in refs))


def test_compact_plan_keeps_full_plan_content():
    from target_planning import plan, protocols, public
    from rtseg_mcp_server.compact import compact_plan

    catalog = {entry["id"]: entry for entry in protocols(DATA)}
    cases = (
        ("prostate-nodes-nrg-2021", {"treat_pelvic_nodes": True, "clinical_pelvic_nodes": "positive"},
         {"vessel_margin": 6, "node_margin": 5}),
        ("prostate-intact-estro-acrop-2018", {}, {}),
        ("pelvic-oar-rtog-2012", {"sex": "male", "tumor_category": "GU"}, {}),
    )
    for protocol_id, facts, selected in cases:
        entry = catalog[protocol_id]
        case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0", protocol_id=protocol_id,
                    facts=facts, parameter_selections=selected)
        _, full = plan(DATA, case)
        full = public(full, False)
        compact = compact_plan(full, entry)
        questions = {q["key"]: q for q in entry["facts"]}
        whole = {record["name"]: record for record in [*full["volumes"], *full["organs_at_risk"].values()]}
        shown = {record["name"]: record for record in [*compact["volumes"], *compact["organs_at_risk"].values()]}
        assert set(shown) == set(whole)
        # 1. Every input keeps its definition_match and definition_note.
        for name, origin in whole.items():
            if "inputs_used" in origin:
                assert shown[name]["inputs_used"] == origin["inputs_used"]
        # 2. Open and not-needed questions keep type, kind, values and labels.
        for group in ("unknown_facts", "unanswered_not_needed"):
            assert set(compact.get(group, {})) == set(full.get(group, {}))
            for key, item in full.get(group, {}).items():
                got, fact = compact[group][key], questions[key]
                assert got["question"] == item["question"] and got.get("note") == item.get("note")
                assert got["type"] == fact["type"] and got["kind"] == fact.get("kind")
                assert got["values"] == ([True, False] if fact["type"] == "boolean" else fact["values"])
                labels = fact.get("labels") or {value: reading["label"]
                                                for value, reading in (fact.get("readings") or {}).items()}
                assert got.get("labels", {}) == labels
        # 3. Structures that carry common manual rules in the full plan keep them.
        for name, origin in whole.items():
            if "common_manual_rules" in origin:
                rules = shown[name]["common_manual_rules"]
                assert [(rule["reason"], rule.get("anatomy"), rule["rule_refs"]) for rule in rules] == \
                       [(rule["reason"], rule.get("anatomy"), citations(rule["rule_refs"]))
                        for rule in origin["common_manual_rules"]]
        # 4. Every manual_evidence row and every kept citation carries its rule_id.
        assert [row["rule_id"] for row in compact.get("manual_evidence", [])] == \
               [row["rule_id"] for row in full["manual_evidence"]]
        expected = {f'{ref["source_id"]}, {ref.get("place") or ref["locator"]} ({ref["rule_id"]})'
                    for ref in kept_refs(full)}
        assert [item for item in compact_citations(compact) if item not in expected] == []
        for name, origin in whole.items():
            assert shown[name]["rule_refs"] == citations(origin["rule_refs"])
            assert [(rule["reason"], rule["rule_refs"]) for rule in shown[name].get("rules_not_executed", [])] == \
                   [(rule["reason"], citations(rule["rule_refs"]))
                    for rule in origin.get("rules_not_executed", [])]
        # 5. State and constructibility are those of the full plan.
        for name, origin in whole.items():
            assert shown[name]["state"] == origin["state"]
            assert ("constructibility" in shown[name]) == ("constructibility" in origin)
            assert shown[name].get("constructibility") == origin.get("constructibility")
        # 6. The inclusion condition is the nested full-plan dict without its rule references.
        for name, origin in whole.items():
            for key in ("condition", "include_when"):
                if key in origin:
                    assert shown[name][key] == without_refs(origin[key])
                else:
                    assert key not in shown[name]


def test_small_results(monkeypatch):
    s = session()
    monkeypatch.setattr(s.tools.client, "models", lambda: [dict(name="demo"), dict(name="z" * 1000)])
    s.tools.limit = 300
    result = invoke(s, "models")
    assert result["omitted"] == 1
    assert result["models"] == [dict(name="demo", title="demo", modality="", structures="")] and "rtseg_models" in result["notice"]
    s.tools.limit = 64
    for name, args in (("plan_structure", dict(CASE, structure_name="A")), ("plan_targets", CASE),
                       ("protocol_questions", dict(protocol_id="demo")), ("protocols", {})):
        result = invoke(s, name, args, True)
        assert len(encode(result)) <= 64 and "limit" in result["error"]


def test_submission_ids_must_fit(tmp_path, monkeypatch):
    s = session(dict(RTSEG_MCP_ROOTS=str(tmp_path), RTSEG_MCP_ALLOW_SUBMIT="1", RTSEG_MCP_MAX_RESULT_CHARS="64"))
    (tmp_path / "image.dcm").write_bytes(b"synthetic")
    monkeypatch.setattr(s.tools.client, "assess", lambda _: dict(upload_id="up", series=[dict(key=k) for k in "ab"]))
    monkeypatch.setattr(s.tools.client, "submit", lambda *_: pytest.fail("unexpected submission"))
    result = invoke(s, "submit_series", dict(path=str(tmp_path), models=["demo"]), True)
    assert "limit" in result["error"]


def test_real_stdio(real_job, live_portal, tmp_path):
    supplied = write_rtstruct(real_job / "input", tmp_path / "nodes.dcm", ["SuspiciousNodes"])
    env = dict(PYTHONDONTWRITEBYTECODE="1", RTSEG_URL=live_portal, RTSEG_MCP_ROOTS=str(tmp_path))
    with subprocess.Popen([sys.executable, "rtseg_mcp.py"], env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as process:
        def exchange(line):
            process.stdin.write(line)
            process.stdin.flush()
            return json.loads(process.stdout.readline())["result"]

        def tool(name, args):
            reply = exchange(call(name, args))
            data = json.loads(reply["content"][0]["text"])
            assert not reply["isError"] and reply["structuredContent"] == data, data
            assert len(encode(data)) <= 60000 and "cut" not in data
            return data

        exchange(request("initialize", INIT))
        process.stdin.write(request("notifications/initialized", rid=None))
        catalog = tool("protocols", {})["protocols"]
        assert len(catalog) >= 7
        for entry in catalog:
            assert tool("protocol_questions", dict(protocol_id=entry["id"]))["questions"]
            assert {"up_to_date", "attention", "report_complete"} <= entry["currency"].keys()
        args = dict(job_id=real_job.name, protocol_id="prostate-nodes-nrg-2021",
                    answers=dict(treat_pelvic_nodes=True, clinical_pelvic_nodes="positive"),
                    selected_values=dict(vessel_margin=6, node_margin=5))
        preview = tool("plan_targets", args)
        name = preview["plan"]["volumes"][0]["name"]
        assert tool("plan_structure", dict(args, structure_name=name))["structure"]["name"] == name
        build = dict(args, rtstruct_path=str(supplied), confirmed_by="Dr Example", plan_token=preview["plan_token"])
        started = tool("build_targets", build)
        assert exchange(call("build_targets", build))["structuredContent"] == {"error": PREVIEW}
        ids = dict(job_id=real_job.name, build_id=started["id"])
        status = completed(tool, ids)
        assert status["state"] == "complete" and status["confirmed_by"] == "Dr Example"
        assert status["expected_plan_sha256"] == preview["plan"]["plan_sha256"]
        assert status["counts"]["partial"] == 3 and status["counts"]["manual_only"] == 1
        assert status["outcome"] == "3 contours were built. 1 structure needs manual work."
        assert all("inputs" not in row for row in status["structures"])
        original = portal.RTsegClient(live_portal).target_status(real_job.name, started["id"])
        for row, short in zip(original["structures"], status["structures"], strict=True):
            assert short["inputs_used"] == list(row["inputs"])
            assert short["unexecuted_rule_count"] == len(row["rules_not_executed"])
            detail = tool("build_status", dict(ids, structure_name=row["name"]))
            assert detail["structure"] == row and "rules_not_executed" in row
            assert any(item.get("sha256") for item in row["inputs"].values())
        path = dict(path=str(tmp_path / "result.zip"))
        verified = tool("download_targets", dict(ids, **path))
        assert verified == tool("verify_targets", path)
        assert verified["verified"]
        for key in ("currency", "warnings", "evidence_verification"):
            assert verified[key] == original["plan"][key]
        process.stdin.close()
        assert process.wait(timeout=10) == 0


def test_mcp_token_refuses_replaced_model_file(real_job, live_portal):
    from target_planning import plan

    s = session()
    s.tools.client = portal.RTsegClient(live_portal)
    protocol = "prostate-intact-estro-acrop-2018"
    answers = dict(imaging_basis="ct", acrop_2018_risk="low", dre_rectal_spread=False,
                   mri_ece="absent", mri_sv_invasion=False, low_risk_sv_policy="include",
                   anal_canal_requested=False, mri_expansion="table_1")
    args = dict(job_id=real_job.name, protocol_id=protocol, answers=answers, selected_values={})
    preview = invoke(s, "plan_targets", args)
    spec, _ = plan(DATA, dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                              protocol_id=protocol, facts=answers))
    tasks = {source["task"] for item in spec["inputs"].values()
             for source in [item["source"], *item.get("alternatives", [])] if source["kind"] == "model"}
    assert tasks
    contours = {task: (real_job / f"output/{task}_RTSTRUCT.dcm").read_bytes() for task in tasks}
    for task, data in contours.items():
        (real_job / f"output/{task}_RTSTRUCT.dcm").write_bytes(data + b"\0")
    refused = invoke(s, "build_targets", dict(args, plan_token=preview["plan_token"],
                                              confirmed_by="Dr Example"), True)
    assert refused["error"] == PREVIEW
    for task, data in contours.items():
        (real_job / f"output/{task}_RTSTRUCT.dcm").write_bytes(data)
    preview = invoke(s, "plan_targets", args)
    started = invoke(s, "build_targets", dict(args, plan_token=preview["plan_token"],
                                              confirmed_by="Dr Example"))
    ids = dict(job_id=real_job.name, build_id=started["id"])
    status = completed(lambda name, values: invoke(s, name, values), ids)
    assert status["state"] == "complete", status.get("detail")


def test_wire_limits_and_batches():
    from rtseg_mcp_server.protocol import MAX_LINE_BYTES, serve
    tools = Tools(Fake(), {})
    pending = Session(tools)
    assert pending.receive(request("ping"))["result"] == {}
    assert pending.receive(b'{"jsonrpc":"1.0","id":7,"method":"ping"}')["id"] == 7
    batch = b"[" + request("ping") + b"," + request("ping", rid=None) + b"]"
    for s in (pending, session()):
        assert s.receive(batch)["error"]["code"] == -32600
    for version in VERSIONS[:2]:
        s = session(version=version)
        assert s.receive(batch) == [s.receive(request("ping"))]
        assert s.receive(b"[" + request("ping", rid=None) + b"]") is None
    sink = io.BytesIO()
    source = io.BytesIO(b' \n{"jsonrpc":"2.0","id":9,"result":{}}\n' +
                        b" " * (MAX_LINE_BYTES * 2) + request("ping") + request("ping"))
    serve(tools, source, sink)
    invalid, pong = map(json.loads, sink.getvalue().splitlines())
    assert invalid["error"]["code"] == -32600 and pong["result"] == {}


def test_models_and_submission(tmp_path, monkeypatch):
    s = session(dict(RTSEG_MCP_ROOTS=str(tmp_path), RTSEG_MCP_ALLOW_SUBMIT="1"))
    client = s.tools.client
    catalog = [dict(name="demo", title="Synthetic shape", structures="Shape", modality="CT"),
               dict(name="other", title="Shape", modalities=["MR", "PT"])]
    monkeypatch.setattr(client, "models", lambda: catalog)
    assert invoke(s, "models", dict(query="SHAPE demo", modality="ct"))["models"] == catalog[:1]
    assert [m["name"] for m in invoke(s, "models", dict(modality="mr"))["models"]] == ["other"]
    (tmp_path / "image").write_bytes(b"synthetic")
    args = dict(path=str(tmp_path), models=["demo"])
    monkeypatch.setattr(client, "assess", lambda _: dict(upload_id="up", series=[
        dict(key="one", modality="CT"), dict(key="two", modality="MR")]))
    assert invoke(s, "submit_series", args)["job_ids"] == [JOB]
    monkeypatch.setattr(client, "upload_files", lambda *a, **kw: pytest.fail("unexpected upload"))
    assert invoke(s, "submit_series", dict(args, models=["unknown"]), True)["error"] == "Unknown or unavailable model."


def test_shortened_fields():
    from rtseg_mcp_server.results import bounded
    failure = dict(state="failed", reason="builder_failed", detail="Construction failed.")
    data = dict(DETAIL, **failure, review=REVIEW, outcome="No contour was built.", extra="x" * 60000)
    for limit in (34513, 500):
        result = bounded(data, limit, "build_status")
        assert result["cut"] and failure.items() <= result.items()
    assert "limit" in bounded(data, 64, "build_status")["error"]
    fields = dict(verified=True, path="/review", warnings=[{"code": "a"}], currency={"stale": True},
                  evidence_verification={"status": "absent"})
    for action in ("verify_targets", "download_targets"):
        result = bounded(dict(fields, extra="x" * 600), 500, action)
        assert result["cut"] and fields.items() <= result.items()
        assert "limit" in bounded(fields, 64, action)["error"]


def test_open_file_checks(tmp_path, monkeypatch):
    from rtseg_mcp_server.catalog import Refusal
    s = session(dict(RTSEG_MCP_ROOTS=str(tmp_path)))
    path = tmp_path / "archive"
    archive(path)
    monkeypatch.chdir(tmp_path)
    os.link(path, "linked")
    os.link(path, "sealed.AGE")
    assert invoke(s, "verify_targets", dict(path=str(tmp_path / "linked")))["verified"]
    for name in ("archive", str(tmp_path / "sealed.AGE"), str(path) + "\0"):
        assert invoke(s, "verify_targets", dict(path=name), True)["error"] == "Path is not allowed."
    checked = s.tools.files.file(path)
    path.unlink()
    os.mkfifo(path)
    with pytest.raises(Refusal), s.tools.files.pinned(checked):
        pytest.fail("Accepted a pipe.")


@pytest.mark.parametrize("after_link", [True, False])
def test_renamed_directory(tmp_path, monkeypatch, after_link):
    root = tmp_path / "allowed"
    folder = root / "folder"
    folder.mkdir(parents=True)
    moved = tmp_path / "moved"
    s = session(dict(RTSEG_MCP_ROOTS=str(root)))
    target, attr = (os, "link") if after_link else (s.tools.client, "download_targets")
    original = getattr(target, attr)

    def rename(*args, **kwargs):
        result = original(*args, **kwargs)
        folder.rename(moved)
        folder.mkdir()
        return result

    monkeypatch.setattr(target, attr, rename)
    args = dict(job_id=JOB, build_id=BID, path=str(folder / "out.zip"))
    assert invoke(s, "download_targets", args, True)["error"] == "Path is not allowed."
    assert not list(moved.iterdir()) and not list(folder.iterdir())


def test_size_caps_and_session_url(tmp_path, monkeypatch):
    path = tmp_path / "archive"
    archive(path)
    monkeypatch.setattr(portal, "MAX_RTSTRUCT_BYTES", 1)
    client = Fake()
    with pytest.raises(portal.ClientError):
        client.start_targets(JOB, b"{}", rtstruct=path)
    assert not client.calls
    monkeypatch.setattr(portal, "MAX_MANIFEST_BYTES", 1)
    with pytest.raises(portal.ManifestError):
        portal.verify_target_zip(path)
    calls = []

    def request_upload(method, url, **kw):
        calls.append(url)
        if url.endswith("upload-sessions"):
            return dict(session_id="a/b?#")
        if method == "PUT":
            assert kw["query"]["size"] == len(kw["body"])
            return dict(received=len(kw["body"]))
        return dict(status="ready", result={})

    monkeypatch.setattr(client, "_request", request_upload)
    session_id = portal.RTsegClient.upload_files(client, [path])
    portal.RTsegClient.assess(client, session_id, poll=0, timeout=1)
    assert len(calls) == 4 and all("a%2Fb%3F%23" in url for url in calls[1:])


@pytest.mark.parametrize("member", ["target_plan.json", "target_result.json", "target_spec.json"])
def test_target_metadata_limits(tmp_path, member, monkeypatch):
    path = tmp_path / "archive"
    archive(path)
    with zipfile.ZipFile(path) as z:
        members = {key: z.read(key) for key in z.namelist()}
    manifest = json.loads(members[portal.MANIFEST_NAME])
    members[member] += b" " * 4096
    for item in manifest["files"]:
        if item["path"] == member:
            item.update(size=len(members[member]), sha256=hashlib.sha256(members[member]).hexdigest())
    members[portal.MANIFEST_NAME] = encode(manifest)
    with zipfile.ZipFile(path, "w") as z:
        for key, content in members.items():
            z.writestr(key, content)
    monkeypatch.setattr(portal, "MAX_TARGET_JSON_BYTES", 4096)
    with pytest.raises(portal.ManifestError, match="Target metadata is too large"):
        portal.verify_target_zip(path)


def test_upload_size_on_open_file(tmp_path):
    from rtseg_mcp_server.catalog import Refusal
    root = tmp_path / "allowed"
    root.mkdir()
    image = root / "image"
    image.write_bytes(b"data")
    outside = tmp_path / "outside"
    outside.write_bytes(b"x" * 1024)

    class Swapped(portal.RTsegClient):
        def _request(self, method, path, **kw):
            assert method == "POST"
            image.unlink()
            image.symlink_to(outside)
            return dict(session_id="s", max_total_bytes=100)

    files = Tools(Fake(), dict(RTSEG_MCP_ROOTS=str(root))).files
    with pytest.raises(Refusal, match="Path is not allowed"):
        Swapped("http://127.0.0.1").upload_files([image], open_file=files.open_upload)


def test_real_models_fit_default_limit(portal, monkeypatch):
    monkeypatch.setattr(portal, "REMOTE_GPU_TASKS", set())
    catalog = portal.tasks()["tasks"]
    s = session()
    monkeypatch.setattr(s.tools.client, "models", lambda: catalog)
    result = invoke(s, "models")
    assert "cut" not in result and len(encode(result)) <= 60000
    assert [item["name"] for item in result["models"]] == [task["name"] for task in catalog]
    assert all(item["title"] for item in result["models"])


def test_digest_sent_and_spent(monkeypatch):
    s = session()
    args = preview(s)
    invoke(s, "build_targets", args)
    body = json.loads(s.tools.client.calls[-2][2]["body"])
    assert body["expected_plan_sha256"] == PLAN["plan_sha256"]
    assert body["confirmed_by"] == args["confirmed_by"]
    assert invoke(s, "build_targets", args, True)["error"] == PREVIEW
    args = preview(s)
    changed = "The plan changed after the preview. Preview it again."

    def refuse(*args, **kwargs):
        raise portal.ClientError("rejected", 409, {"detail": changed})

    monkeypatch.setattr(s.tools.client, "start_targets", refuse)
    assert invoke(s, "build_targets", args, True)["error"] == changed
    assert invoke(s, "build_targets", args, True)["error"] == PREVIEW
    args = preview(s)
    s.tools.limit = 64
    error = invoke(s, "build_targets", args, True)
    assert error["error"] == PREVIEW and len(encode(error)) <= 64


def test_running_build_has_no_outcome_count():
    from rtseg_mcp_server import check_build
    counts = dict(complete=0, partial=0, manual_only=3, not_constructed=0)
    for state in ("queued", "running"):
        assert check_build(dict(state=state, counts=counts))["outcome"] == "The build has not finished."
    assert check_build(dict(state="complete", counts=counts))["outcome"] == "No contour was built. 3 structures need manual work."


@pytest.mark.parametrize("status,detail,expected", [
    (404, "Job not found", dict(error="Job not found")),
    (404, "Data not found or expired", dict(error="Data not found or expired")),
    (409, "Targets require a completed segmentation job", dict(error="Targets require a completed segmentation job")),
    (429, "Target queue full", dict(error="Target queue full")),
    (400, "unsupported_transfer_syntax",
     dict(error="The portal rejected the request.", reason="unsupported_transfer_syntax")),
    (409, dict(kind="model_rtstruct", task="total", reason="missing_rtstruct"),
     dict(error="The portal rejected the request.", kind="model_rtstruct", task="total", reason="missing_rtstruct")),
    (400, "Path /private/x.dcm", dict(error="The portal rejected the request.")),
    (400, dict(reason="Path /private/x.dcm", task="/private"), dict(error="The portal rejected the request."))])
def test_a_rejected_request_tells_the_reason(status, detail, expected):
    s = session()
    s.tools.client.failure = portal.ClientError("private", status, {"detail": detail})
    assert invoke(s, "builds", dict(job_id=JOB), True) == expected


def test_models_that_cannot_run_are_marked_and_listed_last(monkeypatch):
    s = session()
    monkeypatch.setattr(s.tools.client, "models", lambda: [
        dict(name="off", modality="CT", enabled=False), dict(name="on", modality="CT", enabled=True)])
    models = invoke(s, "models")["models"]
    assert [(m["name"], m.get("available")) for m in models] == [("on", None), ("off", False)]


@pytest.mark.parametrize("change", ["protocol", "question"])
def test_a_build_stays_readable_after_its_protocol_changed(monkeypatch, change):
    s = session()
    plan = dict(PLAN, unknown_facts={"dropped": dict(question="Dropped?", blocks=["A"])})
    monkeypatch.setattr(s.tools.client, "target_status", lambda *a: dict(DETAIL, plan=plan))
    if change == "protocol":
        monkeypatch.setattr(s.tools.client, "protocols", lambda *a: [])
    result = invoke(s, "build_status", dict(job_id=JOB, build_id=BID))
    assert result["counts"] == COUNTS and result["plan"]["unknown_facts"] == plan["unknown_facts"]
