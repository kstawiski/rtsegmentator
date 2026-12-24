"""Invented shapes only. No clinical rules or patient data."""
import json
import os
from pathlib import Path
import subprocess
import sys

from jsonschema import Draft202012Validator, FormatChecker, ValidationError
import pydicom
import pytest

from guideline_registry import currency_state, resolve, validate_protocol
from guideline_registry.conditions import evaluate
from guideline_registry.protocol_schema import check_schema, read_json
from target_engine.spec import spec_hash, validate_spec
from test_target_export import synthetic_mask


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/fixtures/guideline_protocols"
SOURCES = read_json(DATA / "sources.json")
TOPICS = read_json(DATA / "topics.json")
VOCAB = read_json(DATA / "facts.json")


def schema(name, value):
    if name == "target-plan":
        check_schema(value, name)
    definition = read_json(ROOT / f"schemas/{name}-1.0.schema.json")
    Draft202012Validator.check_schema(definition)
    Draft202012Validator(definition, format_checker=FormatChecker()).validate(value)


def protocol(name="switch"):
    return read_json(DATA / f"protocols/synthetic-{name}.json")


def validate(p):
    return validate_protocol(p, SOURCES, TOPICS, VOCAB, DATA / "rules")


def case(**fields):
    return dict(read_json(DATA / "case.json"), **fields)


def pattern(**fields):
    return dict(schema="rtsegmentator.clinical-facts", schema_version="1.0",
                topic="synthetic-topic", facts=dict(colour="red"), **fields)


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.delenv("GUIDELINE_WATCH_REPORT", raising=False)
    monkeypatch.chdir(tmp_path)


def states():
    return currency_state("2005-04-02", data=DATA)


def test_schemas_and_index():
    schema("guideline-sources", SOURCES)
    schema("guideline-topics", TOPICS)
    for p, f in [(protocol(), case()), (protocol("pattern"), pattern())]:
        schema("guideline-protocol", p)
        schema("clinical-facts", f)
        validate(p)
        spec, plan = resolve(p, f, SOURCES, states())
        schema("target-spec", spec)
        schema("target-plan", plan)
        assert plan["spec_sha256"] == spec_hash(spec)


@pytest.mark.parametrize("value,status", [(True, "included"), (False, "excluded"),
                                          ("unknown", "unresolved"), (None, "unresolved")])
def test_decisions(value, status):
    f = case(facts={} if value is None else {"enabled": value}, basis={})
    spec, plan = resolve(protocol(), f, SOURCES, states())
    full, partial, manual = plan["volumes"]
    assert {v["status"] for v in plan["volumes"]} == {status}
    assert full["facts_used"] == {"enabled": "unknown" if value is None else value}
    assert full["unknown_facts"] == (["enabled"] if status == "unresolved" else [])
    assert manual["constructibility"] == "none" and manual["outputs"] == []
    # An excluded or undecided structure carries no manual work; an included one keeps its rules.
    assert partial["rules_not_executed"] == (protocol()["volumes"][1]["rules_not_executed"]
                                             if status == "included" else [])
    assert {w["code"] for w in plan["warnings"]} == {
        "source_superseded", "topic_check_stale", "screening_behind_check",
        "newer_current_source", "unscreened_candidates", "strategies_changed",
        "index_pages_changed", "evidence_verification_absent"}
    assert plan["source"]["superseded_by"] == ["synthetic-new"]
    assert plan["source"]["doi"] == SOURCES[0]["doi"]
    assert plan["source"]["pmid"] == SOURCES[0]["pmid"]
    assert plan["currency"] == states()[0]
    structures = spec["structures"]
    assert [s["name"] for s in structures] == (
        ["Shape", "Trimmed", "Sample"] if value is True else ["Sample"])
    assert structures[-1]["dicom_type"] == "ORGAN"
    assert structures[-1]["steps"][0]["inputs"] == ["sample"]


def test_three_valued_conditions():
    known = {"known": "a"}
    compare = {"equals": {"fact": "b", "value": True}}
    includes = {"includes": {"fact": "tags", "value": "x"}}
    assert evaluate({"not": known}, {}) == (None, {"a"})
    assert evaluate({"not": compare}, {"b": "unknown"}) == (None, {"b"})
    assert evaluate({"all": [known, compare]}, {"a": False}) == (None, {"b"})
    assert evaluate({"all": [known, compare]}, {"b": False}) == (False, set())
    assert evaluate({"any": [known, includes]}, {"tags": ["x"]}) == (True, set())
    assert evaluate({"any": [known, includes]}, {"tags": []}) == (None, {"a"})
    assert evaluate({"not": {"any": [known, includes]}}, {}) == (None, {"a", "tags"})


def test_inherited_selections_and_provenance():
    spec, plan = resolve(protocol(), case(parameter_selections={}), SOURCES, states())
    first, second, child1, child2, _ = spec["structures"]
    assert [s["steps"][0]["margin_mm"] for s in (first, second)] == [1, 2]
    assert [s["steps"][0]["inputs"] for s in (child1, child2)] == [["Shape_a1"], ["Shape_a2"]]
    for v in plan["volumes"][:2]:
        assert [o["alternative_of"] for o in v["outputs"]] == [v["name"]] * 2
        assert [o["parameters"] for o in v["outputs"]] == [dict(size=1), dict(size=2)]
    assert {r["rule_id"] for r in first["rule_refs"]} == {"switch", "grow"}
    validate_spec(spec)


def test_combinations_range_and_limit():
    p = protocol("pattern")
    fresh = currency_state("2005-04-01", data=DATA)
    spec, plan = resolve(p, pattern(), SOURCES, fresh)
    assert {w["code"] for w in plan["warnings"]} == {"screening_behind_check", "unscreened_candidates", "strategies_changed",
                                                     "index_pages_changed", "evidence_verification_absent"}
    assert len(spec["structures"]) == 4
    assert [o["parameters"] for o in plan["volumes"][0]["outputs"]] == [
        {"depth": d, "size": s} for d in (0, 1) for s in (1, 2)]
    assert plan["volumes"][1]["unresolved_parameters"] == ["amount"]
    spec, plan = resolve(p, pattern(), SOURCES, fresh, max_combinations=3)
    assert spec is None and plan["spec_sha256"] is None
    assert plan["volumes"][0]["unresolved_parameters"] == ["depth", "size"]
    schema("target-plan", plan)
    for amount in (2, 3.5, 4):
        spec, plan = resolve(p, pattern(parameter_selections=dict(amount=amount)), SOURCES, fresh)
        assert spec["structures"][-1]["steps"][0]["margin_mm"] == amount
    for bad in (dict(amount=4.1), dict(size=3), dict(size=True), dict(other=1)):
        with pytest.raises(ValueError):
            resolve(p, pattern(parameter_selections=bad), SOURCES, fresh)


def test_excluded_dependency():
    p = protocol()
    condition = p["volumes"][1]["include_when"]
    p["volumes"][1]["include_when"] = {"not": condition, "rule_refs": condition["rule_refs"]}
    spec, plan = resolve(p, case(facts=dict(enabled=False)), SOURCES, states())
    assert [s["name"] for s in spec["structures"]] == ["Sample"]
    assert plan["volumes"][1]["status"] == "excluded"
    assert plan["volumes"][1]["reason"] == "all_operands_excluded"


@pytest.mark.parametrize("change", [
    lambda p: p["facts"]["enabled"].pop("rule_refs"),
    lambda p: p["volumes"][0].pop("rule_refs"),
    lambda p: p["volumes"][0]["steps"][0].pop("rule_refs"),
    lambda p: p["volumes"][0]["include_when"].pop("rule_refs"),
    lambda p: p["parameters"]["size"].update(rule_refs=[]),
    lambda p: p["anatomy"]["seed"].pop("rule_refs"),
    lambda p: p["organs_at_risk"]["sample"].pop("rule_refs"),
    lambda p: p["parameters"]["size"].update(default=1),
    lambda p: p["volumes"][0]["include_when"].update(code="false"),
])
def test_malformed_protocol_schema(change):
    p = protocol()
    change(p)
    with pytest.raises(ValueError):
        validate(p)
    with pytest.raises(ValidationError):
        schema("guideline-protocol", p)


@pytest.mark.parametrize("change,reason", [
    (lambda p: p["volumes"][0]["steps"][0].update(id="Dot"), "shadows structure"),
    (lambda p: p.update(topic="absent"), "unknown index"),
    (lambda p: p.update(source_id="absent"), "unknown index"),
    (lambda p: p["facts"]["enabled"].update(question="Other?"), "vocabulary"),
    (lambda p: p["volumes"][0]["include_when"]["equals"].update(fact="missing"), "unknown fact"),
    (lambda p: p["volumes"][0]["include_when"]["equals"].update(value="yes"), "invalid boolean"),
    (lambda p: p["volumes"][0]["rule_refs"][0].update(quote="Absent"), "quote not found"),
    (lambda p: p["anatomy"]["seed"]["rule_refs"][0].update(rule_id="missing"), "unknown rule"),
    (lambda p: p["volumes"][2]["rules_not_executed"][0]["rule_refs"][0].update(
        source_id="synthetic-new"), "outside protocol"),
    (lambda p: p["parameters"]["size"].update(options=[1, 22]), "numbers absent"),
    (lambda p: p["volumes"][1]["steps"][0]["margin_mm"].update(value=0.1), "numbers absent"),
    (lambda p: p["parameters"].update(extra=p["parameters"]["size"]), "unused parameters"),
    (lambda p: p["facts"].update(colour=dict(VOCAB["colour"], rule_refs=p["volumes"][0]["rule_refs"])),
     "unused facts"),
    (lambda p: p["volumes"][0]["steps"][0].update(inputs=["Trimmed"]), "cycle"),
    (lambda p: p["volumes"][0]["steps"][0].update(inputs=["absent"]), "unknown or forward"),
])
def test_invalid_protocol(change, reason):
    p = protocol()
    change(p)
    with pytest.raises(ValueError, match=reason):
        validate(p)


@pytest.mark.parametrize("change", [
    dict(name="identifier"), dict(date_of_birth="date"), dict(record_number=123),
    dict(topic="synthetic-topic"), dict(declarations=dict(seed=dict(status="failed"))),
    dict(facts=dict(enabled=1)), dict(declarations=dict(seed=dict(status="segmented", basis="test"))),
])
def test_closed_facts_schema(change):
    f = case(**change)
    with pytest.raises(ValidationError):
        schema("clinical-facts", f)
    with pytest.raises(ValueError):
        resolve(protocol(), f, SOURCES, states())


def test_fact_domains():
    for values in (dict(shapes="circle"), dict(shapes=["square", "square"]),
                   dict(shapes=["bad"]), dict(colour="yellow"), dict(patient_id="x")):
        f = pattern()
        f["facts"] = values
        with pytest.raises(ValueError):
            resolve(protocol("pattern"), f, SOURCES, states())


def cli(*args):
    return subprocess.run([sys.executable, ROOT / "plan_targets.py", "--data-dir", DATA, *args],
                          capture_output=True, text=True, check=True)


def test_commands_and_empty_plan(tmp_path):
    assert "Validated 3 protocols" in cli("validate", "--rules-dir", DATA / "rules").stdout
    listing = cli("list").stdout
    assert "synthetic-switch\tsynthetic-topic\tsynthetic-old\tsuperseded" in listing
    assert "Is the switch on?" in listing
    path = tmp_path / "case.json"
    f = pattern(parameter_selections={"amount": 2}, declarations={
        "seed": {"basis": "synthetic", "status": "anatomically_absent"}})
    args = ("--protocol", "synthetic-pattern", "--facts", path, "--output-dir", tmp_path)
    path.write_text(json.dumps(f))
    cli(*args)
    assert not (tmp_path / "target_declarations.json").exists()
    assert read_json(tmp_path / "target_spec.json")["declarations"] == {"seed": "anatomically_absent"}
    assert read_json(tmp_path / "target_plan.json")["declarations"] == f["declarations"]
    f["facts"] = {}
    path.write_text(json.dumps(f))
    assert "No structures" in cli(*args).stderr
    assert not (tmp_path / "target_spec.json").exists()
    assert read_json(tmp_path / "target_plan.json")["spec_sha256"] is None


@pytest.mark.parametrize("absent", [True, False])
def test_cli_checked_rtstruct_and_repeatability(synthetic_ct, tmp_path, absent):
    data = case()
    if absent:
        data["declarations"]["sample"] = dict(status="anatomically_absent", basis="synthetic-42")
    path = tmp_path / "facts.json"
    path.write_text(json.dumps(data))
    args = ("--protocol", "synthetic-switch", "--facts", path,
            "--output-dir", tmp_path, "--today", "2005-04-02")
    run = cli(*args)
    assert "superseded" in run.stderr and "stale" in run.stderr
    spec_path = tmp_path / "target_spec.json"
    plan_path = tmp_path / "target_plan.json"
    raw = spec_path.read_bytes(), plan_path.read_bytes()
    cli(*args)
    assert raw == (spec_path.read_bytes(), plan_path.read_bytes())
    model = synthetic_mask(tmp_path)
    masks = tmp_path / "masks.json"
    masks.write_text(json.dumps({"total": {"liver": str(model)}}))
    run = subprocess.run([sys.executable, ROOT / "build_targets.py", "--spec", spec_path,
                          "--dicom", synthetic_ct, "--model-input", model, "--masks-json", masks,
                          "--output-dir", tmp_path], capture_output=True, text=True, check=True)
    gate = json.loads(run.stdout.splitlines()[-1])
    assert gate["valid"] and gate["rois"] == (2 if absent else 3)
    assert all(v["roundtrip_dice"] == 1 for v in gate["physical_roundtrip"].values())
    rt = pydicom.dcmread(tmp_path / "targets.rtstruct.dcm")
    names = {"Shape", "Trimmed"} if absent else {"Shape", "Trimmed", "Sample"}
    assert {r.ROIName for r in rt.StructureSetROISequence} == names
    result = read_json(tmp_path / "target_result.json")
    schema("target-result", result)
    if absent:
        assert result["inputs"]["sample"]["status"] == "anatomically_absent"
        assert "synthetic-42" not in spec_path.read_text() + json.dumps(result)
    assert result["spec_sha256"] == read_json(plan_path)["spec_sha256"]
    for item, original in zip(result["structures"], read_json(spec_path)["structures"], strict=True):
        assert item["outcome"] == ("constructed" if item["name"] in names else "not_constructed")
        assert item["rule_refs"] == original["rule_refs"]
        assert item["annotations"] == original["annotations"]
    for roi in rt.StructureSetROISequence:
        assert "Unverified (absent)" in roi.ROIDescription
        assert roi.ROIDescription.startswith("Partial") == (roi.ROIName == "Trimmed")
    assert result["structures"][1]["annotations"]["constructibility"] == "partial"
    refs = result["structures"][0]["rule_refs"]
    assert refs == read_json(plan_path)["volumes"][0]["rule_refs"]
    assert protocol()["volumes"][0]["rule_refs"][0] in refs


def test_nested_conditions_and_reserved_names():
    p = protocol()
    v = p["volumes"][0]
    ref = v["rule_refs"]
    v["include_when"] = {"all": [
        {"known": "enabled", "rule_refs": ref},
        {"not": v["include_when"], "rule_refs": ref},
    ], "rule_refs": ref}
    p["organs_at_risk"]["sample"]["name"] = "Shape_a1"
    with pytest.raises(ValueError, match="collision"):
        validate(p)
    p["organs_at_risk"]["sample"]["name"] = "Sample"
    spec, plan = resolve(p, case(facts={"enabled": False}, parameter_selections={}), SOURCES, states())
    assert [s["name"] for s in spec["structures"]] == ["Shape_a1", "Shape_a2", "Sample"]
    assert plan["volumes"][1]["status"] == "excluded"
    assert "trim" in {r["rule_id"] for r in plan["volumes"][1]["rule_refs"]}
    v["include_when"]["all"][0].pop("rule_refs")
    with pytest.raises(ValueError, match="rule_refs"):
        validate(p)


def test_unsigned_offset():
    p = protocol()
    step = p["volumes"][1]["steps"][0]
    step.pop("margin_mm")
    clause = "Shift left by 1,50 mm."
    step["rule_refs"][0]["quote"] = "Set the left border. " + clause
    step.update(op="limit_extent", inputs=["Shape", "seed"], border="left", border_clause="left",
                landmark="centroid", offset=dict(toward="left", value=1.5, unit="mm",
                                                clauses=[clause], rule_refs=step["rule_refs"]))
    validate_protocol(p, SOURCES, TOPICS, VOCAB)
    for change in [dict(value=-1.5), dict(value=5), dict(toward="superior")]:
        step["offset"].update(value=1.5, toward="left")
        step["offset"].update(change)
        with pytest.raises(ValueError):
            validate_protocol(p, SOURCES, TOPICS, VOCAB)


def test_empty_manual_protocol():
    p = protocol()
    p.update(volumes=p["volumes"][2:], anatomy={}, organs_at_risk={}, parameters={})
    validate(p)
    spec, plan = resolve(p, case(parameter_selections={}), SOURCES, states())
    assert spec is None
    assert plan["volumes"][0]["status"] == "included"
    assert plan["volumes"][0]["outputs"] == []


def test_external_vocabulary_and_type_mismatches():
    with pytest.raises(ValueError, match="vocabulary"):
        resolve(protocol(), case(), SOURCES, states(), vocabulary={})
    p = protocol("pattern")
    condition = p["volumes"][0]["include_when"]["any"][1]
    condition["includes"]["fact"] = "colour"
    with pytest.raises(ValueError, match="invalid operator"):
        validate(p)
    with pytest.raises(ValueError, match="expected object"):
        resolve([], case(), SOURCES, states())


@pytest.mark.parametrize("quote,value", [
    ("In Table 2 (2024), stage T3 got 5 mm.", 2024),
    ("Deliver 50 Gy [ref 12].", 50), ("From L4-L5 inferiorly.", 5),
    ("Per RTOG-0534, shift posteriorly.", 534), ("See Appendix 1e2 here.", 100),
    ("Expand the shape by 1 cm.", 1), ("Expand the shape by 1,5 mm.", 5),
])
def test_incidental_numbers(quote, value):
    p = protocol()
    distance = p["volumes"][1]["steps"][0]["margin_mm"]
    distance.update(value=value, clauses=[quote])
    distance["rule_refs"][0]["quote"] = quote
    with pytest.raises(ValueError, match="Trimmed.trim.margin_mm"):
        validate_protocol(p, SOURCES, TOPICS, VOCAB)


@pytest.mark.parametrize("text", ["0.5–1", "0,5 to 1", "0.5-1", "0.5 cm - 1"])
def test_printed_ranges(text):
    p = protocol()
    param = p["parameters"]["size"]
    param.update(unit="cm", options=[0.5, 1], clauses=[text + " cm"])
    param["rule_refs"][0]["quote"] = f"Expand the shape by {text} cm."
    with pytest.raises(ValueError, match="range parameter"):
        validate_protocol(p, SOURCES, TOPICS, VOCAB)
    options = param.pop("options")
    param["range"] = dict(min=0.5, max=1)
    spec, _ = resolve(p, case(parameter_selections=dict(size=0.7)), SOURCES, states())
    assert spec["structures"][0]["steps"][0]["margin_mm"] == 7
    step = p["volumes"][1]["steps"][0]
    for value in options:
        step["margin_mm"] = dict(unit="cm", value=value, clauses=param["clauses"], rule_refs=param["rule_refs"])
        with pytest.raises(ValueError, match="range must be encoded as a range parameter"):
            validate_protocol(p, SOURCES, TOPICS, VOCAB)
    step["margin_mm"] = 1
    with pytest.raises(ValueError):
        validate_protocol(p, SOURCES, TOPICS, VOCAB)


@pytest.mark.parametrize("op", ["expand", "contract"])
def test_directional_distances(op):
    p = protocol()
    step = p["volumes"][1]["steps"][0]
    step.pop("margin_mm")
    step["op"] = op
    step["rule_refs"] = [dict(step["rule_refs"][0], quote="Trim the shape.")]
    for field in ("left", "right", "superior", "inferior", "anterior"):
        step[field + "_mm"] = dict(zero="not_stated", rule_refs=step["rule_refs"])
    verb = "Extend" if op == "expand" else "Trim"
    ref = dict(step["rule_refs"][0], quote=f"{verb} 0,29‑cm posteriorly only.")
    step["posterior_mm"] = dict(value=0.29, unit="cm", clauses=[ref["quote"]], rule_refs=[ref])
    spec, _ = resolve(p, case(), SOURCES, states())
    actual = spec["structures"][1]["steps"][0]
    assert actual["posterior_mm"] == 2.9 and actual["left_mm"] == 0
    for quote in (f"{verb} 0.29 cm anteriorly.", f"{verb} 0.29 cm anteriorly, 1 cm posteriorly."):
        ref["quote"] = quote
        step["posterior_mm"]["clauses"] = [quote]
        with pytest.raises(ValueError, match="posterior_mm.*anteriorly"):
            validate_protocol(p, SOURCES, TOPICS, VOCAB)
    step["posterior_mm"] = {"parameter": "size"}
    with pytest.raises(ValueError, match="posterior_mm"):
        validate_protocol(p, SOURCES, TOPICS, VOCAB)
    margin = "Expand the shape by 1 mm."
    p["volumes"][0]["steps"][0]["margin_mm"] = dict(value=1, unit="mm", clauses=[margin],
                                                    rule_refs=[dict(step["rule_refs"][0], quote=margin)])
    p["parameters"]["size"]["rule_refs"][0]["quote"] = f"Dorsal choices are 1 mm or 2 mm, {verb} the target."
    p["parameters"]["size"]["clauses"] = ["Dorsal choices are 1 mm or 2 mm"]
    validate_protocol(p, SOURCES, TOPICS, VOCAB)


def test_step_evidence():
    p = protocol()
    step = p["volumes"][1]["steps"][0]
    step.pop("margin_mm")
    step.update(op="limit_extent", border="superior", border_clause="Trim",
                landmark="centroid", inputs=["Shape", "seed"])
    with pytest.raises(ValueError, match="border.*Trim.*direction"):
        validate(p)
    step["rule_refs"][0]["quote"] = "Shift 1,5\u00a0mm cephalad."
    step["border_clause"] = "cephalad"
    step["offset"] = dict(value=1.5, unit="mm", toward="superior", clauses=["1,5 mm cephalad"],
                          rule_refs=step["rule_refs"])
    with pytest.raises(ValueError, match="border.*cephalad.*missing direction superior"):
        validate_protocol(p, SOURCES, TOPICS, VOCAB)
    step["rule_refs"][0]["quote"] = "Superior border. " + step["rule_refs"][0]["quote"]
    step["border_clause"] = "Superior border"
    validate_protocol(p, SOURCES, TOPICS, VOCAB)
    step.pop("offset")
    step.pop("rule_refs")
    with pytest.raises(ValueError, match="rule_refs"):
        validate_protocol(p, SOURCES, TOPICS, VOCAB)


def test_nested_rule_evidence(tmp_path):
    import shutil
    rules = tmp_path / "rules"
    shutil.copytree(DATA / "rules", rules)
    path = rules / "supplement.json"
    p = protocol()
    ref = p["organs_at_risk"]["sample"]["rule_refs"][0]
    def check():
        validate_protocol(p, SOURCES, TOPICS, VOCAB, rules)
    original = "Expand 5–7 mm around the ‘café’ ﬁeld — don’t shrink"
    record = dict(rule_id="copy", alternatives=[dict(boundaries=[dict(
        instruction=dict(quote=original, locator=ref["locator"]))])])
    path.write_text(json.dumps([record]))
    ref["quote"] = "Ex\u00adpand 5-7 mm around the 'cafe\u0301' field - don't shrink"
    check()
    ref["quote"] = "Expand"
    with pytest.raises(ValueError, match="quote not found"):
        check()
    record["instruction"] = dict(quote="Expand", locator=ref["locator"])
    path.write_text(json.dumps([record]))
    check()
    assert resolve(p, case(), SOURCES, states())[1]["evidence_verification"]["status"] == "absent"
    resolve(p, case(), SOURCES, states(), rules_dir=rules)
    p["volumes"][0]["steps"][0]["rule_refs"][0]["locator"] = "BOGUS PAGE 999"
    with pytest.raises(ValueError, match="locator"):
        check()
    for bad in ("{", "{}", "[{}]", '[{"rule_id":"grow"}]', '[{"rule_id":"copy","quote":2}]'):
        path.write_text(bad)
        with pytest.raises(ValueError, match="supplement.json"):
            check()
    (rules / "rule_sources.json").write_text("[]")
    with pytest.raises(ValueError, match="rule_sources.json"):
        check()
    for sources, topics in ((SOURCES * 2, TOPICS), (SOURCES, TOPICS * 2)):
        with pytest.raises(ValueError, match="duplicate"):
            validate_protocol(protocol(), sources, topics, VOCAB)


def always(entry):
    return dict(always=True, rule_refs=entry["rule_refs"])


@pytest.mark.parametrize("op,operands,kept", [
    ("union", ["Shape", "sample"], ["sample"]),
    ("subtract", ["sample", "Shape"], ["sample"]),
    ("preserve", ["Shape", "seed"], []),
    ("union", ["Shape"], []), ("preserve", ["Shape", "Shape"], []),
    ("subtract", ["Shape", "sample"], []),
    ("intersection", ["Shape", "seed"], []),
    ("union", ["Dot", "seed"], None),
])
def test_operand_policy(op, operands, kept):
    p = protocol()
    shape, trim, dot = p["volumes"]
    trim["include_when"] = always(trim)
    dot["include_when"] = always(dot)
    trim["steps"] = [dict(id="combine", op=op, inputs=operands, rule_refs=trim["rule_refs"])]
    spec, plan = resolve(p, case(facts={"enabled": False}, parameter_selections={}), SOURCES, states())
    schema("target-plan", plan)
    decision = plan["volumes"][1]
    if kept is None:
        assert decision["status"] == "blocked" and decision["blocked_by"] == [operands[0]]
    else:
        assert decision["dropped_operands"] == ["Shape"]
        if not kept:
            assert decision["status"] == "excluded"
            assert decision["reason"] == ("all_operands_excluded" if set(operands) == {"Shape"}
                                          else "empty_after_exclusions")
        else:
            assert decision["status"] == "included"
            step = spec["structures"][0]["steps"][0]
            assert step["inputs"] == kept and step["op"] == "union"
    if "Shape" in operands:
        assert shape["rule_refs"][0] not in decision["rule_refs"]
        _, plan = resolve(p, case(facts={}, basis={}), SOURCES, states())
        assert plan["volumes"][1]["status"] == "unresolved"
        assert plan["volumes"][1]["unknown_facts"] == ["enabled"]


def test_mixed_parameters_and_dependency_refs():
    p = protocol("pattern")
    first, second = p["volumes"]
    second["steps"][0]["inputs"] = ["Pattern"]
    third = dict(second, name="Third", steps=[dict(id="copy", op="union", inputs=["Adjusted"],
                                                 rule_refs=second["rule_refs"])])
    p["volumes"].append(third)
    spec, plan = resolve(p, pattern(), SOURCES, states(), max_combinations=3)
    assert spec is None
    for item in plan["volumes"][1:]:
        assert item["status"] == "unresolved"
        assert item["unresolved_parameters"] == ["amount", "depth", "size"]
        assert first["steps"][0]["rule_refs"][0] in item["rule_refs"]


def variant_protocol():
    p = protocol()
    v = p["volumes"][0]
    branch = {k: v.pop(k) for k in ["steps", "constructibility", "rules_not_executed"]}
    v["variants"] = [dict(branch, id="on", when=v["include_when"], rule_refs=v["rule_refs"])]
    v["include_when"] = always(v)
    p["volumes"][1]["include_when"] = always(v)
    p["organs_at_risk"]["sample"]["include_when"] = v["variants"][0]["when"]
    return p


@pytest.mark.parametrize("enabled,status,organ", [
    (True, "included", "included"), (False, "no_applicable_rule", "excluded"),
    ("unknown", "unresolved", "unresolved"),
])
def test_variant_and_organ_decisions(enabled, status, organ):
    p = variant_protocol()
    validate(p)
    spec, plan = resolve(p, case(facts=dict(enabled=enabled)), SOURCES, states())
    schema("target-plan", plan)
    base, derived, _ = plan["volumes"]
    assert base["status"] == status
    assert plan["organs_at_risk"]["sample"]["status"] == organ
    if enabled is True:
        assert base["variant"] == "on" and derived["status"] == "included"
    elif enabled is False:
        assert spec is None and derived["status"] == "blocked"
    else:
        assert base["unknown_facts"] == derived["unknown_facts"] == ["enabled"]
        assert spec is None


def test_variant_overlap_and_validation():
    p = variant_protocol()
    variants = p["volumes"][0]["variants"]
    variants.append(dict(variants[0], id="other", when=always(variants[0])))
    with pytest.raises(ValueError, match="multiple true"):
        resolve(p, case(), SOURCES, states())
    with pytest.raises(ValueError, match="on.*other.*enabled.*True"):
        validate(p)
    variants[1]["steps"] = [dict(variants[0]["steps"][0], inputs=["missing"])]
    with pytest.raises(ValueError, match="unknown or forward"):
        validate(p)


def test_organ_key():
    p = protocol()
    step = p["volumes"][0]["steps"][0]
    step["inputs"] = ["Sample"]
    with pytest.raises(ValueError, match="organ input key"):
        validate(p)
    step["inputs"] = ["sample"]
    del p["anatomy"]["seed"]
    _, plan = resolve(p, case(), SOURCES, states())
    definition = p["organs_at_risk"]["sample"]["rule_refs"][0]
    assert definition in plan["organs_at_risk"]["sample"]["rule_refs"]
    assert "sample" in plan["volumes"][0]["inputs_used"]
    assert definition not in plan["volumes"][0]["rule_refs"]


def test_condition_properties():
    import random
    rng = random.Random(101)

    def formula(depth):
        if depth and rng.randrange(3):
            op = rng.choice(["not", "all", "any"])
            return {op: formula(depth-1) if op == "not" else [formula(depth-1) for _ in range(3)]}
        return rng.choice([{"always": True}, {"known": "a"}, {"known": "tags"},
                           {"equals": {"fact": "a", "value": False}},
                           {"equals": {"fact": "b", "value": "red"}},
                           {"includes": {"fact": "tags", "value": "x"}}])

    def independent(expr, facts):
        # Ordered three-valued lattice: false < unknown < true.
        (op, arg), = expr.items()
        if op == "always":
            return 1, set()
        if op == "not":
            score, unknown = independent(arg, facts)
            return -score, unknown
        if op in ("all", "any"):
            results = [independent(child, facts) for child in arg]
            value = (min if op == "all" else max)(x for x, _ in results)
            return value, set() if value else set.union(*(u for _, u in results))
        key = arg if op == "known" else arg["fact"]
        if key not in facts or facts[key] == "unknown":
            return 0, {key}
        ok = op == "known" or (facts[key] == arg["value"] if op == "equals"
                               else arg["value"] in facts[key])
        return (1 if ok else -1), set()

    for _ in range(2000):
        expr = formula(4)
        facts = dict(a=rng.choice([True, False, "unknown"]), b=rng.choice(["red", "blue", "unknown"]),
                     tags=rng.choice([[], ["x"], "unknown"]))
        score, unknown = independent(expr, facts)
        expected = ({-1: False, 0: None, 1: True}[score], unknown)
        assert evaluate(expr, facts) == expected
        assert evaluate(expr, {k: v for k, v in facts.items() if v != "unknown"}) == expected


def test_unavailable_anatomy():
    p = protocol()
    missing = dict(p["anatomy"]["seed"], definition_match="unavailable")
    p["anatomy"]["dot"] = missing
    with pytest.raises(ValidationError):
        schema("guideline-protocol", p)
    del missing["source"], missing["alternatives"]
    with pytest.raises(ValueError, match="missing from rules_not_executed"):
        validate(p)
    p["volumes"][2]["rules_not_executed"][0]["anatomy"] = "dot"
    validate(p)
    spec, plan = resolve(p, case(), SOURCES, states())
    schema("target-plan", plan)
    assert missing["required"] is True
    assert "dot" in plan["visual_references"] and "dot" not in spec["inputs"]
    p["volumes"][0]["steps"][0]["inputs"] = ["dot"]
    with pytest.raises(ValueError, match="unavailable anatomy"):
        validate(p)


def test_effective_constructibility_diamond():
    p = protocol()
    p["anatomy"]["seed"]["definition_match"] = "approximation"
    with pytest.raises(ValueError, match="approximation"):
        validate(p)
    shape, trim, dot = p["volumes"]
    shape.update(constructibility="partial", rules_not_executed=dot["rules_not_executed"])
    trim.update(constructibility="full", rules_not_executed=[])
    p["volumes"].append(dict(trim, name="Join", steps=[dict(op="union", id="join",
                                 inputs=["Trimmed", "Shape"], rule_refs=trim["rule_refs"])]))
    spec, plan = resolve(p, case(parameter_selections={}), SOURCES, states())
    schema("target-plan", plan)
    join = plan["volumes"][-1]
    assert join["constructibility"] == "full" and join["effective_constructibility"] == "partial"
    assert join["rules_not_executed"] == [dict(dot["rules_not_executed"][0], volume="Shape")]
    assert join["inputs_used"] == {"seed": dict(definition_match="approximation",
                                                definition_note="Same test shape.")}
    outputs = [s for s in spec["structures"] if s["name"].startswith("Join")]
    assert len(outputs) == 2
    for item in outputs:
        assert item["annotations"]["constructibility"] == "partial"
        assert item["annotations"]["rules_not_executed"] == join["rules_not_executed"]
        suffix = item["name"].removeprefix("Join")
        assert item["steps"][0]["inputs"] == ["Trimmed" + suffix, "Shape" + suffix]


@pytest.mark.parametrize("name", [" Bad", "A\\B", "A" * 17, "A\n", "Pęcherz"])
def test_structure_name_schema(name):
    for section in (lambda p: p["organs_at_risk"]["sample"], lambda p: p["volumes"][2]):
        p = protocol()
        section(p)["name"] = name
        with pytest.raises(ValidationError):
            schema("guideline-protocol", p)
        with pytest.raises(ValueError):
            validate(p)


def test_suffix_limit_and_hash():
    p = protocol()
    p["volumes"][1]["name"] = "X" * 14
    with pytest.raises(ValueError, match="alternative name"):
        validate(p)
    p["volumes"][1]["name"] = "X" * 13
    p["organs_at_risk"]["sample"]["name"] = "Y" * 16
    spec, _ = resolve(p, case(parameter_selections={}), SOURCES, states())
    assert spec["structures"][3]["name"] == "X" * 13 + "_a2"
    assert resolve(p, case(parameter_selections={"size": 1.0}), SOURCES, states()) == resolve(
        p, case(parameter_selections={"size": 1}), SOURCES, states())


@pytest.mark.parametrize("bad", [None, 123, True, [], "text", {"schema": []}])
def test_checker_wrong_type(bad):
    for name in ("clinical-facts", "guideline-protocol", "target-plan"):
        with pytest.raises(ValueError):
            check_schema(bad, name)
    with pytest.raises(ValueError):
        resolve(protocol(), bad, SOURCES, states())


def test_checker_constraints():
    _, plan = resolve(protocol(), case(), SOURCES, states())
    check_schema(plan, "target-plan")
    for name, doc in [
        ("clinical-facts", case(basis={"enabled": "x" * 201})),
        ("clinical-facts", case(declarations={"seed": dict(status="failed", basis="x" * 201)})),
        ("clinical-facts", case(protocol_id="synthetic-switch\n")),
        ("guideline-protocol", dict(protocol(), id="synthetic-switch\n")),
        ("guideline-protocol", dict(protocol(), encoded_on="2005-02-30")),
        ("target-plan", dict(plan, spec_sha256=plan["spec_sha256"] + "\n")),
        ("target-plan", dict(plan, currency=dict(plan["currency"], age_days=0.25))),
        ("target-plan", dict(plan, currency=dict(plan["currency"], unscreened_candidates=-1))),
    ]:
        with pytest.raises(ValueError):
            check_schema(doc, name)
        with pytest.raises(ValidationError):
            Draft202012Validator(read_json(ROOT / f"schemas/{name}-1.0.schema.json"),
                                  format_checker=FormatChecker()).validate(doc)
    for value in (float("nan"), float("inf"), 10**400):
        with pytest.raises(ValueError):
            check_schema(case(parameter_selections={"size": value}), "clinical-facts")


def test_companion_source_and_topic():
    p = protocol("variants")
    p["volumes"][0]["variants"][0]["rule_refs"].extend(p["anatomy"]["seed"]["rule_refs"])
    validate(p)
    facts = case(protocol_id=p["id"], parameter_selections={})
    other = "synthetic-other"
    sources = [dict(s) for s in SOURCES]
    sources[1].update(topics=[other], corrections=[dict(type="ErratumIn", pmid=None, citation="Test", reviewed=False, reviewed_on=None, review_note=None)])
    currency = states() + [dict(states()[0], id=other, last_checked=None, age_days=None,
                                 current_sources=["synthetic-new"], unscreened_candidates=0,
                                 attention=["never_checked"], detail={}, up_to_date=False)]
    spec, plan = resolve(p, facts, sources, currency)
    schema("target-plan", plan)
    assert plan["additional_sources"][0]["id"] == "synthetic-new"
    assert plan["additional_topics"] == currency[1:]
    warnings = {w["code"]: w["detail"] for w in plan["warnings"]}
    assert warnings["topic_never_checked"]["topic"] == other
    assert warnings["source_has_corrections"]["corrections"] == sources[1]["corrections"]
    target = spec["structures"][0]
    assert target["steps"][0]["margin_mm"] == 1.5
    assert target["annotations"]["variant"] == "on"
    assert {r["source_id"] for r in target["rule_refs"]} == {"synthetic-new", "synthetic-old"}
    p["additional_sources"] = ["synthetic-pending"]
    with pytest.raises(ValueError, match="current or superseded"):
        validate(p)


def test_currency_report_opt_in(tmp_path, monkeypatch):
    path = tmp_path / "watch_report.json"
    path.write_text(json.dumps(dict(date="2005-01-03", complete=False, topics=["synthetic-topic"])))
    monkeypatch.setenv("GUIDELINE_WATCH_REPORT", str(path))
    args = ("--protocol", "synthetic-switch", "--facts", DATA / "case.json", "--output-dir", tmp_path,
            "--today", "2004-01-01")
    plain = cli(*args)
    plan = read_json(tmp_path / "target_plan.json")
    assert plan["currency"]["report_date"] is None and plan["currency"]["unscreened_candidates"] == 1
    assert "last_check_incomplete" not in plain.stderr
    explicit = cli(*args, "--report", path)
    plan = read_json(tmp_path / "target_plan.json")
    schema("target-plan", plan)
    warnings = {w["code"]: w["detail"] for w in plan["warnings"]}
    assert warnings["last_check_incomplete"]["report_date"] == "2005-01-03"
    assert warnings["unscreened_candidates"] == dict(
        topic="synthetic-topic", count=1, ids=["synthetic-pending"])
    assert warnings["clock_before_last_check"]["age_days"] == -366
    assert warnings["source_superseded"]["superseded_by"] == ["synthetic-new"]
    assert warnings["newer_current_source"]["newer_sources"] == [
        dict(id="synthetic-new", year=2002, title="Synthetic reference 2")]
    assert "Newer documents exist on this topic: synthetic topic." in [w["message"] for w in plan["warnings"]]
    assert len(explicit.stderr.splitlines()) == len(warnings)
    for line, warning in zip(explicit.stderr.splitlines(), plan["warnings"], strict=True):
        assert warning["code"] in line and json.dumps(warning["detail"], sort_keys=True) in line


def test_list_continues(tmp_path):
    import shutil
    data = tmp_path / "data"
    shutil.copytree(DATA, data)
    p = dict(protocol(), id="bad")
    (data / "protocols/bad.json").write_text(json.dumps(p))
    sources = read_json(data / "sources.json")
    sources[0]["status"] = "withdrawn"
    (data / "sources.json").write_text(json.dumps(sources))
    run = subprocess.run([sys.executable, ROOT / "plan_targets.py", "list", "--data-dir", data],
                         capture_output=True, text=True)
    assert run.returncode != 0 and "bad\tinvalid" in run.stdout
    assert "current or superseded" in run.stdout and "synthetic-pattern\t" in run.stdout


@pytest.mark.parametrize("op", ["union", "subtract", "preserve"])
@pytest.mark.parametrize("enabled,status", [(False, "included"), ("unknown", "unresolved"), (True, "blocked")])
def test_manual_operand(op, enabled, status):
    p = protocol()
    _, trim, _ = p["volumes"]
    trim["include_when"] = always(trim)
    trim["steps"] = [dict(id="merge", op=op, inputs=["seed", "Dot"], rule_refs=trim["rule_refs"])]
    spec, plan = resolve(p, case(facts={"enabled": enabled}), SOURCES, states())
    decision = plan["volumes"][1]
    assert decision["status"] == status
    assert decision["unknown_facts"] == (["enabled"] if enabled == "unknown" else [])
    assert decision["blocked_by"] == (["Dot"] if enabled is True else [])
    if enabled is False:
        assert decision["dropped_operands"] == ["Dot"]
        assert spec["structures"][0]["steps"] == [dict(op="union", id="merge", inputs=["seed"], dropped_operands=["Dot"])]


def test_range_offsets_and_direction_lists():
    p = protocol()
    step = p["volumes"][1]["steps"][0]
    step.pop("margin_mm")
    step.update(op="limit_extent", inputs=["Shape", "seed"], landmark="centroid",
                border="inferior", border_clause="Caudally", offset={"parameter": "shift", "toward": "inferior"})
    step["rule_refs"][0]["quote"] = "Caudally. Shift caudally by 0,2 to 0,5 cm."
    p["parameters"]["shift"] = dict(label="caudal shift", unit="cm", range=dict(min=0.2, max=0.5), clauses=["Shift caudally by 0,2 to 0,5 cm."], rule_refs=step["rule_refs"])
    spec, _ = resolve(p, case(parameter_selections=dict(size=1, shift=0.3)), SOURCES, states())
    assert spec["structures"][1]["steps"][0]["offset_mm"] == -3
    del p["parameters"]["shift"]
    ref = dict(step["rule_refs"][0], quote="Extend 1 mm ventrally, dorsally, laterally, cranially and caudally.")
    step = dict(id="grow", op="expand", inputs=["Shape"], rule_refs=[ref])
    p["volumes"][1]["steps"] = [step]
    for side in ("left", "right", "anterior", "posterior", "superior", "inferior"):
        step[side + "_mm"] = dict(value=1, unit="mm", clauses=[ref["quote"]], rule_refs=[ref])
    validate_protocol(p, SOURCES, TOPICS, VOCAB)
    for term in ("all directions", "circumferential", "isotropic", "on all sides"):
        ref["quote"] = f"Extend the shape by 1 mm {term.upper()}."
        for field in step:
            if field.endswith("_mm"):
                step[field]["clauses"] = [ref["quote"]]
        validate_protocol(p, SOURCES, TOPICS, VOCAB)


@pytest.mark.parametrize("change", [
    lambda p: p["volumes"][0]["steps"][0].update(id="grow\n"),
    lambda p: p["volumes"][0]["rule_refs"][0].update(rule_id="grow\n"),
    lambda p: p["volumes"][0]["steps"][0]["margin_mm"].update(parameter="size\n"),
    lambda p: p["facts"].update({"enabled\n": p["facts"]["enabled"]}),
])
def test_nested_identifier_end(change):
    p = protocol()
    change(p)
    with pytest.raises(ValueError):
        check_schema(p, "guideline-protocol")
    with pytest.raises(ValidationError):
        schema("guideline-protocol", p)


def test_index_and_currency_errors():
    for bad in ([None], [{}], [{"id": "synthetic-old", "topics": ["synthetic-topic"]}], {}):
        with pytest.raises(ValueError):
            validate_protocol(protocol(), bad, TOPICS, VOCAB)
        with pytest.raises(ValueError):
            validate_protocol(protocol(), SOURCES, bad, VOCAB)
        with pytest.raises(ValueError):
            resolve(protocol(), case(), SOURCES, bad)
    with pytest.raises(ValueError, match="age_days"):
        resolve(protocol(), case(), SOURCES, dict(states()[0], age_days=None))


def test_newer_source_order():
    sources = SOURCES + [dict(SOURCES[1], id="synthetic-a", year=2004)]
    assert resolve(protocol(), case(), sources, states()) == resolve(protocol(), case(), sources[::-1], states())


def test_rules_slug_depth_and_duplicate(tmp_path):
    mapping = tmp_path / "rule_sources.json"
    mapping.write_text(json.dumps({"..": "synthetic-old"}))
    with pytest.raises(ValueError, match="invalid slug"):
        validate_protocol(protocol(), SOURCES, TOPICS, VOCAB, tmp_path)
    mapping.write_text(json.dumps({"Test_1": "synthetic-old"}))
    rules = tmp_path / "Test_1.json"
    rules.write_text('[' * 2000 + ']' * 2000)
    with pytest.raises(ValueError, match="Test_1.json"):
        validate_protocol(protocol(), SOURCES, TOPICS, VOCAB, tmp_path)
    rules.write_text(json.dumps([dict(rule_id=k, quote="Synthetic", locator="A") for k in ("dup", "dup ")]))
    with pytest.raises(ValueError, match="duplicate rule"):
        validate_protocol(protocol(), SOURCES, TOPICS, VOCAB, tmp_path)


@pytest.mark.parametrize("op,inputs,status", [
    ("union", ["gone", "seed"], "included"), ("subtract", ["seed", "gone"], "included"),
    ("preserve", ["gone", "seed"], "excluded"), ("union", ["gone", "Dot"], "blocked"),
    ("union", ["gone", "Waiting"], "unresolved"), ("subtract", ["gone", "Dot"], "excluded"),
])
def test_empty_intermediate(op, inputs, status):
    p = protocol()
    shape, trim, dot = p["volumes"]
    dot["include_when"] = trim["include_when"] = always(trim)
    p["facts"]["other"] = dict(p["facts"]["enabled"])
    p["volumes"].append(dict(shape, name="Waiting", include_when=dict(
        equals=dict(fact="other", value=True), rule_refs=shape["rule_refs"])))
    trim["steps"] = [dict(id="group", op="union", inputs=["Shape"], rule_refs=trim["rule_refs"]),
                     dict(id="gone", op="contract", inputs=["group"],
                          margin_mm=protocol()["volumes"][1]["steps"][0]["margin_mm"],
                          rule_refs=trim["rule_refs"]),
                     dict(id="final", op=op, inputs=inputs, rule_refs=trim["rule_refs"])]
    spec, plan = resolve(p, case(facts={"enabled": False}, parameter_selections={}), SOURCES, states())
    decision = plan["volumes"][1]
    assert decision["status"] == status
    if status == "included":
        assert spec["structures"][0]["steps"] == [dict(id="final", op="union", inputs=["seed"], dropped_operands=["gone"])]
        assert decision["outputs"][0]["parameters"] == {}
    elif status == "blocked":
        assert decision["blocked_by"] == ["Dot"]
    elif status == "unresolved":
        assert decision["unknown_facts"] == ["other"]
    else:
        assert decision["reason"] == "empty_after_exclusions"


def test_blocked_inherits_missing_information():
    p = protocol("pattern")
    first, second = p["volumes"]
    manual = protocol()["volumes"][2]
    manual["include_when"] = always(first)
    manual["rule_refs"] = manual["rules_not_executed"][0]["rule_refs"] = first["rule_refs"]
    join = dict(first, name="Join", include_when=always(first), steps=[
        dict(id="join", op="union", inputs=["Dot", "Adjusted"], rule_refs=first["rule_refs"])])
    p["volumes"].extend([manual, join, dict(join, name="Next", steps=[
        dict(join["steps"][0], inputs=["Join"])])])
    _, plan = resolve(p, dict(pattern(), facts={}), SOURCES, states())
    for decision in plan["volumes"][-2:]:
        assert decision["status"] == "blocked"
        assert decision["unknown_facts"] == ["colour", "shapes"]
        assert decision["unresolved_parameters"] == ["amount"]


@pytest.mark.parametrize("flag,expected", [(False, "included"), (True, "blocked"), ("unknown", "unresolved")])
def test_conditional_composites(flag, expected):
    p = protocol()
    shape, trim, dot = p["volumes"]
    trim["include_when"] = always(trim)
    trim["steps"] = [dict(id="combine", op="union", inputs=["seed", "Shape", "Dot", "Dot2"],
                          rule_refs=trim["rule_refs"])]
    p["volumes"].append(dict(dot, name="Dot2"))
    _, plan = resolve(p, case(facts=dict(enabled=flag)), SOURCES, states())
    combined = plan["volumes"][1]
    assert combined["status"] == expected
    if flag is False:
        assert combined["dropped_operands"] == ["Dot", "Dot2", "Shape"]
    # Two partial components, one conditional, and a conditional manual component.
    partial = dict(trim, name="Part", steps=[dict(trim["steps"][0], inputs=["seed"])])
    p["volumes"][-1] = partial
    trim["steps"][0]["inputs"] = ["Part", "Shape", "Dot"]
    shape.update(constructibility="partial", rules_not_executed=trim["rules_not_executed"])
    _, plan = resolve(p, case(facts=dict(enabled=flag)), SOURCES, states())
    combined = plan["volumes"][1]
    assert combined["status"] == expected
    assert combined["unknown_facts"] == (["enabled"] if flag == "unknown" else [])
    if flag is False:
        assert combined["effective_constructibility"] == "partial"


@pytest.mark.parametrize("width", [12, 13])
def test_variant_enumeration_limit(width):
    p = variant_protocol()
    volume = p["volumes"][0]
    refs = volume["rule_refs"]
    p["facts"]["flags"] = dict(type="enum_set", question="Which flags?",
                               values=[str(k) for k in range(width)], rule_refs=refs)
    has = dict(includes=dict(fact="flags", value="0"), rule_refs=refs)
    first = volume["variants"][0]
    first["when"] = {"not": has, "rule_refs": refs}
    when = has
    volume["variants"].append(dict(first, id="second", when=when))
    vocab = dict(VOCAB, flags={k: v for k, v in p["facts"]["flags"].items() if k != "rule_refs"})
    if width > 12:
        with pytest.raises(ValueError, match="checked_at_run_time"):
            validate_protocol(p, SOURCES, TOPICS, vocab)
        volume["exclusivity"] = "checked_at_run_time"
    report = validate_protocol(p, SOURCES, TOPICS, vocab)
    _, plan = resolve(p, case(), SOURCES, states())
    assert plan["exclusivity_unproven"] == (["Shape"] if width > 12 else [])
    result = plan["volumes"][0]
    if width == 12:
        assert report["notes"] == []
        assert result["status"] == "unresolved" and result["unknown_facts"] == ["flags"]
    else:
        assert report["notes"] == [dict(code="variants_exclusivity_unproven", volume="Shape")]
        assert result["status"] == "unresolved" and result["unknown_facts"] == ["flags"]
    volume["variants"][1]["when"] = always(volume)
    with pytest.raises(ValueError, match="multiple true"):
        resolve(p, case(facts=dict(enabled=True, flags=[])), SOURCES, states())
    volume["variants"][1]["when"] = has
    volume["include_when"] = {"not": has, "rule_refs": refs}
    with pytest.raises(ValueError, match="unreachable"):
        validate_protocol(p, SOURCES, TOPICS, vocab)


def test_variant_suffix_maximum():
    p = variant_protocol()
    volume = p["volumes"][0]
    volume["name"] = "A" * 13
    first = volume["variants"][0]
    p["volumes"][1]["steps"][0]["inputs"] = [volume["name"]]
    second = dict(first, id="off", when={"not": first["when"], "rule_refs": first["rule_refs"]},
                  steps=[dict(first["steps"][0], margin_mm={"parameter": "other"})])
    volume["variants"].append(second)
    for name, count in (("size", 4), ("other", 3)):
        clause = " or ".join(f"{i} mm" for i in range(count))
        ref = dict(first["rule_refs"][0], quote=f"Grow the test area by {clause}.")
        p["parameters"][name] = dict(label=f"{name} margin", unit="mm", options=list(range(count)),
                                     clauses=[clause], rule_refs=[ref])
    p["volumes"][-1]["name"] = volume["name"] + "_a5"
    _, plan = resolve(p, case(parameter_selections={}), SOURCES, states())
    assert len(plan["volumes"][0]["outputs"]) == 4
    p["volumes"][-1]["name"] = volume["name"] + "_a4"
    with pytest.raises(ValueError, match="collision"):
        resolve(p, case(), SOURCES, states())


@pytest.mark.parametrize("border,toward,axis,delta,keep_low", [
    ("superior", "superior", 2, 1, True), ("superior", "inferior", 2, -1, True),
    ("inferior", "superior", 2, 1, False), ("inferior", "inferior", 2, -1, False),
    ("left", "right", 0, -1, True), ("anterior", "anterior", 1, -1, False),
])
def test_border_voxels(border, toward, axis, delta, keep_low):
    import numpy as np
    from test_target_engine import build, synthetic_phantom

    p = protocol()
    trim = p["volumes"][1]
    p["organs_at_risk"]["sample"]["source"]["roi"] = "spleen"
    clause = f"1 mm {toward}"
    ref = dict(trim["rule_refs"][0], quote=f"Set the {border} edge. Shift {clause} of the centre.")
    trim["steps"] = [dict(id="cut", op="limit_extent", inputs=["sample", "seed"], border=border,
                          border_clause=f"{border} edge", landmark="centroid", rule_refs=[ref],
                          offset=dict(value=1, unit="mm", toward=toward, clauses=[clause], rule_refs=[ref]))]
    spec, _ = resolve(p, case(), SOURCES, states())
    grid, seed = synthetic_phantom(gaps=range(-4, 5))
    solid = np.ones_like(seed)
    _, masks = build(spec, grid, lambda source: seed if source["roi"] == "liver" else solid)
    coords = np.indices(seed.shape)[axis]
    plane = np.argwhere(seed)[0, axis] + delta
    np.testing.assert_array_equal(masks["Trimmed"], coords <= plane if keep_low else coords >= plane)


def test_real_atlas_correction(tmp_path):
    import plan_targets

    sources = read_json(ROOT / "guidelines/sources.json")
    atlas = next(s for s in sources if s["id"] == "pmid-22483697")
    correction, = atlas["corrections"]
    assert set(correction) == {"type", "pmid", "citation", "reviewed", "reviewed_on", "review_note"}
    currency = currency_state(data=ROOT / "guidelines")
    # Exercise index integration only. All construction rules are synthetic.
    for role in ("source", "additional_sources"):
        if role == "source":
            p = json.loads(json.dumps(protocol()).replace("synthetic-old", atlas["id"]))
            p["topic"] = "pelvic-oar"
        else:
            p = dict(protocol(), additional_sources=[atlas["id"]])
        spec, plan = resolve(p, case(), SOURCES + sources, states() + currency)
        plan_targets.write_plan(tmp_path, spec, plan)
        if os.name != "nt":  # Windows has no file modes.
            assert {path.stat().st_mode & 0o777 for path in tmp_path.iterdir()} <= {0o600}
        saved = read_json(tmp_path / "target_plan.json")
        schema("target-plan", saved)
        cited = saved[role] if role == "source" else saved[role][0]
        assert cited["corrections"] == [correction]
        warning, = [w for w in saved["warnings"] if w["code"] == "source_has_corrections"]
        assert warning["detail"] == dict(source_id=atlas["id"], corrections=[correction])


def test_invalid_plan_refused_before_write(tmp_path):
    from plan_targets import write_plan

    spec, plan = resolve(protocol(), case(), SOURCES, states())
    plan["source"]["corrections"] = [dict(type="ErratumIn", pmid=None, citation="Missing review")]
    with pytest.raises(ValueError, match="Invalid target plan.*reviewed"):
        write_plan(tmp_path, spec, plan)
    assert not (tmp_path / "target_plan.json").exists() and not (tmp_path / "target_spec.json").exists()


@pytest.mark.parametrize("index", [0, 1])
def test_unknown_source_year(index):
    sources = [dict(s) for s in SOURCES]
    sources[index]["year"] = None
    _, plan = resolve(dict(protocol(), additional_sources=["synthetic-new"]), case(), sources, states())
    schema("target-plan", plan)
    warnings = {w["code"]: w["detail"] for w in plan["warnings"]}
    assert warnings["source_year_unknown"] == dict(source_id=sources[index]["id"], year=None)
    assert "newer_current_source" not in warnings
    assert [plan["source"], *plan["additional_sources"]][index]["year"] is None


def test_plan_attention_details():
    state, = states()
    codes = ["document_check_stale", "unreviewed_corrections", "replacement_withdrawn", "document_changed"]
    state["attention"].extend([*codes, "future_code", "report_not_ingested", "report_incomplete"])
    state.update(report_complete=False, report_date="2005-04-02")
    state["detail"].update({code: ["synthetic-new"] for code in codes})
    _, plan = resolve(protocol(), case(), SOURCES, [state])
    schema("target-plan", plan)
    warnings = {w["code"]: w["detail"] for w in plan["warnings"]}
    for code in codes:
        assert warnings[code] == dict(topic="synthetic-topic", ids=["synthetic-new"])
    assert warnings["topic_attention"]["attention"] == "future_code"
    assert warnings["report_not_ingested"]["report_date"] == "2005-04-02"
    assert warnings["last_check_incomplete"]["report_date"] == "2005-04-02"
    assert warnings["index_pages_changed"]["urls"] == ["https://example.invalid/"]
    assert warnings["strategies_changed"]["strategies"] == ["test"]


def test_plan_chain_and_age_limit(tmp_path):
    sources = read_json(ROOT / "guidelines/sources.json")
    p = json.loads(json.dumps(protocol()).replace("synthetic-old", "pmid-27523414"))
    p["topic"] = "rectum-ctv"
    _, plan = resolve(p, case(), sources, currency_state(data=ROOT / "guidelines"))
    schema("target-plan", plan)
    warning, = [w for w in plan["warnings"] if w["code"] == "source_superseded"]
    assert warning["detail"]["superseded_by"] == ["pmid-34953708"]
    assert warning["detail"]["current_replacements"] == ["pmid-40934606"]
    args = ("--protocol", "synthetic-switch", "--facts", DATA / "case.json", "--output-dir", tmp_path,
            "--today", "2005-04-02")
    assert "topic_check_stale" in cli(*args).stderr
    assert "topic_check_stale" not in cli(*args, "--max-age-days", "91").stderr


def test_plan_cli_uningested_complete_report(tmp_path):
    source = SOURCES[1]
    topic = TOPICS[0]
    row = dict(id=source["id"], pmid=source["pmid"], doi=source["doi"], crossref={}, watched=True,
               pubmed=[dict(type="RetractionIn", pmid="900000009", citation="Test")])
    report = dict(date="2005-01-01", complete=True, incomplete=[], since=None, topics=[topic["id"]],
                  sources=[row], strategies=[dict(topic=topic["id"], pmids=[], **topic["search_strategies"][0])],
                  pages=[dict(url=topic["index_pages"][0], links=[dict(text="New", target="https://example.invalid/new")])])
    path = tmp_path / "watch_report.json"
    path.write_text(json.dumps(report))
    result = cli("--protocol", "synthetic-switch", "--facts", DATA / "case.json", "--output-dir", tmp_path,
                 "--today", "2005-01-01", "--report", path)
    plan = read_json(tmp_path / "target_plan.json")
    schema("target-plan", plan)
    assert plan["currency"]["report_complete"] and not plan["currency"]["up_to_date"]
    assert "report_not_ingested" in result.stderr
    assert "report_not_ingested" in {w["code"] for w in plan["warnings"]}


def test_fact_scope():
    p = protocol()
    fact = p["facts"]["enabled"]
    fact.update(scope="shared", kind="clinical")
    validate(p)
    fact["kind"] = "policy"
    with pytest.raises(ValueError, match="mismatch"):
        validate(p)
    fact["scope"] = "protocol"
    with pytest.raises(ValueError, match="shadows shared"):
        validate(p)
    validate_protocol(p, SOURCES, TOPICS, {}, DATA / "rules")


def conflict_protocol():
    p = protocol("pattern")
    fact = p["facts"]["colour"]
    p["volumes"][1]["include_when"]["any"][0]["equals"]["value"] = "blue"
    fact.update(scope="protocol", kind="source_conflict",
                question="Does the table require red or does the paragraph require blue?",
                readings={value: dict(label=value.title(), rule_refs=[dict(fact["rule_refs"][0], locator=value, quote=f"Use the {value} test pattern.")])
                          for value in fact["values"]})
    return p


@pytest.mark.parametrize("value", ["red", "blue", "unknown"])
def test_source_conflict(value):
    p = conflict_protocol()
    schema("guideline-protocol", p)
    f = dict(pattern(), facts=dict(colour=value, shapes=[]), basis=dict(colour="choice-1"))
    _, plan = resolve(p, f, SOURCES, states())
    schema("target-plan", plan)
    item = plan["source_conflicts"]["colour"]
    assert item["basis"] == "choice-1" and item["value"] == value
    assert item["readings"] == p["facts"]["colour"]["readings"]
    assert plan["volumes"][0]["unknown_facts"] == (["colour"] if value == "unknown" else [])
    f["facts"]["shapes"] = ["circle"]
    assert not resolve(p, f, SOURCES, states())[1]["source_conflicts"]


@pytest.mark.parametrize("change", [
    lambda f: f.update(type="enum_set"),
    lambda f: f["readings"].pop("blue"),
    lambda f: f["readings"]["blue"].update(rule_refs=[]),
    lambda f: f["readings"]["blue"]["rule_refs"][0].update(source_id="synthetic-old"),
])
def test_conflict_evidence(change):
    p = conflict_protocol()
    change(p["facts"]["colour"])
    with pytest.raises(ValueError):
        resolve(p, pattern(), SOURCES, states())


def test_checklist_partial_and_omissions():
    p = protocol()
    entry = p["organs_at_risk"]["sample"]
    entry.update(definition_match="approximation", definition_note="Check edges.")
    spec, plan = resolve(p, case(), SOURCES, states())
    assert spec["structures"][-1]["annotations"]["constructibility"] == "partial"
    assert plan["organs_at_risk"]["sample"]["definition_note"] == "Check edges."
    rule = p["volumes"][1]["rules_not_executed"][0]
    rule["anatomy"] = ["seed", "sample"]
    entry["rules_not_executed"] = [rule]
    validate(p)
    spec, plan = resolve(p, case(), SOURCES, states())
    schema("target-plan", plan)
    assert plan["organs_at_risk"]["sample"]["rules_not_executed"] == [rule]
    assert spec["structures"][-1]["annotations"]["rules_not_executed"][0]["rule_refs"] == rule["rule_refs"]
    rule.pop("rule_refs")
    with pytest.raises(ValueError):
        validate(p)


@pytest.mark.parametrize("value", [True, False, "unknown"])
def test_manual_organ(value):
    p = variant_protocol()
    entry = p["organs_at_risk"]["sample"]
    for key in ("source", "alternatives", "required"):
        del entry[key]
    entry.update(definition_match="unavailable", definition_note="No sample mask.")
    with pytest.raises(ValueError, match="no drawing instructions"):
        validate(p)
    entry["rules_not_executed"] = [dict(reason="Draw the sample manually.", rule_refs=entry["rule_refs"])]
    validate(p)
    schema("guideline-protocol", p)
    spec, plan = resolve(p, case(facts=dict(enabled=value)), SOURCES, states())
    schema("target-plan", plan)
    organ = plan["organs_at_risk"]["sample"]
    assert organ["rule_refs"] == entry["rule_refs"]
    assert organ.get("action") == ("to be drawn manually" if value is True else None)
    if spec:
        assert "sample" not in spec["inputs"]
        assert all(s["name"] != "Sample" for s in spec["structures"])
    entry["source"] = p["anatomy"]["seed"]["source"]
    with pytest.raises(ValueError):
        validate(p)


def test_omission_anatomy_list():
    p = protocol()
    entry = p["organs_at_risk"]["sample"]
    for name in ("point", "line"):
        p["anatomy"][name] = dict(definition_match="unavailable", definition_note="Manual test.",
                                  rule_refs=entry["rule_refs"])
    entry["rules_not_executed"] = [dict(reason="Check both.", anatomy=["point", "line"],
                                        rule_refs=entry["rule_refs"])]
    validate(p)
    for invalid in ([], ["point", "point"], ["point", "line", "bad"]):
        entry["rules_not_executed"][0]["anatomy"] = invalid
        with pytest.raises(ValueError):
            validate(p)
