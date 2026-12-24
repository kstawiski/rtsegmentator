"""Review 04 mutations on synthetic shapes, independent of private rule files."""
from copy import deepcopy
from hashlib import sha256
import json
import shutil
import subprocess

import pytest

from guideline_registry import resolve, validate_protocol
from guideline_registry.protocol_schema import read_json
from test_guideline_protocol import (DATA, SOURCES, TOPICS, VOCAB, case, cli, conflict_protocol,
                                     protocol, schema, states)
from test_guideline_protocol_evidence import check, literal, manual, parameter


# Expected validation outcome or diagnostic. A pass says nothing about meaning.
CASES = {
    "W01": "numbers absent", "W02": "wrong unit", "W03": "pass", "W04": "pass",
    "W05": "absence", "W06": "not_stated", "W07": "approximately", "W08": "at least",
    "W09": "missing direction", "W10": "missing direction", "W11": "missing direction", "W12": "border axis",
    "W13": "pass", "W14": "pass", "W15": "multiple true", "W16": "checked_at_run_time",
    "W17": "gap", "W18": "distinct citation", "W19": "pass", "W20": "unused conflict",
    "W21": "unknown rule", "W22": "absent", "W23": "locator", "W24": "quote not found",
    "W25": "single-cell", "W26": "negation", "W27": "missing direction", "W28": "partial",
    "W29": "unknown model", "W30": "shadows", "W31": "one document",
    "W32": "missing from rules", "W33": "unavailable anatomy",
    "F01a": "pass", "F01b": "pass", "F02": "negation", "F02_manual": "missing direction",
    "F03": "pass", "F04": "pass", "F05": "pass", "F06a": "missing direction",
    "F06b": "border_orientation", "F06_manual": "manual", "F07": "missing direction",
    "F08": "negation", "F09": "pass", "F10": "pass", "F11": "pass", "F12": "pass",
}


def clip_protocol(border, clause, reason=None):
    p = protocol()
    trim = p["volumes"][1]
    quote = "Starts approximately 1 cm above the upper border of the marker"
    refs = [dict(trim["rule_refs"][0], quote=quote)]
    step = dict(id="cut", op="limit_extent", inputs=["Shape", "seed"], border=border,
                border_clause=clause, landmark="superior", rule_refs=refs,
                offset=dict(toward="superior", value=1, unit="cm", qualifier="approximate",
                            clauses=["approximately 1 cm above"], rule_refs=refs))
    if reason:
        step["evidence_check"] = manual(reason)
    trim["steps"] = [step]
    return p


def review_case(key):
    if key in ("W11", "W12", "F06a", "F06b", "F06_manual"):
        if key == "W11":
            p = clip_protocol("superior", "upper border")
            offset = p["volumes"][1]["steps"][0]["offset"]
            offset.pop("qualifier")
            offset["clauses"] = ["1 cm above"]
            return p
        if key == "W12":
            p = clip_protocol("inferior", "Starts", "border_orientation")
            p["volumes"][1]["steps"][0]["offset"]["toward"] = "anterior"
            return p
        return clip_protocol("inferior", "Starts", {"F06b": "direction_implied",
                                                    "F06_manual": "border_orientation"}.get(key))
    if key in ("W13", "W14", "W15", "W16", "W17", "W32", "W33"):
        p = protocol("variants")
        v = p["volumes"][0]
        on, off = v["variants"]
        if key == "W13":
            on["when"], off["when"] = off["when"], on["when"]
        elif key == "W14":
            on["steps"], off["steps"] = off["steps"], on["steps"]
        elif key in ("W15", "W16"):
            on["when"] = off["when"]
            if key == "W16":
                refs = v["rule_refs"]
                p["facts"]["flags"] = dict(type="enum_set", values=list("abcdefghijklm"),
                                           question="Which flags?", scope="protocol", rule_refs=refs)
                on["when"] = dict(all=[on["when"], dict(known="flags", rule_refs=refs)], rule_refs=refs)
        elif key == "W17":
            v["variants"].pop(0)
        elif key == "W32":
            p["anatomy"]["extra"] = p["anatomy"]["dot"]
        else:
            on["steps"][0]["inputs"] = ["dot"]
        return p
    if key in ("W18", "W19", "W20", "W31"):
        p = conflict_protocol()
        r = p["facts"]["colour"]["readings"]
        if key == "W18":
            r["red"] = r["blue"]
        elif key == "W19":
            r["red"], r["blue"] = r["blue"], r["red"]
        elif key == "W20":
            p["volumes"][1]["include_when"]["any"][0]["equals"]["value"] = "red"
        else:
            p["additional_sources"] = ["synthetic-old"]
            r["red"]["rule_refs"][0]["source_id"] = "synthetic-old"
        return p
    if key in ("W21", "W22", "W23", "W24", "W28", "W29", "W30", "F01a", "F01b"):
        p = protocol()
        ref = p["facts"]["enabled"]["rule_refs"][0]
        if key in ("W21", "W22"):
            ref["rule_id"] = "missing"
        elif key == "W23":
            ref["locator"] = "missing"
        elif key == "W24":
            ref["quote"] += " changed"
        elif key == "W28":
            first, trim, _ = p["volumes"]
            first["steps"].append(dict(id="edit", op="subtract", inputs=["grow", "sample"],
                                       rule_refs=first["rule_refs"]))
            p["organs_at_risk"]["sample"]["rules_not_executed"] = trim["rules_not_executed"]
        elif key == "W29":
            p["anatomy"]["unused"] = deepcopy(p["anatomy"]["seed"])
            p["anatomy"]["unused"]["source"]["task"] = "bogus"
        elif key == "W30":
            p["facts"]["enabled"]["scope"] = "protocol"
        else:
            ref["quote"] = "Switch"
        return p
    if key in ("F09", "F10", "F11", "F12"):
        clause = {"F09": "2.0–2.5 cm", "F10": "2.0–2.5 cm superiorly",
                  "F11": "between 1 and 2 cm superiorly", "F12": "at least 1.4 or 2.2 cm superiorly"}[key]
        choices = (dict(options=[1.4, 2.2], qualifier="minimum") if key == "F12"
                   else dict(range=dict(min=1, max=2) if key == "F11" else dict(min=2, max=2.5)))
        p = parameter(clause, clause, **choices)
        p["parameters"]["size"]["unit"] = "cm"
        if key != "F09":
            p["volumes"][0]["steps"] = literal(clause, clause, side="superior")["volumes"][1]["steps"]
            step = p["volumes"][0]["steps"][0]
            step.update(inputs=["seed"], superior_mm=dict(parameter="size"))
            p["parameters"]["size"]["rule_refs"][0]["quote"] = clause + " expansion contract"
        return p
    if key in ("W05", "W06", "F04", "F07"):
        clause = {"W05": "inferior, lateral, anterior and posterior direction", "W06": "3 mm inferiorly",
                  "F04": "0 mm inferiorly", "F07": "No expansion"}[key]
        quote = "3 mm in the " + clause if key == "W05" else clause
        p = literal(quote, clause, side="inferior")
        step = p["volumes"][1]["steps"][0]
        zero = dict(zero="stated", clauses=[clause], rule_refs=step["rule_refs"])
        if key == "F07":
            zero["evidence_check"] = manual("table_header")
        if key == "W06":
            zero = dict(zero="not_stated", rule_refs=[dict(step["rule_refs"][0], quote="Shape")])
        step["inferior_mm"] = zero
        return p
    if key in ("W03", "W04", "W07", "W08"):
        inferior = key in ("W03", "W07")
        count, side, word = (2, "inferior", "below") if inferior else (1, "superior", "above")
        clause = f"{count} cm {word}"
        quote = "Other shape: " + ("at least " if key == "W08" else "approximately ") + clause
        extra = dict(qualifier="approximate") if key in ("W03", "W04") else {}
        p = literal(quote, quote if extra else clause, count, side, **extra)
        p["volumes"][1]["steps"][0][side + "_mm"]["unit"] = "cm"
        return p
    if key in ("F02", "F02_manual", "F08"):
        clause = "Expand the shape (without dots) by 3 mm"
        quote = clause + ". Apply inferiorly."
        extra = {"F02_manual": "negation_not_applicable", "F08": "direction_implied"}.get(key)
        return literal(quote, "by 3 mm" if key == "F08" else clause, 3, "inferior",
                       **(dict(evidence_check=manual(extra)) if extra else {}))
    if key == "F03":
        return literal("Contract uniformly by 3 mm. Use anterior border of the marker.",
                       "Contract uniformly by 3 mm", 3, "anterior")
    if key == "F05":
        return literal("3 mm minimum inferiorly near the shape", "3 mm minimum inferiorly",
                       3, "inferior", qualifier="minimum")
    if key == "W27":
        clause = "2-mm increments from the superior border of both markers"
        return literal(clause, clause, 2, "superior")
    if key == "W10":
        return literal("Dose 50 Gy", "50 Gy", 50, "inferior", evidence_check=manual("table_header"))
    clause = "3 mm inferiorly" + (" with exclusion of the dot" if key == "W26" else "")
    p = literal(("A | B | " if key == "W25" else "") + clause, "3 mm" if key == "W09" else clause,
                5 if key == "W01" else 3, "inferior")
    distance = p["volumes"][1]["steps"][0]["inferior_mm"]
    if key in ("W02", "W09"):
        distance["unit"] = "cm"
    if key == "W09":
        distance["evidence_check"] = manual("table_header")
    return p


@pytest.mark.parametrize("key,expected", CASES.items())
def test_review_cases(key, expected, tmp_path):
    p = review_case(key)
    vocab = {k: v for k, v in VOCAB.items() if k != "colour"}
    rules = DATA / "rules" if key in ("W21", "W23", "W24") else None
    if key == "F01a":
        rules = tmp_path / "rules"
        shutil.copytree(DATA / "rules", rules)
        mapping = read_json(rules / "rule_sources.json")
        (rules / "rule_sources.json").write_text(json.dumps(dict(mapping, short="synthetic-old")))
        p["facts"]["enabled"]["rule_refs"][0]["rule_id"] = "short"
        (rules / "short.json").write_text(json.dumps([dict(rule_id="short", quote="Switch", locator="Test switch")]))
    if expected not in ("pass", "manual", "partial", "gap", "absent"):
        with pytest.raises(ValueError, match=expected):
            validate_protocol(p, SOURCES, TOPICS, vocab, rules)
        return
    report = validate_protocol(p, SOURCES, TOPICS, vocab, rules)
    assert bool(report["manual_evidence"]) == (expected == "manual")
    if expected == "gap":
        assert report["notes"] == [dict(code="variants_coverage_gap", volume="Shape", example=dict(enabled=True))]
    if expected == "absent":
        assert report["evidence_verification"]["status"] == "absent"
    if expected == "partial":
        spec, plan = resolve(p, case(), SOURCES, states())
        assert plan["volumes"][0]["effective_constructibility"] == "partial"
        assert spec["structures"][0]["annotations"]["rules_not_executed"][0]["organ"] == "sample"


@pytest.mark.parametrize("unit", ["Gy", "%", "ml", "cc", "fractions", "degrees", "cm", "cm³"])
@pytest.mark.parametrize("reason", ["other", "table_header", "direction_implied", "spelled_number"])
def test_printed_unit_cannot_be_trimmed(unit, reason):
    match = "volume, not a length" if unit in ("cc", "cm³") else "unit"
    with pytest.raises(ValueError, match=match):
        check(literal(f"4 {unit}", "4", evidence_check=manual(reason)))


@pytest.mark.parametrize("word", ["around", "roughly", "about", "circa", "up to", "no more than"])
def test_trimmed_bound(word):
    q = "maximum" if word in ("up to", "no more than") else "approximate"
    clause = f"{word} 4 mm"
    check(literal(clause, clause, qualifier=q))
    with pytest.raises(ValueError, match=word):
        check(literal(clause, "4 mm"))
    with pytest.raises(ValueError, match="minimum"):
        check(literal("4 mm minimum", "4 mm"))


@pytest.mark.parametrize("word", ["exclusion", "excluded", "unless", "omitted", "omit", "except",
                                  "other than", "not", "never", "excluding"])
def test_negation(word):
    clause = f"4 mm {word} marked shapes"
    with pytest.raises(ValueError, match="negation"):
        check(literal(clause, clause))
    assert check(literal(clause, clause, evidence_check=manual("negation_not_applicable")))["manual_evidence"]


@pytest.mark.parametrize("landmark", ["upper border of the marker", "upper curved surface of a marker",
                                      "edge of the upper marker", "superior tip of a marker"])
def test_landmark_mask(landmark):
    with pytest.raises(ValueError, match="missing direction"):
        check(literal("4 mm near " + landmark, "4 mm near " + landmark, side="superior"))
    check(literal("4 mm uniformly near " + landmark, "4 mm uniformly", side="superior"))


def test_unstated_checks_all_step_quotes():
    for quote in ("4 mm uniformly", "4 mm", "4 mm inferiorly"):
        p = review_case("W06")
        p["volumes"][1]["steps"][0]["rule_refs"][0]["quote"] = quote
        with pytest.raises(ValueError, match="not_stated"):
            check(p)
    p = review_case("F04")
    step = p["volumes"][1]["steps"][0]
    step["inferior_mm"]["clauses"] = ["No margin in all directions"]
    step["rule_refs"][0]["quote"] = "No margin in all directions"
    check(p)
    step["rule_refs"][0]["quote"] += " | B"
    with pytest.raises(ValueError, match="single-cell"):
        check(p)


def test_anatomy_catalog_and_usage():
    p = protocol()
    p["anatomy"]["spare"] = deepcopy(p["anatomy"]["seed"])
    with pytest.raises(ValueError, match="unused anatomy"):
        check(p)
    p["organs_at_risk"]["sample"]["rules_not_executed"] = [
        dict(p["volumes"][1]["rules_not_executed"][0], anatomy="spare")]
    check(p)
    p["anatomy"]["spare"]["alternatives"].append(dict(kind="model", task="total", roi="bogus"))
    with pytest.raises(ValueError, match="total/bogus"):
        check(p)


def test_verify_and_named_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("GUIDELINE_QUOTES_DIR", str(tmp_path / "quotes"))
    data = tmp_path / "data"
    shutil.copytree(DATA, data)
    path = data / "protocols/synthetic-switch.json"
    record = path.with_name(path.name + ".verification.json")
    p = read_json(path)
    p["encoder_notes"] = "Read the shape notes."
    p["facts"]["enabled"]["note"] = "Check switch position."
    path.write_text(json.dumps(p))
    out = cli("list", "--data-dir", data).stdout
    assert p["encoder_notes"] in out and p["facts"]["enabled"]["note"] in out
    args = ["--data-dir", data, "--protocol", path]
    assert '"status": "absent"' in cli("validate", *args).stdout
    assert '"quotations_verified_this_run": true' in cli("verify", *args, "--rules-dir", data / "rules").stdout
    saved = read_json(record)
    assert saved["protocol_sha256"] == sha256(path.read_bytes()).hexdigest()
    assert len(saved["rules_sha256"]) == 64
    for key in ("manual_evidence", "zero_distances", "clip_borders", "qualified_distances", "notes"):
        assert saved[key] == []
    assert "Validated 3 protocols" in cli("validate", "--data-dir", data).stdout
    for status in ("verified", "stale", "absent"):
        if status == "stale":
            path.write_text(path.read_text() + "\n")
        if status == "absent":
            record.unlink()
        out = cli("validate", *args).stdout
        assert f'"status": "{status}"' in out and '"quotations_verified_this_run": false' in out
        cli("--data-dir", data, "--protocol", p["id"], "--facts", data / "case.json", "--output-dir", tmp_path)
        plan = read_json(tmp_path / "target_plan.json")
        assert plan["encoder_notes"] == p["encoder_notes"]
        assert plan["evidence_verification"]["status"] == status
        assert any(w["code"] == "evidence_verification_" + status for w in plan["warnings"]) == (status != "verified")
    with pytest.raises(subprocess.CalledProcessError):
        cli("validate", "--protocol", tmp_path / "absent.json")
    (data / "protocols/bad.json").write_text("{}")
    assert "Validated 1 protocols" in cli("validate", *args).stdout
    path.write_text("{}")
    with pytest.raises(subprocess.CalledProcessError):
        cli("validate", *args)


def test_encoder_examples(tmp_path):
    import re
    import shlex
    from test_guideline_protocol import ROOT

    guide = (ROOT / "docs/guideline-protocols.md").read_text()
    readme = (ROOT / "guidelines/protocols/README.md").read_text()

    def examples(document):
        return [json.loads(block) for block in re.findall(r"```json\n(.*?)\n```", document, re.S)]

    p, extra, clinical = examples(guide)
    assert examples(readme) == [p, extra]
    rules = tmp_path / "rules"
    shutil.copytree(DATA / "rules", rules)
    records = rules / "synthetic-new.json"
    records.write_text(json.dumps(read_json(records) + extra))
    schema("guideline-protocol", p)
    report = validate_protocol(p, SOURCES, TOPICS, VOCAB, rules)
    assert report["manual_evidence"][0]["reason_code"] == "negation_not_applicable"
    assert [(r["variant"], r["encoded"]["value"], r["mode"]) for r in report["review_sheet"]] == [
        ("cell", 4, "manual"), ("line", 3, "automatic")]
    for reading, size in (("table", 4), ("paragraph", 3)):
        facts = case(protocol_id=p["id"], facts=dict(length_reading=reading), basis={}, parameter_selections={})
        spec, plan = resolve(p, facts, SOURCES, states(), vocabulary=VOCAB, rules_dir=rules)
        schema("target-plan", plan)
        schema("target-spec", spec)
        assert set(spec["inputs"]) == {"seed"}
        item, = spec["structures"]
        assert item["steps"] == [dict(id="grow", op="expand", inputs=["seed"], margin_mm=size)]
        assert bool(plan["manual_evidence"]) == (reading == "table")
        assert bool(item["annotations"].get("qualified_distances")) == (reading == "paragraph")
    schema("clinical-facts", clinical)
    resolve(protocol(), clinical, SOURCES, states(), vocabulary=VOCAB)
    commands, = re.findall(r"```sh\n(.*?)\n```", guide, re.S)
    # Redirect the documented output to scratch.
    for line in commands.replace("\\\n", " ").splitlines()[1:]:
        python, script, *args = shlex.split(line.replace("$data", str(DATA)))
        assert (python, script) == ("python", "plan_targets.py")
        cli(*(tmp_path if a == "plan" else a for a in args))
    assert read_json(tmp_path / "target_plan.json")["protocol_id"] == "synthetic-switch"


def test_scalar_zero_and_postposed_minimum():
    p = protocol()
    step = p["volumes"][1]["steps"][0]
    node = dict(zero="stated", clauses=["No superior margin"], rule_refs=step["rule_refs"])
    step["margin_mm"] = node
    step["rule_refs"][0]["quote"] = node["clauses"][0]
    with pytest.raises(ValueError, match="scalar zero"):
        check(p)
    step["rule_refs"][0]["quote"] = node["clauses"][0] = "0 mm"
    check(p)
    with pytest.raises(ValueError, match="minimum"):
        check(literal("4 mm, minimum", "4 mm"))
    with pytest.raises(ValueError, match="negation"):
        check(literal("no additional 4 mm", "4 mm"))


def test_spelled_number_unit():
    for clause in ("four Gy", "four cm"):
        with pytest.raises(ValueError, match="unit"):
            check(literal(clause, clause, evidence_check=manual("spelled_number")))


@pytest.mark.parametrize("prefix", [
    "The volume should not be expanded", "Do not expand by 0.5 cm or", "Do not expand by e.g.",
    "Do not expand, i.e.", "Do not expand by approx.",
])
def test_trimmed_negation(prefix):
    clause = "5 mm posteriorly"
    with pytest.raises(ValueError, match="negation"):
        check(literal(f"{prefix} {clause}.", clause, 5, "posterior"))


@pytest.mark.parametrize("stop", [".", ";", "!", "?"])
def test_negation_sentence_boundary(stop):
    quote = f"Do not include the rectum{stop} Add 5 mm posteriorly."
    p = literal(quote, "5 mm posteriorly", 5, "posterior")
    if stop == ";":
        with pytest.raises(ValueError, match="negation"):
            check(p)
    else:
        check(p)


@pytest.mark.parametrize("side", ["anterior", "posterior"])
def test_trimmed_exception(side):
    quote = "Expand 5 mm in all directions except posteriorly, where 3 mm is used."
    p = literal(quote, "5 mm in all directions", 5, side)
    with pytest.raises(ValueError, match="negation|separately"):
        check(p)
    p["volumes"][1]["steps"][0][side + "_mm"]["evidence_check"] = manual("negation_not_applicable")
    if side == "posterior":
        with pytest.raises(ValueError, match="separately"):
            check(p)
    else:
        with pytest.raises(ValueError, match="direction|quantities"):
            check(p)


@pytest.mark.parametrize("noun", [
    "third", "two thirds", "half", "halves", "quarters", "portion", "segments", "level",
    "regions", "side", "lobes", "boundary", "boundaries", "extent", "margins",
    "quarter", "portions", "segment", "levels", "region", "sides", "lobe", "extents",
])
def test_trimmed_landmark(noun):
    clause = "10 mm around the upper"
    with pytest.raises(ValueError, match="missing direction"):
        check(literal(f"Add {clause} {noun} of the vesicles.", clause, 10, "superior"))


def test_posterior_wall():
    quote = "Draw it 7 mm from the posterior wall of the bladder."
    with pytest.raises(ValueError, match="missing direction"):
        check(literal(quote, "7 mm from the posterior wall", 7, "posterior"))


@pytest.mark.parametrize("phrase", ["5 mm minimum", "at least 5 mm", "not less than 5 mm"])
def test_measured_margin(phrase):
    clause = "posterior margin of " + phrase
    check(literal(f"A {clause} is used.", clause, 5, "posterior", qualifier="minimum"))


def test_measured_margin_trimmed_bound():
    with pytest.raises(ValueError, match="qualifier omitted from clause: minimum"):
        check(literal("A posterior margin of 5 mm minimum is used.", "posterior margin of 5 mm", 5, "posterior"))


@pytest.mark.parametrize("clause", ["a superior extent of 2 cm", "a margin of 2 cm superior to the marker"])
def test_measured_extent(clause):
    p = literal(clause, clause, 2, "superior")
    p["volumes"][1]["steps"][0]["superior_mm"]["unit"] = "cm"
    check(p)


@pytest.mark.parametrize("quote,clause,expected", [
    ("Posteriorly, the margin should not be less than 3 mm.", "Posteriorly, the margin should not", "sentence"),
    ("No margin posteriorly, 5 mm elsewhere", "No margin posteriorly", "sentence"),
    ("5 mm elsewhere, no margin posteriorly", "no margin posteriorly", "sentence"),
    ("No margin posteriorly, 5 mm elsewhere", "No margin posteriorly, 5 mm elsewhere", "clause"),
    ("No margin posteriorly. Add 5 mm elsewhere.", "No margin posteriorly", "pass"),
    ("No margin posteriorly, 0 mm elsewhere", "No margin posteriorly", "sentence"),
    ("0 mm posteriorly, 5 mm elsewhere", "0 mm posteriorly", "sentence"),
])
def test_zero_sentence(quote, clause, expected):
    p = literal(quote, clause, side="posterior")
    step = p["volumes"][1]["steps"][0]
    zero = dict(zero="stated", clauses=[clause], rule_refs=step["rule_refs"])
    step["posterior_mm"] = zero
    if expected == "pass":
        check(p)
        return
    with pytest.raises(ValueError, match="sentence|absence" if expected == "sentence" else "nonzero measurement"):
        check(p)
    if quote.startswith("No margin"):
        zero["evidence_check"] = manual("other")
        if expected == "clause":
            with pytest.raises(ValueError, match="nonzero measurement"):
                check(p)
        else:
            assert check(p)["manual_evidence"]


def test_offset_border():
    with pytest.raises(ValueError, match="missing direction"):
        check(clip_protocol("superior", "above the upper border"))
    report = check(clip_protocol("superior", "above the upper border", "border_orientation"))
    assert [entry["field"] for entry in report["manual_evidence"]] == ["border"]


@pytest.mark.parametrize("quote,clause,border,accepted", [
    ("Superior border: the aortic bifurcation.", "Superior border", "superior", True),
    ("Cranially the volume starts at the level of the femoral heads.", "Cranially", "superior", True),
    ("Cranially the volume starts at the level of the femoral heads.", "Cranially", "inferior", False),
    ("The volume ends 1 cm below the ischial tuberosities.", "below", "inferior", False),
    ("Above the marker", "Above", "superior", False),
    ("Below the marker", "Below", "inferior", False),
    ("1 cm superior", "superior", "superior", False),
    ("10 mm cranially", "cranially", "superior", False),
    ("superior to the femoral heads", "superior", "superior", False),
    ("superior of the two", "superior", "superior", False),
    ("superior from here", "superior", "superior", False),
])
def test_border_context(quote, clause, border, accepted):
    p = clip_protocol(border, clause)
    step = p["volumes"][1]["steps"][0]
    step.pop("offset")
    step["rule_refs"][0]["quote"] = quote
    if accepted:
        check(p)
    else:
        with pytest.raises(ValueError, match="missing direction"):
            check(p)
