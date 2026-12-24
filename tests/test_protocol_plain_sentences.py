"""Positive and negative controls for sentence-level evidence using synthetic records."""
from copy import deepcopy
import json
import shutil
import subprocess

import pytest

from guideline_registry import resolve, validate_protocol
from guideline_registry.protocol_schema import read_json
from test_guideline_protocol import (DATA, SOURCES, TOPICS, VOCAB, always, case, cli,
                                     conflict_protocol, pattern, protocol, schema, states)
from test_guideline_protocol_evidence import check, literal, manual, parameter


@pytest.mark.parametrize("full,part", [
    ("Use a minimum of 5 mm around the entire shape.", "5 mm around the entire shape."),  # W-Q1
    ("Allow 8–12 mm below the lower tip of the box.", "2 mm below the lower tip of the box."),  # W-Q2
    ("Expand by 3 mm inferiorly with exclusion of the dot.", "Expand by 3 mm inferiorly"),  # W-Q3
    ("In the absence of markers use the edge of the shape.", "markers use the edge of the shape."),  # V-08b
    ("No uniform guidance is given. Use a minimum of 5 mm.", "No uniform guidance is given."),  # W-Z3
])
def test_full_passage(tmp_path, full, part):
    rules = tmp_path / "rules"
    shutil.copytree(DATA / "rules", rules)
    path = rules / "synthetic-old.json"
    records = read_json(path)
    records[0]["instruction"]["quote"] = full
    path.write_text(json.dumps(records))
    p = protocol()
    ref = p["facts"]["enabled"]["rule_refs"][0]
    ref["quote"] = part
    with pytest.raises(ValueError, match="quote not found"):
        validate_protocol(p, SOURCES, TOPICS, VOCAB, rules)
    from guideline_registry.protocol_evidence import references
    for citation in references(p):
        if citation["rule_id"] == "switch":
            citation["quote"] = full
    validate_protocol(p, SOURCES, TOPICS, VOCAB, rules)


@pytest.mark.parametrize("text,part", [
    ("8–12 mm", "2 mm"), ("1 to 2 cm", "2 cm"), ("1.5–2 cm", "2 cm"),
    ("≥ 5 mm", "5 mm"), ("+5 mm", "5 mm"), ("5 mm/yr", "5 mm"),
    ("5 mm^2", "5 mm"), ("5 mm%", "5 mm"), ("15 mm", "5 mm"),
    ("Use 5 mm above-mentioned", "5 mm above"), ("5.5 mm", "5 mm"), ("5 mm posteriorly", "5 mm posterior"),
])
def test_clause_boundaries(text, part):
    with pytest.raises(ValueError, match="cuts"):
        check(literal(text, part, 5, evidence_check=manual("other")))


@pytest.mark.parametrize("quote,clause,value,direction", [
    ("The above-mentioned margin is 3 mm.", "above-mentioned margin is 3 mm", 3, "superior"),  # W-A1
    ("Measure 1.1 ± 0.5 cm above.", "0.5 cm above", .5, "superior"),  # W-A2
    ("At least 1.4 cm and 2.2 cm in the axial plane.", "2.2 cm in the axial plane", 2.2, "anterior"),  # W-A3
    ("Use 4 mm of the posterior bladder wall.", "4 mm of the posterior bladder wall", 4, "posterior"),  # W-A4
    ("Use 4 mm posteriorly and four mm posteriorly.", "4 mm posteriorly", 4, "posterior"),
    ("Also apply 4 mm.", "Also apply 4 mm", 4, "superior"),
    ("Use 4 mm posteriorly after 2 days.", "4 mm posteriorly", 4, "posterior"),
    ("Use 4 mm posteriorly and 4 mm anteriorly.", "4 mm posteriorly", 4, "posterior"),
    ("Add 4 mm posteriorly in 2 Gy.", "4 mm posteriorly", 4, "posterior"),
])
def test_plain_distance(quote, clause, value, direction):
    p = literal(quote, clause, value, direction)
    if "cm" in clause:
        p["volumes"][1]["steps"][0][direction + "_mm"]["unit"] = "cm"
    with pytest.raises(ValueError):
        check(p)


@pytest.mark.parametrize("quote", [
    "Apply approx. 5 mm.", "Use a minimum CTV-to-PTV margin of 5 mm.",  # W-B1 W-B2
    "Use 5 mm, at least.", "Use more than 5 mm.", "Use less than 5 mm.",  # W-B3 W-B4
    "Use < 5 mm.", "Use ≈ 5 mm.",
])
def test_hidden_bound(quote):
    with pytest.raises(ValueError, match="qualifier"):
        check(literal(quote, "5 mm", 5))


@pytest.mark.parametrize("prefix", [
    "cannot", "can't", "don't", "doesn't", "shouldn't", "avoid", "neither", "nor", "never",
    "unless", "except", "excluding", "exclusion", "other than", "rather than", "instead of",  # W-N1
    *("Do not apply per " + abbreviation for abbreviation in
      ["et al.", "Fig. 2", "Figs. 3", "vs.", "cf.", "min.", "max.", "ca.", "No. 1", "e.g.", "i.e."]),  # W-N2
])
def test_negation_context(prefix):
    with pytest.raises(ValueError, match="negation"):
        check(literal(prefix + " 5 mm posteriorly.", "5 mm posteriorly", 5, "posterior"))


@pytest.mark.parametrize("unit", ["cm^3", "cm3", "cm³", "mm/yr", "mm/fraction", "min", "days",
                                  "ng/ml", "times", "%", "mm%", "Gy"])
def test_only_lengths(unit):  # W-U1 W-M4
    phrase = f"10 {unit}"
    for extra in ({}, {"evidence_check": manual("table_header")}):
        p = literal(phrase, phrase, 10, **extra)
        if unit.startswith("c"):
            p["volumes"][1]["steps"][0]["margin_mm"]["unit"] = "cm"
        with pytest.raises(ValueError, match="volume, not a length" if unit in ("cm3", "cm³") else "unit"):
            check(p)


def test_zero_limits():  # W-Z0 W-Q4 W-Z1 W-Z2 W-Z3
    with pytest.raises(ValueError, match="zero"):
        check(literal("Use 0 mm.", "0 mm", 0))
    for quote in ["There is no uniform recommendation for PTV margins.", "No measurement is advised."]:
        p = literal(quote, quote)
        step = p["volumes"][1]["steps"][0]
        step["margin_mm"] = dict(zero="stated", clauses=[quote], rule_refs=step["rule_refs"])
        with pytest.raises(ValueError, match="absence"):
            check(p)
    for quote in ["No margin posteriorly, 5 mm elsewhere.", "Use 5 mm posteriorly. Use the same margin.",
                  "Use 3 mm.", "Also include the tip.", "On all sides.", "Isotropic.", "Remaining."]:
        p = literal("Use 5 mm posteriorly.", "5 mm posteriorly", 5, "posterior")
        step = p["volumes"][1]["steps"][0]
        step["anterior_mm"] = dict(zero="not_stated", rule_refs=[dict(step["rule_refs"][0], quote=quote)])
        with pytest.raises(ValueError, match="not_stated"):
            check(p)


def test_option_set():  # W-OPT
    p = protocol()
    p["parameters"]["size"]["options"] = [1]
    with pytest.raises(ValueError, match="extra"):
        check(p)


@pytest.mark.parametrize("quote,clause,border,landmark", [
    ("Set at the posterior bladder wall.", "posterior", "posterior", "centroid"),  # W-A4
    ("Follow the anterior rectal wall.", "anterior", "anterior", "centroid"),  # W-A5
    ("Start 1 cm in the superior direction from the tip.", "superior direction", "superior", "centroid"),  # W-C1
    ("Superior border at the upper end.", "Superior border", "superior", "inferior"),  # W-C2
    ("Use the upper border of the CTV.", "upper border", "superior", "centroid"),  # F-07
])
def test_border_orientation(quote, clause, border, landmark):
    p = protocol()
    step = p["volumes"][1]["steps"][0]
    step.pop("margin_mm")
    step.update(op="limit_extent", inputs=["Shape", "seed"], border=border, landmark=landmark,
                border_clause=clause)
    step["rule_refs"][0]["quote"] = quote
    with pytest.raises(ValueError, match="direction"):
        check(p)
    if "CTV" in quote:
        step["evidence_check"] = manual("border_orientation")
        assert check(p)["review_sheet"][-1]["encoded"]["landmark"] == landmark


def test_anatomical_range():  # W-A4
    text = "1–2 cm of the posterior bladder wall"
    p = parameter(text, text, range=dict(min=1, max=2))
    p["parameters"]["size"]["unit"] = "cm"
    step = p["volumes"][0]["steps"][0]
    step.pop("margin_mm")
    for key in ("anterior", "superior", "inferior", "left", "right"):
        omission = f"No {key} margin."
        step[key + "_mm"] = dict(zero="stated", clauses=[omission],
                                 rule_refs=[dict(step["rule_refs"][0], quote=omission)])
    step["posterior_mm"] = dict(parameter="size")
    with pytest.raises(ValueError, match="missing direction posterior"):
        check(p)


def test_side_clause():  # W-C3
    p = protocol()
    step = p["volumes"][1]["steps"][0]
    step.pop("margin_mm")
    step.update(op="split_side", side="left", inputs=["Shape", "seed"])
    step["rule_refs"][0]["quote"] = "Keep the right side only."
    with pytest.raises(ValueError, match="direction"):
        check(p)
    step["rule_refs"][0]["quote"] = "Keep the left-handed marker."
    with pytest.raises(ValueError, match="direction"):
        check(p)
    step["rule_refs"][0]["quote"] = "Keep the right side only."
    step.update(side="right", side_clause="right side")
    row = check(p)["review_sheet"][-1]
    assert row["encoded"]["direction"] == "right" and row["clause"] == "right side"


@pytest.mark.parametrize("term,qualifier", [
    ("approx.", "approximate"), ("more than", "minimum"), ("greater than", "minimum"),  # F-01 F-02
    ("less than", "maximum"), ("max.", "maximum"), ("<", "maximum"), ("≈", "approximate"),  # F-03
    (">", "minimum"), ("≤", "maximum"), ("≥", "minimum"), ("maximal", "maximum"),
])
def test_qualified_distance(term, qualifier):
    clause = term + " 5 mm"
    report = check(literal("Use " + clause + ".", clause, 5, qualifier=qualifier))
    assert report["qualified_distances"][0]["qualifier"] == qualifier


def test_directional_bounds():  # F-01 F-02 F-03
    check(literal("Expand by approx. 5 mm posteriorly.", "approx. 5 mm posteriorly", 5, "posterior",
                  qualifier="approximate"))
    check(literal("Include more than 5 mm below the marker.", "more than 5 mm below", 5, "inferior",
                  qualifier="minimum"))
    check(literal("Use 5 mm or less.", "5 mm or less", 5, qualifier="maximum"))
    with pytest.raises(ValueError, match="negation"):
        check(literal("Use 5 mm elsewhere; except for this shape.", "5 mm", 5))


def test_manual_bounds():  # F-04 F-09a F-09b W-M4b
    q = "Include at least the proximal 1.4 cm and 2.2 cm in the axial plane."
    p = literal(q, "2.2 cm", 2.2, qualifier="minimum", evidence_check=manual("other"))
    node = p["volumes"][1]["steps"][0]["margin_mm"]
    node["unit"] = "cm"
    assert check(p)["qualified_distances"][0]["value_mm"] == 22
    del node["qualifier"]
    with pytest.raises(ValueError, match="qualifier"):
        check(p)
    for quote in ["Around the CTV, use 5 mm.", "Consensus about a 5 mm margin."]:
        report = check(literal(quote, "5 mm", 5, evidence_check=manual("bound_not_applicable")))
        assert report["review_sheet"][-1]["sentence"] == quote + " contract"
    for text in ["≥ 5", "≥ 5 mm", "at least 5 mm", "5 mm maximum", "approx. 5 mm"]:
        with pytest.raises(ValueError):
            check(literal(text, text, 5, evidence_check=manual("bound_not_applicable")))


@pytest.mark.parametrize("clause,unit,fields", [
    ("5 mm to 1 cm", "mm", dict(range=dict(min=5, max=10))),  # F-05a
    ("5 mm to 1 cm", "cm", dict(range=dict(min=.5, max=1))),  # F-05b
    ("5 mm or 1 cm", "mm", dict(options=[5, 10])),  # F-05c
    ("3, 5 and 7 mm", "mm", dict(options=[3, 5, 7])),  # F-11a
    ("3, 5, and 7 mm", "mm", dict(options=[3, 5, 7])),
])
def test_complete_parameter(clause, unit, fields):
    p = parameter(clause, clause, **fields)
    p["parameters"]["size"]["unit"] = unit
    assert check(p)["review_sheet"][0]["encoded"] == dict(fields, unit=unit)


def test_omitted_direction():  # F-06 F-08a F-08b
    q = "Expand 3 mm in all directions except for the superior direction."
    p = literal(q, q, side="superior")
    step = p["volumes"][1]["steps"][0]
    zero = step["superior_mm"] = dict(zero="stated", rule_refs=step["rule_refs"],
        clauses=["except for the superior direction"], evidence_check=manual("other"))
    assert check(p)["manual_evidence"][0]["field"] == "superior_mm"
    for reason in ("spelled_number", "negation_not_applicable"):
        zero["evidence_check"] = manual(reason)
        with pytest.raises(ValueError):
            check(p)
    del zero["evidence_check"]
    zero["clauses"] = ["No margin superiorly."]
    zero["rule_refs"][0]["quote"] = "No margin superiorly. Add 5 mm elsewhere."
    assert not check(p)["manual_evidence"]
    p = literal("Contract 5 mm posteriorly. Do not include the dot.", "Contract 5 mm posteriorly.", 5, "posterior")
    assert "Contract 5 mm posteriorly." in {r["sentence"] for r in check(p)["review_sheet"]}


@pytest.mark.parametrize("term,side", [
    ("bilaterally", "left"), ("supero-inferior", "superior"), ("cranio-caudal", "inferior"),
    ("antero-posterior", "anterior"), ("left-right", "left"), ("SI", "inferior"), ("CC", "superior"),
    ("LR", "right"), ("AP", "posterior"), ("posterolaterally", "posterior"), ("antero-laterally", "anterior"),
    ("on all sides", "anterior"), ("3D", "superior"), ("elsewhere", "anterior"),
])
def test_direction_phrases(term, side):  # F-10
    clause = "5 mm " + term
    quote = ("No margin posteriorly, " if term == "elsewhere" else "Add ") + clause + "."
    extra = {}
    if term != "on all sides":
        extra["evidence_check"] = manual("other" if term == "elsewhere" else "direction_implied")
    check(literal(quote, clause, 5, side, **extra))


def test_table_separator_and_sign():  # F-12 F-13
    check(literal("Table 3 – 4 mm", "4 mm"))
    check(literal("Add +5 mm posteriorly.", "+5 mm posteriorly", 5, "posterior"))


@pytest.mark.parametrize("quote,clause,value,side,reason", [
    ("Use 5 mm.", "Use", 99, None, "spelled_number"),  # W-M1
    ("Use 5 mm.", "Use", 99, None, "other"),
    ("Use 5 mm.", "Use", 99, None, "direction_implied"),
    ("Use four mm.", "four mm", 99, None, "spelled_number"),
    ("Use 8–12 mm.", "8–12 mm", 8, None, "other"),  # W-M2
    ("Use 5 mm in all directions except posteriorly, where 3 mm applies.", "5 mm", 5,
     "posterior", "direction_implied"),  # W-M3
    ("Apply 5 mm anteriorly.", "5 mm anteriorly", 5, "posterior", "direction_implied"),  # W-M3b
])
def test_manual_limits(quote, clause, value, side, reason):
    with pytest.raises(ValueError):
        check(literal(quote, clause, value, side, evidence_check=manual(reason)))


def test_conflict_witnesses():  # W-SC1 W-SC2
    p = conflict_protocol()
    pair = validate_protocol(p, SOURCES, TOPICS, {k: v for k, v in VOCAB.items() if k != "colour"})["conflict_witnesses"]["colour"]
    assert {k for k in pair[0] if pair[0][k] != pair[1][k]} == {"colour"}
    plans = [resolve(p, dict(pattern(), facts=f), SOURCES, states())[1] for f in pair]
    first, second = [[v["status"] for v in plan["volumes"]] for plan in plans]
    assert first != second
    red, blue = p["facts"]["colour"]["readings"].values()
    saved = deepcopy(red)
    red.update(deepcopy(blue))
    red["rule_refs"][0]["quote"] += "."
    with pytest.raises(ValueError, match="distinct citation"):
        validate_protocol(p, SOURCES, TOPICS, {k: v for k, v in VOCAB.items() if k != "colour"})
    red.update(saved)
    for volume in p["volumes"]:
        volume["include_when"]["any"].insert(0, always(volume))
    with pytest.raises(ValueError, match="never changes"):
        validate_protocol(p, SOURCES, TOPICS, {k: v for k, v in VOCAB.items() if k != "colour"})


def test_variant_satisfiability():  # W-V1 W-V2
    p = protocol("variants")
    v = p["volumes"][0]
    on, off = v["variants"]
    refs = v["rule_refs"]
    p["facts"]["flags"] = dict(type="enum_set", values=list("abcdefghijklm"),
                               question="Which flags?", scope="protocol", rule_refs=refs)
    v.update(exclusivity="checked_at_run_time")
    on["when"] = dict(all=[on["when"], dict(known="flags", rule_refs=refs)], rule_refs=refs)
    off["when"] = on["when"]
    with pytest.raises(ValueError, match="identical"):
        check(p)
    off["when"] = dict(all=[on["when"], {"not": on["when"], "rule_refs": refs}], rule_refs=refs)
    with pytest.raises(ValueError, match="unreachable"):
        check(p)


def test_saved_record_and_cli(tmp_path, monkeypatch):  # V-03 V-04 V-04b V-05 V-06 V-09
    monkeypatch.setenv("GUIDELINE_QUOTES_DIR", str(tmp_path / "quotes"))
    data = tmp_path / "index"
    shutil.copytree(DATA, data)
    path = data / "protocols/synthetic-switch.json"
    record = path.with_name(path.name + ".verification.json")
    sheet = tmp_path / "review.md"
    rules = data / "rules"
    common = ["--data-dir", data, "--today", "2005-04-02"]
    assert "synthetic-pattern" not in cli("list", *common, "--protocol", path).stdout
    out = cli("verify", *common, "--protocol", path, "--rules-dir", rules, "--sheet", sheet)
    saved = read_json(record)
    schema("protocol-verification", saved)
    assert saved["protocol_id"] == path.stem and saved["date"] == "2005-04-02"
    assert sheet.read_text() in out.stdout
    assert saved["review_sheet"][0]["encoded"]["options"] == [1, 2]
    texts = read_json(tmp_path / "quotes/synthetic-switch.json")
    assert texts[saved["review_sheet"][0]["sentence"]] == "Expand by 1 mm or 2 mm."
    assert "Test grow" in sheet.read_text()

    def plan(status, *flags):
        cli(*common, "--protocol", path.stem, "--facts", data / "case.json", "--output-dir", tmp_path, *flags)
        result = read_json(tmp_path / "target_plan.json")
        assert result["evidence_verification"]["status"] == status
        assert read_json(tmp_path / "target_spec.json")["evidence_verification"] == status
        return result

    assert plan("verified", "--rules-dir", rules)["evidence_verification"]["date"] == "2005-04-02"
    for edits, status, message in [
        (dict(tool_version="0.1"), "stale", "tool version"),
        (dict(date="invalid", rules_sha256="bad"), "absent", "Invalid verification record"),
        (dict(protocol_id="synthetic-pattern"), "foreign", "synthetic-pattern"),
        (dict(review_sheet=[{}]), "absent", "Invalid verification record"),
        (dict(review_sheet=[dict(saved["review_sheet"][0], mode="manual")]), "absent", "Invalid verification record"),
        (dict(review_sheet=[dict(saved["review_sheet"][0], encoded={})]), "absent", "Invalid verification record"),
    ]:
        record.write_text(json.dumps(dict(saved, **edits)))
        assert any(message in w["message"] for w in plan(status)["warnings"])
    legacy = {k: v for k, v in saved.items() if k not in ("review_sheet", "protocol_id")}
    record.write_text(json.dumps(dict(legacy, tool_version="1.1")))
    plan("stale")
    record.write_text("{")
    assert any(w["code"] == "evidence_verification_invalid" for w in plan("absent")["warnings"])
    record.write_text(json.dumps(saved))
    source = rules / "synthetic-old.json"
    records = read_json(source)
    records[1]["comment"] = "Different record metadata"
    source.write_text(json.dumps(records))
    plan("stale", "--rules-dir", rules)
    del records[1]["comment"]
    records[1]["additional"] = dict(quote="Use another shape.", locator="Additional test")
    source.write_text(json.dumps(records))
    assert any("rule records" in w["message"] for w in plan("stale", "--rules-dir", rules)["warnings"])
    plan("verified")
    record.unlink()
    plan("absent")


def test_cli_limits(tmp_path):
    path = tmp_path / "facts.json"
    path.write_text(json.dumps(case(parameter_selections={})))
    args = ["--protocol", "synthetic-switch", "--facts", path, "--output-dir", tmp_path]
    for flag, number in [("--max-age-days", -1), ("--max-combinations", 0)]:
        with pytest.raises(subprocess.CalledProcessError) as caught:
            cli(*args, flag, str(number))
        assert flag[2:].replace("-", "_") in caught.value.stderr
    cli(*args, "--max-combinations", "1")
    plan = read_json(tmp_path / "target_plan.json")
    assert plan["volumes"][0]["unresolved_parameters"] == ["size"]
    cli(*args, "--max-combinations", "2")
    assert len(read_json(tmp_path / "target_plan.json")["volumes"][0]["outputs"]) == 2
    path.write_text('{"facts": {}, "facts": {}}')
    with pytest.raises(subprocess.CalledProcessError) as caught:
        cli(*args)
    assert "duplicate key facts" in caught.value.stderr


@pytest.mark.parametrize("mark", "\u200b\u200c\u200d\ufeff")
def test_invisible_characters(mark):
    quote = f"Use 1{mark}5 mm."
    p = literal(quote, f"15 m{mark}m", 15)
    check(p)
    assert p["volumes"][1]["steps"][0]["rule_refs"][0]["quote"] == quote + " contract"
    with pytest.raises(ValueError):
        check(literal(quote, "5 mm", 5))


@pytest.mark.parametrize("prefix,axis", [("postero", "posterior"), ("antero", "anterior"),
                                         ("supero", "superior"), ("infero", "inferior")])
@pytest.mark.parametrize("join", ["", "-"])
@pytest.mark.parametrize("suffix,axes", [("laterally", ["left", "right"]), ("medial", ["left", "right"]),
                                          ("superiorly", ["superior"])])
def test_compounds(prefix, axis, join, suffix, axes):
    if axis in axes:
        suffix, axes = "anteriorly", ["anterior"]
    quote = f"Use 5 mm {prefix}{join}{suffix}."
    p = literal(quote, quote, 5, axis)
    with pytest.raises(ValueError, match="direction"):
        check(p)
    check(literal(quote, quote, 5, axis, evidence_check=manual("direction_implied")))
    step = p["volumes"][1]["steps"][0]
    for other in axes:
        step[other + "_mm"] = deepcopy(step[axis + "_mm"])
    report = check(p)
    assert all(row["operation"] for row in report["review_sheet"])
    step[axis + "_mm"]["evidence_check"] = manual("direction_implied")
    with pytest.raises(ValueError, match="automatic check passes"):
        check(p)


@pytest.mark.parametrize("qualifier,word,value,relation,bad", [
    ("minimum", "at least", 5, "above", 1), ("maximum", "at most", 1, "below", 5)])
def test_open_range(qualifier, word, value, relation, bad, synthetic_ct, tmp_path):
    from test_protocol_resolution import exported

    phrase = word + " 2–4 mm"
    p = parameter(phrase, phrase, range=dict(min=2, max=4), qualifier=qualifier)
    spec, plan = resolve(p, case(parameter_selections={"size": value}), SOURCES, states())
    notice = f"{relation} the printed range, permitted by the {qualifier}"
    assert notice in json.dumps(spec) and notice in json.dumps(plan)
    items, labels = exported(spec, tmp_path, synthetic_ct)
    assert notice in json.dumps(items["Shape"]) and notice in labels["Shape"]
    for invalid in (bad, -1):
        with pytest.raises(ValueError, match="outside documented"):
            resolve(p, case(parameter_selections={"size": invalid}), SOURCES, states())



def test_cut_review_names_subject_and_reference():
    from test_protocol_review import clip_protocol

    p = clip_protocol("superior", "above the upper border", "border_orientation")
    assert {r["operation"] for r in check(p)["review_sheet"]} == {
        "expand seed", "cut Shape with an offset from the upper end of seed"}
