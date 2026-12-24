"""Clause checks use invented instructions and the synthetic switch protocol."""
import json
import shutil

import pytest

from guideline_registry import resolve, validate_protocol
from guideline_registry.evidence_text import WHAT_TO_CHECK
from guideline_registry.protocol_schema import check_schema
from test_guideline_protocol import DATA, SOURCES, TOPICS, VOCAB, case, cli, protocol, schema, states


def check(p):
    return validate_protocol(p, SOURCES, TOPICS, VOCAB)


def literal(quote, clause, value=4, side=None, **extra):
    # The trim step contracts, so the cited sentence must state the operation.
    quote = quote.rstrip()
    quote = quote[:-1] + " contract" + quote[-1] if quote.endswith(("?", "!")) else quote + " contract"
    p = protocol()
    step = p["volumes"][1]["steps"][0]
    refs = [dict(step["rule_refs"][0], quote=quote)]
    step["rule_refs"] = refs
    if side:
        step.pop("margin_mm")
        for key in ("anterior", "posterior", "superior", "inferior", "left", "right"):
            omission = f"No {key} margin."
            step[key + "_mm"] = dict(zero="stated", clauses=[omission],
                                     rule_refs=[dict(refs[0], quote=omission)])
    step[(side or "margin") + "_mm"] = dict(value=value, unit="mm", rule_refs=refs, clauses=[clause], **extra)
    return p


def parameter(quote, *clauses, **extra):
    # The grow step expands, so the cited sentence must tie the distance to the target.
    quote = quote.rstrip()
    quote = quote[:-1] + " expansion" + quote[-1] if quote.endswith(("?", "!")) else quote + " expansion"
    p = protocol()
    param = p["parameters"]["size"]
    refs = [dict(param["rule_refs"][0], quote=quote)]
    p["parameters"]["size"] = dict(label="margin size", unit="mm", rule_refs=refs,
                                   clauses=list(clauses), **extra)
    return p


@pytest.mark.parametrize("phrase", ["2–4 mm", "2 mm to 4 mm", "2- to 4-mm", "between 2 and 4 mm",
                                    "2-4mm"])
def test_complete_range(phrase):
    quote = f"Choose a distance of {phrase} for the square."
    check(parameter(quote, phrase, range=dict(min=2, max=4)))
    with pytest.raises(ValueError, match="same ends"):
        check(parameter(quote, phrase, range=dict(min=2, max=3)))
    for clause in (phrase, phrase[phrase.rindex("4"):]):
        with pytest.raises(ValueError, match=r"Trimmed.trim.margin_mm.*(range parameter|cuts)"):
            check(literal(quote, clause))
        with pytest.raises(ValueError, match="range parameter|cuts"):
            check(parameter(quote, clause, options=[4]))


@pytest.mark.parametrize("prefix", ["A3 to", "1 3 to", "Table 3 —"])
def test_incidental_range_start(prefix):
    quote = f"Use the template {prefix} 4 mm for this square."
    if prefix == "1 3 to":
        with pytest.raises(ValueError):
            check(literal(quote, "4 mm"))
    else:
        check(literal(quote, "4 mm"))
    with pytest.raises(ValueError):
        check(parameter(quote, quote[quote.index("3"):quote.index(" mm")+3], range=dict(min=3, max=4)))


def test_option_coverage_and_unit():
    quote = "The square takes 4 or 6 mm, the circle takes 8 mm."
    with pytest.raises(ValueError, match="one list"):
        check(parameter(quote, "4 or 6 mm, the circle takes 8 mm", options=[4, 6, 8]))
    with pytest.raises(ValueError, match="array length"):
        check(parameter(quote, "4 or 6 mm", "8 mm", options=[4, 6, 8]))
    with pytest.raises(ValueError, match="absent"):
        check(parameter(quote, "4 or 6 mm", options=[4, 8]))
    with pytest.raises(ValueError, match="cuts"):
        check(literal(quote, "6 mm", 6))
    with pytest.raises(ValueError, match="wrong unit"):
        check(parameter("Choose from 4 cm or 6 mm.", "4 cm or 6 mm", options=[4, 6]))
    with pytest.raises(ValueError, match="ambiguous"):
        check(literal("Make the edge 4,000 mm wide.", "4,000 mm"))
    with pytest.raises(ValueError, match="cuts"):
        check(literal("Make the edge 14 mm wide.", "4 mm"))


@pytest.mark.parametrize("direction,term", [
    ("superior", "cephalic"), ("inferior", "caudad"), ("inferior", "cranio-caudally"),
    ("superior", "craniocaudally"), ("anterior", "AP"), ("posterior", "antero-posterior"),
    ("left", "medially"), ("right", "transverse"), ("left", "axially"), ("posterior", "radial"),
    ("right", "mediolateral"), ("anterior", "uniformly"), ("superior", "isotropically"),
    ("inferior", "in all other directions"), ("posterior", "for other margins"),
])
def test_direction_words(direction, term):
    clause = f"4 mm {term}"
    p = literal(f"Reduce the square by {clause}.", clause, side=direction)
    if term in ("transverse", "axially", "medially"):
        with pytest.raises(ValueError, match="direction"):
            check(p)
        return
    if term in ("cranio-caudally", "craniocaudally", "AP", "antero-posterior", "mediolateral"):
        from guideline_registry.protocol_evidence import OPPOSITE
        step = p["volumes"][1]["steps"][0]
        step[OPPOSITE[direction]+"_mm"] = step[direction+"_mm"]
    check(p)


@pytest.mark.parametrize("name,side", [
    ("superior vena cava", "superior"), ("inferior mesenteric", "inferior"),
    ("anterior superior iliac spine", "anterior"), ("posterior inferior iliac spine", "inferior"),
    ("superior rectal", "superior"), ("inferior gluteal", "inferior"), ("inferior vesical", "inferior"),
    ("superior pubic rami", "superior"), ("inferior pubic ramus", "inferior"),
    ("inferior epigastric", "inferior"), ("superior hypogastric", "superior"),
])
def test_anatomical_direction_mask(name, side):
    quote = f"Reduce by 4 mm near the {name} marker."
    with pytest.raises(ValueError, match="missing direction"):
        check(literal(quote, "4 mm near the " + name.split(side)[0] + side, side=side))
    with pytest.raises(ValueError, match="missing direction"):
        check(literal(quote.replace("near", "around"), "4 mm around", side=side,
                      evidence_check=manual("bound_not_applicable")))


def test_direction_exception_and_swap():
    quote = "Take 4 mm radially and 2 mm ventrally."
    with pytest.raises(ValueError, match="separately"):
        check(literal(quote, "4 mm radially", side="anterior"))
    with pytest.raises(ValueError, match="direction"):
        check(literal(quote, "4 mm radially", side="posterior"))
    with pytest.raises(ValueError, match="one measurement|direction"):
        check(literal(quote, quote, side="anterior"))
    for word in ("except", "no", "excluding", "without", "but"):
        clause = f"4 mm {word} anterior"
        with pytest.raises(ValueError, match="negation"):
            check(literal(f"Reduce by {clause} margin.", clause, side="anterior"))
    with pytest.raises(ValueError, match="own cited quote"):
        check(literal(quote, "4 mm ventrally", side="anterior"))


@pytest.mark.parametrize("qualifier,phrases", [
    ("minimum", ["at least", "minimum", "minimal", "not less than", "no less than", "≥", ">="]),
    ("maximum", ["up to", "maximum", "no more than", "not more than", "at most", "≤", "<="]),
    ("approximate", ["approximately", "approx", "about", "roughly", "circa", "~"]),
])
def test_bound_words(qualifier, phrases):
    for phrase in phrases:
        clause = f"{phrase} 4 mm"
        quote = f"Reduce the square by {clause}."
        check(literal(quote, clause, qualifier=qualifier))
        with pytest.raises(ValueError, match="qualifier"):
            check(literal(quote, clause))
        with pytest.raises(ValueError, match="qualifier"):
            check(literal(quote, "4 mm", qualifier=qualifier))


def test_qualified_plan_and_annotations():
    p = literal("Use at least 4 mm dorsally.", "at least 4 mm dorsally", side="posterior", qualifier="minimum")
    param = p["parameters"]["size"]
    param.update(unit="cm", clauses=["about 1 or 2 cm"], qualifier="approximate")
    param["rule_refs"][0]["quote"] = "Expand by about 1 or 2 cm."
    spec, plan = resolve(p, case(parameter_selections={}), SOURCES, states())
    schema("target-plan", plan)
    schema("target-spec", spec)
    assert plan["volumes"][1]["qualified_distances"] == [
        dict(step="trim", field="posterior_mm", qualifier="minimum", value=4, unit="mm", value_mm=4, rule_id="trim")]
    assert plan["volumes"][0]["qualified_distances"][0]["value_mm"] == [10, 20]
    for item, mm in zip(spec["structures"], [10, 20, 4, 4]):
        assert any(f"built at {mm} mm" in key for key in item["annotations"]["parameters"])


def manual(reason):
    return dict(mode="manual", reason_code=reason, note="Check the square in the source.")


def test_manual_plan_and_cli(tmp_path):
    p = literal("Reduce the square by four mm.", "four mm", evidence_check=manual("spelled_number"))
    report = check(p)
    expected = [dict(volume="Trimmed", step="trim", field="margin_mm", rule_id="trim",
                     reason_code="spelled_number", note="Check the square in the source.")]
    assert report["manual_evidence"] == expected
    _, plan = resolve(p, case(), SOURCES, states())
    schema("target-plan", plan)
    assert plan["manual_evidence"] == [dict(expected[0], what_to_check=[WHAT_TO_CHECK["spelled_number"]])]
    assert plan["warnings"][-1]["code"] == "manual_evidence"
    _, plan = resolve(p, case(facts={"enabled": False}), SOURCES, states())
    assert not plan["manual_evidence"] and all(w["code"] != "manual_evidence" for w in plan["warnings"])
    with pytest.raises(ValueError, match="locator"):
        validate_protocol(p, SOURCES, TOPICS, VOCAB, DATA / "rules")
    data = tmp_path / "data"
    shutil.copytree(DATA, data)
    (data / "protocols/synthetic-switch.json").write_text(json.dumps(p))
    out = cli("validate", "--data-dir", data).stdout
    assert "manual_evidence" in out and "spelled_number" in out and "Trimmed" in out


def test_manual_guardrails():
    quote = "Reduce the square by 4 mm."
    with pytest.raises(ValueError, match="automatic check passes"):
        check(literal(quote, "4 mm", evidence_check=manual("other")))
    with pytest.raises(ValueError, match="own cited quote"):
        check(literal(quote, "four", evidence_check=manual("spelled_number")))
    with pytest.raises(ValueError, match="note"):
        check(literal(quote, "square", evidence_check=dict(manual("other"), note="a" * 201)))
    for token in ["14", "4.2", "4,5", "A4"]:
        with pytest.raises(ValueError, match="numeric token"):
            check(literal(f"{token}", "4", evidence_check=manual("table_header")))
    p = parameter("4 or 6 mm except on Monday", "4 or 6 mm", options=[4, 6],
                  evidence_check=manual("negation_not_applicable"))
    _, plan = resolve(p, case(parameter_selections={}), SOURCES, states())
    check_schema(plan, "target-plan")
    assert plan["manual_evidence"][0]["parameter"] == "size"


def test_manual_border():
    p = protocol()
    step = p["volumes"][1]["steps"][0]
    step.pop("margin_mm")
    step.update(op="limit_extent", inputs=["Shape", "seed"], landmark="centroid", border="left",
                border_clause="shape", evidence_check=manual("border_orientation"))
    with pytest.raises(ValueError, match="measurement"):
        check(p)
    step["rule_refs"][0]["quote"] = "Limit the shape."
    _, plan = resolve(p, case(), SOURCES, states())
    assert plan["manual_evidence"][0]["field"] == "border"
    step["border_clause"] = "left"
    step["rule_refs"][0]["quote"] = "Limit the left side of the square."
    assert check(p)["manual_evidence"]
    step["rule_refs"][0]["quote"] = "Limit the left border."
    with pytest.raises(ValueError, match="automatic check passes"):
        check(p)


def test_qualified_options_by_rule():
    p = parameter("Increase the square by about 2 mm.", "about 2 mm", "about 3 mm",
                  options=[2, 3], qualifier="approximate")
    refs = p["parameters"]["size"]["rule_refs"]
    refs.append(dict(refs[0], rule_id="second", quote="Increase the square by about 3 mm."))
    with pytest.raises(ValueError, match="array length"):
        check(p)


def test_selected_variant_evidence():
    p = protocol("variants")
    volume = p["volumes"][0]
    branch = volume["variants"][0]
    distance = branch["steps"][0]["margin_mm"]
    distance.update(clauses=["0.15 cm"], evidence_check=manual("other"))
    distance["rule_refs"][0]["quote"] = "Use 0.15 cm for a 4 cm square."
    assert check(p)["manual_evidence"][0]["variant"] == branch["id"]
    for flag in [True, False]:
        _, plan = resolve(p, case(protocol_id=p["id"], facts=dict(enabled=flag), parameter_selections={}),
                          SOURCES, states())
        check_schema(plan, "target-plan")
        assert bool(plan["manual_evidence"]) == flag


def test_table_range_tokens():
    p = parameter("2–4", "2-4", range=dict(min=2, max=4),
                  evidence_check=manual("table_header"))
    with pytest.raises(ValueError, match="unit"):
        check(p)
    p["parameters"]["size"]["range"]["max"] = 5
    with pytest.raises(ValueError, match="numeric token"):
        check(p)


def test_stated_zero():
    quote = "Contract 4 mm anteriorly. No superior margin."
    p = literal(quote, "4 mm anteriorly", side="anterior")
    step = p["volumes"][1]["steps"][0]
    step["superior_mm"].update(zero="stated", clauses=["No superior margin."], rule_refs=step["rule_refs"])
    step["inferior_mm"] = dict(zero="not_stated", rule_refs=step["rule_refs"])
    schema("guideline-protocol", p)
    spec, plan = resolve(p, case(), SOURCES, states())
    schema("target-plan", plan)
    zeros = {item["field"]: item for item in plan["volumes"][1]["zero_distances"]}
    assert zeros["superior_mm"] == dict(step="trim", field="superior_mm", **step["superior_mm"])
    assert zeros["inferior_mm"]["zero"] == "not_stated"
    assert spec["structures"][1]["steps"][0]["superior_mm"] == 0


@pytest.mark.parametrize("clause", ["superior vena cava", "No inferior margin", "No superior 4 mm",
                                   "No upper 0.5 centimetres", "all directions", "superiorly", "superior 3-mm"])
def test_stated_zero_evidence(clause):
    quote = "Contract 4 mm anteriorly."
    evidence = "omitted" if clause == "superiorly" else clause
    p = literal(quote, "4 mm anteriorly", side="anterior")
    step = p["volumes"][1]["steps"][0]
    step["superior_mm"].update(zero="stated", clauses=[clause], rule_refs=[dict(step["rule_refs"][0], quote=evidence)])
    with pytest.raises(ValueError, match="superior_mm"):
        check(p)
