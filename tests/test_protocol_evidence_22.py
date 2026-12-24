"""Regression cases for the evidence and verification record checks."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from guideline_registry import resolve, validate_protocol
from guideline_registry.protocol_schema import read_json
from guideline_registry.protocol_verification import (
    checker_digest, sheet_markdown, write_verification,
)
from test_guideline_protocol import DATA, SOURCES, TOPICS, VOCAB, case, protocol, schema, states
from test_guideline_protocol_evidence import check, literal, manual, parameter
from test_protocol_resolution import exported


@pytest.mark.parametrize("fraction,value", [("½", .5), ("1/2", .5), ("3/4", .75), ("3⁄4", .75)])
def test_fraction(fraction, value):
    phrase = fraction + " mm"
    with pytest.raises(ValueError):
        check(parameter(phrase, phrase, options=[1, 2] if value == .5 else [3, 4]))
    for number in (value, 1, 2, 3, 4):
        with pytest.raises(ValueError):
            check(literal(phrase, phrase, number))
    p = literal(phrase, phrase, value, evidence_check=manual("fraction"))
    assert phrase in sheet_markdown(p["id"], check(p))
    with pytest.raises(ValueError):
        check(literal(phrase, phrase, 2, evidence_check=manual("fraction")))


@pytest.mark.parametrize("stop", "i.v. etc. e.g. i.e. ref. Sec. Fig. vs. approx. no. cf. al. Q.".split())
def test_abbreviation(stop):
    with pytest.raises(ValueError, match="negation"):
        check(literal(f"Do not use {stop} Expand 5 mm.", "5 mm", 5))
    with pytest.raises(ValueError, match="negation"):
        check(literal("Do not use contrast. expand 5 mm.", "5 mm", 5))
    check(literal("Do not use contrast. Expand 5 mm.", "5 mm", 5))


@pytest.mark.parametrize("quote,side,reason", [
    ("Expand 5 mm anteriorly.", "posterior", "direction_implied"),
    ("Do not expand by 5 mm.", None, "table_header"),
    ("Do not expand by 5 mm.", None, "direction_implied"),
    ("Expand 5 mm anteriorly, not posteriorly.", "posterior", "negation_not_applicable"),
    ("Use a minimum CTV-to-PTV margin of 5 mm.", None, "bound_not_applicable"),
    ("Use a maximum isotropic margin of 5 mm.", None, "bound_not_applicable"),
    ("Include at least the 5 mm rim.", None, "bound_not_applicable"),
    ("Use 5 mm for prostate and 10 mm for nodes.", None, "table_header"),
    ("Do not expand 5 mm posteriorly.", "posterior", "direction_implied"),
    ("Use at least 5 mm posteriorly.", "posterior", "direction_implied"),
    ("Use 5 mm anteriorly and 3 mm posteriorly.", "posterior", "direction_implied"),
])
def test_scoped_reason(quote, side, reason):
    with pytest.raises(ValueError):
        check(literal(quote, "5 mm", 5, side, evidence_check=manual(reason)))


@pytest.mark.parametrize("pair,axes", [
    ("anterior-posterior", ("anterior", "posterior")), ("A-P", ("anterior", "posterior")),
    ("superior-inferior", ("superior", "inferior")), ("S-I", ("superior", "inferior")),
    ("cranial-caudal", ("superior", "inferior")), ("medial-lateral", ("left", "right")),
    ("medio-lateral", ("left", "right")), ("right-left", ("left", "right")),
    ("L-R", ("left", "right")),
])
@pytest.mark.parametrize("separator", ["-", "/"])
def test_pair(pair, axes, separator):
    text = "Expand 5 mm " + pair.replace("-", separator)
    with pytest.raises(ValueError, match="direction"):
        check(literal(text, text, 5))
    p = literal(text, text, 5, axes[0])
    step = p["volumes"][1]["steps"][0]
    step[axes[1] + "_mm"] = deepcopy(step[axes[0] + "_mm"])
    check(p)


@pytest.mark.parametrize("phrase", [
    "at the SI joint", "in LR patients", "cc", "ap", "s-i", "as described above", "see below",
    "for lower risk", "back to baseline", "capsule left intact", "is left unmodified",
    "right after fusion", "toward the anterior sacrum", "near the inferior pubic symphysis",
    "at the anterior mesorectum", "near the lateral obturator internus",
])
def test_false_direction(phrase):
    text = "Expand 5 mm " + phrase
    check(literal(text, text, 5))
    with pytest.raises(ValueError):
        check(literal(text, text, 5, "superior"))


@pytest.mark.parametrize("text", [
    "Expand 5 mm posteriorly toward the anterior rectal wall.",
    "The posterior margin is 5 mm.", "Use a 5 mm posterior margin.",
])
def test_margin(text):
    check(literal(text, text, 5, "posterior"))
    with pytest.raises(ValueError):
        check(literal(text, text, 5, "anterior"))


@pytest.mark.parametrize("qualifier,terms", [
    ("minimum", "⩾|≧|min|min.|over|more than|exceeding"),
    ("maximum", "⩽|≦|max|max.|under|less than|up to"),
    ("approximate", "∼|≃|≅|ca|ca.|circa|nearly|almost"),
    ("optional", "may|may be considered|optional|can be"),
])
def test_qualifier(qualifier, terms):
    for term in terms.split("|"):
        text = term + " 5 mm"
        check(literal(text, text, 5, qualifier=qualifier))
        with pytest.raises(ValueError, match="qualifier"):
            check(literal(text, text, 5))


def test_optional_export(tmp_path, synthetic_ct):
    text = "A 2 mm margin may be considered."
    p = parameter(text, "2 mm", options=[2], qualifier="optional")
    assert "optional distance" in sheet_markdown(p["id"], check(p))
    spec, plan = resolve(p, case(parameter_selections={"size": 2}), SOURCES, states())
    schema("target-plan", plan)
    schema("target-spec", spec)
    assert "optional distance" in json.dumps(plan)
    _, labels = exported(spec, tmp_path, synthetic_ct)
    assert labels["Shape"].count("optional distance") == 1
    with pytest.raises(ValueError):
        check(literal("Expand 5 mm.", "5 mm", 5, qualifier="optional"))


@pytest.mark.parametrize("extra", ["10:", "(10)", "10 to 15", "1", "3 ×", "two", "minus", "negative",
                                   "respectively", "4 Gy", "twenty-five"])
def test_residue(extra):
    with pytest.raises(ValueError):
        check(literal(f"Expand {extra} 5 mm.", "5 mm", 5))


@pytest.mark.parametrize("identifier", ["T3", "N2", "L5", "-".join(f"S{i}" for i in (1, 2)), "CTV1", "3D"])
def test_identifiers(identifier):
    check(literal(f"For {identifier} expand 5 mm (0.5 cm).", "5 mm", 5))
    with pytest.raises(ValueError):
        check(literal(f"For {identifier} expand 5 mm (0.6 cm).", "5 mm", 5))


@pytest.mark.parametrize("unit", ["mM", "mm Hg", "mmHg", "mm per year", "mm squared", "mm cubed", "mm²", "mm³"])
def test_nonlength(unit):
    with pytest.raises(ValueError):
        check(literal("5 " + unit, "5 " + unit, 5))


@pytest.mark.parametrize("unit", ["millimeter", "millimetres", "centimeters", "centimetre"])
def test_unit(unit):
    text = "5 " + unit
    p = literal(text, text, 5)
    p["volumes"][1]["steps"][0]["margin_mm"]["unit"] = unit[0] + "m"
    check(p)


def zero(text, reason=None):
    p = literal(text, text, 5, "posterior")
    node = p["volumes"][1]["steps"][0]["posterior_mm"]
    del node["value"], node["unit"]
    node["zero"] = "stated"
    if reason:
        node["evidence_check"] = manual(reason)
    return p


@pytest.mark.parametrize("term", ["0mm", "0-mm", "0.0 mm", "zero mm"])
def test_asserted_zero(term):
    check(zero(f"Use a {term} posterior margin."))
    with pytest.raises(ValueError):
        check(zero(f"A {term} posterior margin is inadequate."))
    with pytest.raises(ValueError):
        check(zero("If there is no margin posteriorly, repeat MRI."))


@pytest.mark.parametrize("text", ["No posterior CTV margin.", "CTV is not expanded posteriorly.",
                                  "Omit the posterior expansion.", "Do not expand posteriorly."])
def test_zero_words(text):
    with pytest.raises(ValueError):
        check(zero(text))
    check(zero(text, "zero_words"))
    with pytest.raises(ValueError):
        check(zero(text.replace("posterior", "anterior"), "zero_words"))


def test_zero_option():
    assert check(parameter("0 or 5 mm", "0 or 5 mm", options=[0, 5]))["zero_distances"][0]["parameter"] == "size"
    with pytest.raises(ValueError):
        check(parameter("at most 0 mm", "at most 0 mm", options=[0], qualifier="maximum"))


def test_border_and_side():
    p = protocol()
    step = p["volumes"][1]["steps"][0]
    step.pop("margin_mm")
    text = "Superior border at the inferior border of L5."
    step["rule_refs"][0]["quote"] = text
    step.update(op="limit_extent", inputs=["Shape", "seed"], border="superior", landmark="inferior",
                border_clause=text)
    with pytest.raises(ValueError, match="border_orientation"):
        check(p)
    step["evidence_check"] = manual("border_orientation")
    check(p)
    step.update(border="inferior", landmark="superior", border_clause="L5")
    with pytest.raises(ValueError):
        check(p)
    for key in ("border", "landmark", "border_clause", "evidence_check"):
        del step[key]
    step.update(op="split_side", side="left")
    step["rule_refs"][0]["quote"] = "The bowel is left unmodified."
    with pytest.raises(ValueError):
        check(p)
    step["rule_refs"][0]["quote"] = "Keep the left side."
    check(p)


@pytest.mark.parametrize("text,code", [("1\u20605 mm", "2060"), ("1\u200e5 mm", "200E"),
                                       ("Do nоt expand 5 mm", "043E"), ("аt least 5 mm", "0430")])
def test_invisible(text, code):
    with pytest.raises(ValueError, match=r"U\+" + code):
        check(literal(text, "5 mm", 5))


@pytest.mark.parametrize("separator", ["|", "│", "¦", "\t", "\n"])
def test_cells(separator):
    text = f"Margin {separator} 5 mm"
    with pytest.raises(ValueError):
        check(literal(text, "5 mm", 5))
    check(literal(text, "5 mm", 5, evidence_check=manual("table_header")))


@pytest.mark.parametrize("text,reason,low,high", [
    ("two to five mm", "spelled_range", 2, 5), ("between two and five mm", "spelled_range", 2, 5),
    ("one to 2 mm", "spelled_range", 1, 2), ("at least 5 mm and at most 7 mm", "two_bounds", 5, 7),
])
def test_range(text, reason, low, high):
    with pytest.raises(ValueError):
        check(parameter(text, text, range=dict(min=low, max=high)))
    check(parameter(text, text, range=dict(min=low, max=high), evidence_check=manual(reason)))
    with pytest.raises(ValueError):
        check(parameter(text, text, range=dict(min=low, max=high+1), evidence_check=manual(reason)))


def test_number_words_and_options():
    text = "twenty-five mm"
    check(literal(text, text, 25, evidence_check=manual("spelled_number")))
    with pytest.raises(ValueError):
        check(literal(text, text, 5, evidence_check=manual("spelled_number")))
    text = "5 mm with CBCT or 7 mm with bony matching"
    check(parameter(text, text, options=[5, 7], evidence_check=manual("separated_options")))
    for text, reason in [("Use 5 mm in two stages.", "other_quantity"),
                         ("Use 5 mm for the sites, respectively.", "respectively")]:
        with pytest.raises(ValueError):
            check(literal(text, "5 mm", 5))
        check(literal(text, "5 mm", 5, evidence_check=manual(reason)))


@pytest.mark.parametrize("word", ["If", "When", "Unless", "In case of", "Only", "Except"])
def test_review(word):
    text = f"Use contrast. {word} indicated, use 5 mm in two steps."
    p = literal(text, "5 mm", 5, evidence_check=manual("other"))
    refs = p["volumes"][1]["steps"][0]["margin_mm"]["rule_refs"]
    refs.append(dict(refs[0], rule_id="second", quote="Additional quotation."))
    report = check(p)
    sheet = sheet_markdown(p["id"], report)
    assert report["review_sheet"][-1]["conditional"]
    assert all(term in sheet for term in (text, "second", "Additional quotation.", "unchecked by program"))
    assert "Condition word" in sheet and not report["review_sheet"][0]["conditional"]


def test_organ_sheet():
    p = read_json(Path("guidelines/protocols/pelvic-oar-rtog-2012.json"))
    report = validate_protocol(p)
    sheet = sheet_markdown(p["id"], report)
    for entry in p["organs_at_risk"].values():
        assert entry["name"] in sheet and entry["definition_match"] in sheet
        assert all(r["quote"] in sheet for r in entry["rule_refs"])
        if "source" in entry:
            assert entry["source"]["roi"] in sheet and entry["source"]["task"] in sheet
        assert entry.get("definition_note", "") in sheet


def test_record(tmp_path, monkeypatch):
    monkeypatch.setenv("GUIDELINE_QUOTES_DIR", str(tmp_path / "quotes"))
    p = protocol()
    path = tmp_path / (p["id"] + ".json")
    path.write_text(json.dumps(p))

    def report(rules=None):
        return validate_protocol(p, SOURCES, TOPICS, VOCAB, rules_dir=rules, protocol_path=path)

    dest = write_verification(path, report(DATA / "rules"))
    saved = read_json(dest)
    schema("protocol-verification", saved)
    assert saved["tool_version"] == "2.4"
    digest = checker_digest()
    original = Path.read_text
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", lambda path, **kw: original(path, **kw) + "# changed")
        assert checker_digest() != digest
    for rules in (None, DATA / "rules"):
        dest.write_text(json.dumps(saved))
        assert report(rules)["evidence_verification"]["status"] == "verified"
        for key in ("review_sheet", "organ_entries", "checker_sha256"):
            dest.write_text(json.dumps(dict(saved, **{key: "0"*64 if key == "checker_sha256" else []})))
            result = report(rules)["evidence_verification"]
            assert result["status"] == "stale"
            assert ("checker changed" if key == "checker_sha256" else key) in result["warning"]


def test_checker_source_and_line_endings(tmp_path, monkeypatch):
    from guideline_registry import protocol_verification

    module = tmp_path / "guideline_registry" / "protocol_verification.py"
    module.parent.mkdir()
    schemas = tmp_path / "schemas"
    schemas.mkdir()
    for part in ("schema", "evidence", "validation", "verification"):
        (module.parent / f"protocol_{part}.py").write_bytes(b"proof\n")
    for name in ("guideline-protocol", "protocol-verification"):
        (schemas / f"{name}-1.0.schema.json").write_bytes(b"{}\n")
    for name in ("conditions.py", "quotations.py"):
        (module.parent / name).write_bytes(b"proof\n")
    (tmp_path / "target_engine").mkdir()
    (tmp_path / "target_engine" / "spec.py").write_bytes(b"proof\n")
    monkeypatch.setattr(protocol_verification, "__file__", str(module))
    digest = checker_digest()
    checker = module.parent / "protocol_evidence.py"
    checker.write_bytes(b"proof\r\n")
    assert checker_digest() == digest
    checker.write_bytes(b"changed\r\n")
    assert checker_digest() != digest
    # Modules that validation imports belong to the checker too.
    for imported in (module.parent / "conditions.py", module.parent / "quotations.py", tmp_path / "target_engine" / "spec.py"):
        before = checker_digest()
        imported.write_bytes(b"changed logic\n")
        assert checker_digest() != before


def test_future_record_date_is_stale(tmp_path):
    src = Path("guidelines/protocols/rectum-gtv-estro-2026.json")
    path = tmp_path / src.name
    path.write_bytes(src.read_bytes())
    saved = read_json(str(src) + ".verification.json")
    saved["date"] = "2099-12-31"
    Path(str(path) + ".verification.json").write_text(json.dumps(saved))
    status = validate_protocol(read_json(path), protocol_path=path)["evidence_verification"]
    assert status["status"] == "stale" and "record dated after today" in status["warning"]


@pytest.mark.parametrize("filename,key", [
    ("prostate-intact-estro-acrop-2018", "manual_evidence"),
    ("prostate-intact-estro-acrop-2018", "zero_distances"),
    ("prostate-bed-estro-acrop-2023", "qualified_distances"),
    ("pelvic-oar-rtog-2012", "organ_entries"),
])
def test_wiped_list(tmp_path, filename, key):
    src = Path("guidelines/protocols") / (filename + ".json")
    path = tmp_path / src.name
    path.write_bytes(src.read_bytes())
    saved = read_json(str(src) + ".verification.json")
    assert saved[key]
    saved[key] = []
    Path(str(path) + ".verification.json").write_text(json.dumps(saved))
    status = validate_protocol(read_json(path), protocol_path=path)["evidence_verification"]
    assert status["status"] == "stale" and key in status["warning"]


def test_no_fraction_or_unit_substitution():
    for quote in ("Use ½ cm.", "Use 1/2 cm.", "Use 1⁄2 cm."):
        p = literal(quote, "2 cm", 2)
        p["volumes"][1]["steps"][0]["margin_mm"]["unit"] = "cm"
        with pytest.raises(ValueError, match="cuts"):
            check(p)
    with pytest.raises(ValueError):
        check(literal("1½ mm", "1½ mm", 5.5, evidence_check=manual("fraction")))
    text = "at least 5 mm and at most 7 cm"
    with pytest.raises(ValueError, match="unit"):
        check(parameter(text, text, range=dict(min=5, max=7), evidence_check=manual("two_bounds")))


@pytest.mark.parametrize("text", [
    "Do not use i.v. contrast or expand by 5 mm posteriorly.",
    "Exclude bowel, bladder, etc. and expand by 5 mm posteriorly.",
    "Do not expand (ref. 12) by 5 mm posteriorly.",
    "Never per Sec. 2 expand by 5 mm posteriorly.",
])
def test_full_negative_sentence(text):
    with pytest.raises(ValueError, match="negation"):
        check(literal(text, "5 mm posteriorly", 5, "posterior"))


def test_respectively_and_implicit_direction():
    text = "Expand by 5 and 7 mm anteriorly and posteriorly, respectively."
    p = parameter(text, text, options=[5, 7])
    step = literal(text, text, 5, "anterior")["volumes"][1]["steps"][0]
    step.update(inputs=["seed"], anterior_mm=dict(parameter="size"), posterior_mm=dict(parameter="size"))
    p["volumes"][0]["steps"] = [step]
    with pytest.raises(ValueError, match="respectively"):
        check(p)
    with pytest.raises(ValueError, match="direction"):
        check(literal("Use 5 mm posteriorly.", "5 mm", 5, evidence_check=manual("direction_implied")))
    with pytest.raises(ValueError, match="split digits"):
        check(literal("Expand by 1 5 mm.", "5 mm", 5, evidence_check=manual("other_quantity")))


def test_condition_in_previous_sentence():
    quote = "Do not expand in low-risk disease. Expand by 5 mm posteriorly."
    p = literal(quote, "5 mm posteriorly", 5, "posterior")
    row = next(r for r in check(p)["review_sheet"] if r["field"] == "posterior_mm")
    assert row["quote"] == quote + " contract"
    assert row["sentence"] == "Expand by 5 mm posteriorly. contract"
