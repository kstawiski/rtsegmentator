"""Evidence checker repairs from the H5 review (F3.1-F3.5)."""
import pytest

from guideline_registry import validate_protocol
from test_guideline_protocol import SOURCES, TOPICS, VOCAB, protocol

DIRECTIONS = ("anterior", "posterior", "superior", "inferior", "left", "right")


def check(p):
    return validate_protocol(p, SOURCES, TOPICS, VOCAB)


def refs(quote):
    return [{"source_id": "synthetic-old", "rule_id": "trim", "locator": "Test trim", "quote": quote}]


def trim_step(p):
    step = p["volumes"][1]["steps"][0]
    step.pop("margin_mm")
    return step


def distance(quote, clause, value=5, unit="mm", **extra):
    return dict(value=value, unit=unit, clauses=[clause], rule_refs=refs(quote), **extra)


def operation_protocol(op, quote, clause, value=5, unit="mm", **extra):
    p = protocol()
    step = trim_step(p)
    step["op"] = op
    step["rule_refs"] = refs(quote)
    field = "thickness_mm" if op == "wall" else "margin_mm"
    step[field] = distance(quote, clause, value, unit, **extra)
    return p


def side_protocol(quote, clause, side, value=5, unit="mm", **extra):
    p = protocol()
    step = trim_step(p)
    step["op"] = "expand"
    step["rule_refs"] = refs(quote)
    for key in DIRECTIONS:
        if key != side:
            omission = f"No {key} margin."
            step[key + "_mm"] = dict(zero="stated", clauses=[omission],
                                     rule_refs=[dict(refs(quote)[0], quote=omission)])
    step[side + "_mm"] = distance(quote, clause, value, unit, **extra)
    return p


def parameter_protocol(quote, clause, **extra):
    p = protocol()
    p["parameters"]["size"] = dict(label="margin size", unit="mm", rule_refs=refs(quote),
                                   clauses=[clause], **extra)
    return p


def border_protocol(quote, border, border_clause, landmark="centroid"):
    p = protocol()
    step = trim_step(p)
    step["rule_refs"] = refs(quote)
    step.update(op="limit_extent", inputs=["Shape", "seed"], border=border,
                border_clause=border_clause, landmark=landmark)
    return p


# F3.1: the sentence states the operation of the step.

@pytest.mark.parametrize("word", ["Contract", "shrink", "subtract", "shrunk",
                                  "inside", "within", "retract", "Trim", "trimmed", "trimming"])
def test_contract_operation_word_accepts(word):
    check(operation_protocol("contract", f"{word} the shape by 5 mm.", "5 mm"))


@pytest.mark.parametrize("word", ["wall", "rind", "shell", "ring", "thickness"])
def test_wall_operation_word_accepts(word):
    check(operation_protocol("wall", f"The {word} is 5 mm.", "5 mm"))


def test_operation_missing_word_refuses():
    quote = "The testers agreed to a minimum of 5 mm isotropic expansion of the shape."
    with pytest.raises(ValueError, match="operation contract is not stated in the sentence"):
        check(operation_protocol("contract", quote, "minimum of 5 mm", 5, qualifier="minimum"))
    with pytest.raises(ValueError, match="operation wall is not stated in the sentence"):
        check(operation_protocol("wall", quote, "minimum of 5 mm", 5, qualifier="minimum"))


def test_expand_operation_keeps_its_rules():
    check(operation_protocol("expand", "Expand by 5 mm.", "5 mm"))


# F3.2: "anterior to dots" names a direction, "anterior wall" is a border phrase,
# and "where" sets a condition.

def test_direction_before_to_names_the_margin():
    quote = "Where the marker is soft, shape margins can be wider, particularly anterior to dots (10 mm)."
    p = side_protocol(quote, "anterior to dots (10 mm)", "anterior", 10, qualifier="optional")
    report = check(p)
    row = next(r for r in report["review_sheet"] if r["field"] == "anterior_mm")
    assert row["conditional"] and row["mode"] == "automatic"


def test_isotropic_encoding_of_direction_before_to_refuses():
    quote = "Where the marker is soft, shape margins can be wider, particularly anterior to dots (10 mm)."
    with pytest.raises(ValueError, match="missing direction or unencoded direction"):
        check(operation_protocol("expand", quote, "10 mm", 10, qualifier="optional"))


def test_border_phrase_stays_masked():
    p = side_protocol("Contract the shape by 5 mm from the anterior wall.",
                      "5 mm from the anterior wall", "anterior")
    with pytest.raises(ValueError, match="missing direction anterior"):
        check(p)


# F3.3: dashes keep the following word, and not_stated must match no direction word.

def test_dash_keeps_the_word_after_it():
    check(side_protocol("CTV—anteriorly expand 5 mm.", "anteriorly expand 5 mm", "anterior"))


def test_dash_keeps_a_numeric_range():
    check(parameter_protocol("Allow 8–12 mm around the target.", "8–12 mm",
                             range=dict(min=8, max=12)))


TUBE = ("Tube (test definition)—Superiorly from the bend (level where the drawn tube ends and "
        "the loops turn anteriorly away from the wall) to an inferior border 3 cm from the ring "
        "(level of the dots).")


def test_stated_zero_must_match_no_direction_word():
    p = protocol()
    step = trim_step(p)
    step["rule_refs"] = refs(TUBE)
    for key in ("anterior", "posterior", "left", "right"):
        omission = f"No {key} margin."
        step[key + "_mm"] = dict(zero="stated", clauses=[omission],
                                 rule_refs=[dict(refs(TUBE)[0], quote=omission)])
    step["inferior_mm"] = dict(zero="not_stated", rule_refs=step["rule_refs"])
    step["superior_mm"] = dict(zero="not_stated", rule_refs=step["rule_refs"])
    with pytest.raises(ValueError, match="not_stated contradicts a direction word"):
        check(p)


def test_wrong_direction_on_obsolete_definition_refuses():
    clause = "anteriorly away from the wall) to an inferior border 3 cm"
    with pytest.raises(ValueError, match="missing direction or unencoded direction"):
        check(side_protocol(TUBE, clause, "anterior", 3, "cm"))


def test_not_stated_only_needs_absent_directions():
    quote = "Shrink the volume superiorly from the flexure to the anal verge at 3 cm."
    p = protocol()
    step = trim_step(p)
    step["rule_refs"] = refs(quote)
    step["superior_mm"] = distance(quote, "superiorly from the flexure to the anal verge at 3 cm", 3, "cm")
    for key in ("anterior", "posterior", "inferior", "left", "right"):
        step[key + "_mm"] = dict(zero="not_stated", rule_refs=step["rule_refs"])
    check(p)


# F3.4: an expansion cue ties the distance to the target; other quantities stay refused.

@pytest.mark.parametrize("quote,clause,value,unit,qualifier", [
    ("The test scan ran from the L4/L5 level to the base in 2.9-mm slices.",
     "2.9-mm", 2.9, "mm", None),
    ("The test scan ran from the L3/L4 level to approximately the mid block in 2-mm slices.",
     "approximately the mid block in 2-mm", 2, "mm", "approximate"),
    ("Ring (test definition)-Distal 3 cm of tube from the bend to the rim as marked with a "
     "metal dot (BB) on the test day.", "3 cm", 3, "cm", None),
    ("The GTV measures 3 cm in long axis.", "3 cm", 3, "cm", None),
    ("The lesion has a 2 cm diameter.", "2 cm", 2, "cm", None),
])
def test_quantity_without_expansion_cue_refuses(quote, clause, value, unit, qualifier):
    extra = {"qualifier": qualifier} if qualifier else {}
    with pytest.raises(ValueError, match="not a margin or expansion"):
        check(operation_protocol("expand", quote, clause, value, unit, **extra))


LESION = ("\u2022 cT3 low-shape MRF-: round lesion above the line, cranially extending over 2 cm, "
          "with signs of early growth into the outer layer.")
START = "the shape should start inferiorly 8\u201312 mm below the dot"


@pytest.mark.parametrize("side,quote,clause,value,unit", [
    ("superior", LESION, "cranially extending over 2 cm", 2, "cm"),
])
def test_directional_quantity_without_expansion_cue_refuses(side, quote, clause, value, unit):
    with pytest.raises(ValueError, match="not a margin or expansion"):
        check(side_protocol(quote, clause, side, value, unit, qualifier="minimum"))


def test_extending_over_refuses_even_with_extend_cues():
    with pytest.raises(ValueError, match="not a margin or expansion"):
        check(side_protocol(LESION, "cranially extending over 2 cm", "superior", 2, "cm",
                            qualifier="minimum"))
    check(side_protocol("The tumour extends 2 cm anteriorly.", "extends 2 cm anteriorly",
                        "anterior", 2, "cm"))


def test_range_below_the_landmark_without_expansion_cue_refuses():
    p = parameter_protocol(START, "inferiorly 8\u201312 mm", range=dict(min=8, max=12))
    p["parameters"]["size"]["unit"] = "mm"
    step = trim_step(p)
    step["op"] = "expand"
    step["rule_refs"] = refs(START)
    for key in DIRECTIONS:
        if key != "inferior":
            omission = f"No {key} margin."
            step[key + "_mm"] = dict(zero="stated", clauses=[omission],
                                     rule_refs=[dict(refs(START)[0], quote=omission)])
    step["inferior_mm"] = {"parameter": "size"}
    p["volumes"] = [p["volumes"][1]]
    with pytest.raises(ValueError, match="not a margin or expansion"):
        check(p)


def test_other_quantity_declaration_accepts_manually():
    quote = "The CT slice is 2.9 mm at 120 kV."
    manual = dict(mode="manual", reason_code=["other_quantity"], note="Check the slice thickness.")
    p = operation_protocol("expand", quote, "2.9 mm", 2.9, evidence_check=manual)
    report = check(p)
    row = next(r for r in report["review_sheet"] if r["volume"] == "Trimmed")
    assert row["mode"] == "manual"
    with pytest.raises(ValueError, match="not a margin or expansion"):
        check(operation_protocol("expand", "The CT slice thickness is 2.9 mm.", "2.9 mm", 2.9))


@pytest.mark.parametrize("quote", [
    "Expand by 5 mm.", "Add a 5 mm margin beyond the target.",
    "A 5 mm isotropic expansion of the CTV.", "Grow by 5 mm.",
    "A 5 mm generous expansion.", "5 mm beyond the target.",
    "Extend the shape by 5 mm.", "Extended the shape by 5 mm.",
    "A 5 mm extension of the target.",
])
def test_expansion_cue_accepts_automatically(quote):
    check(operation_protocol("expand", quote, "5 mm", 5))


# F3.5: volumes, sentence splitting, unit conversion, regions and border words.

@pytest.mark.parametrize("clause,unit", [("<10 cm 3", "cm"), ("10 cm3", "cm"),
                                          ("10 cm³", "cm"), ("10 cc", "mm"),
                                          ("10 ml", "mm"), ("10 mL", "mm")])
def test_volume_is_not_a_length(clause, unit):
    manual = dict(mode="manual", reason_code=["threshold", "other_quantity"],
                  note="Check the dose threshold and trailing numeral.")
    p = operation_protocol("expand", f"V (>7200 cGy) {clause}", clause, 10, unit,
                           qualifier="maximum", evidence_check=manual)
    with pytest.raises(ValueError, match="volume, not a length"):
        check(p)


GROWTH = (
    "We do not advise a routine circumferential margin for shape drawing.A margin should "
    "proposed: \u2013 if the sample is seen, add a further margin outside the box for the "
    "sample only: of 6 mm in case of no visible outer growth, and of 10 mm in case of visible "
    "outer growth (+/- in case of a sample > 35 mm, red colour or square edges). \u2013 if the "
    "sample is not seen, no further margin is needed."
)


def test_splitter_ends_a_sentence_before_a_capital_letter():
    quote = "Do not recommend a margin for CTV delineation.A margin of 6 mm in the visible extension applies."
    report = check(operation_protocol("expand", quote, "6 mm", 6))
    row = next(r for r in report["review_sheet"] if r["volume"] == "Trimmed")
    assert row["sentence"] == "A margin of 6 mm in the visible extension applies."


def test_6_mm_needs_its_own_sentence():
    manual = dict(mode="manual", reason_code=["other_length", "threshold"],
                  note="Check 6 mm without visible outer growth.")
    report = check(operation_protocol("expand", GROWTH, "6 mm", 6, evidence_check=manual))
    row = next(r for r in report["review_sheet"] if r["volume"] == "Trimmed")
    assert row["sentence"].startswith("A margin should proposed:")
    assert not row["sentence"].startswith("We do not advise")
    assert row["mode"] == "manual" and row["conditional"]


def test_splitter_needs_three_lowercase_letters():
    quote = "An expansion of 5 mm at.A marker."
    report = check(operation_protocol("expand", quote, "5 mm", 5))
    row = next(r for r in report["review_sheet"] if r["volume"] == "Trimmed")
    assert row["sentence"] == "An expansion of 5 mm at.A marker."


def test_unit_conversion_accepts_equal_values():
    quote = "Statement 17. A 0.5 cm margin from Shape to Dot may be considered. (Agreement: 81,8%) ."
    report = check(operation_protocol("expand", quote, "0.5 cm", 5, "mm", qualifier="optional"))
    row = next(r for r in report["review_sheet"] if r["volume"] == "Trimmed")
    assert row["clause"] == "0.5 cm" and row["encoded"]["value"] == 5
    with pytest.raises(ValueError):
        check(operation_protocol("expand", quote, "0.5 cm", 6, "mm", qualifier="optional"))


def test_region_phrase_is_not_a_direction():
    check(side_protocol("Anterior Upper pelvis: 7 mm around the marker.",
                        "Anterior Upper pelvis: 7 mm", "anterior", 7))
    quote = ("Anterior Upper pelvis: 7 mm around the marker. Mid pelvis: a flat coronal plane through "
             "the anterior wall of both tubes where they meet the box and the posterior side of the "
             "outer lines cranially Inferior pelvis: po sterior limit of the box")
    check(side_protocol(quote, "Anterior Upper pelvis: 7 mm", "anterior", 7))
    with pytest.raises(ValueError, match="missing direction superior"):
        check(side_protocol(quote, "Anterior Upper pelvis: 7 mm", "superior", 7))


def test_border_caudal_and_cranial_words():
    quote = "The tube is drawn caudally up to the level of the two dots ."
    check(border_protocol(quote, "inferior", "caudally"))
    with pytest.raises(ValueError, match="missing direction superior"):
        check(border_protocol(quote, "superior", "caudally"))
    quote = "The volume ends cranially at the level of the L5 vertebra ."
    check(border_protocol(quote, "superior", "cranially"))
    with pytest.raises(ValueError, match="missing direction inferior"):
        check(border_protocol(quote, "inferior", "cranially"))
