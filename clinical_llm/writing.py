"""Render plan records and check individual claims against their cited items."""
from collections import Counter
from decimal import Decimal, InvalidOperation
import html
from os.path import commonprefix
import re
import unicodedata as ud

from guideline_registry.protocol_schema import check_schema
from .summary import summary
from .shapes import SENTENCES, record, rows

NUMBER = re.compile(r"(?:[+-]|(?<![^\W_]))(?:\d+(?:[.,]\d+)*|[.,]\d+)(?:[eE][+-]?\d+)?")
FRACTION = re.compile(r"[¼½¾⅐-⅞]")
FOLLOWING = re.compile(r"[^\W\d_]+(?:/[^\W\d_]+)?")
CONNECTIVES = set("and or to of is are was were with for from at by on the a an as has have shows x".split())
JOIN = re.compile(r"[\s()\[\]{}/-]*")
COUNT_UNIT = re.compile(r"(?:doses?|fractions?|times)\b", re.I)
UNIT = re.compile(
    r"[%°]|(?:[µμunmc]?m|ft|inches|inch|feet|foot|cc|[µμumc]?l|"
    r"(?:(?:cubic|square) )?(?:nano|micro|milli|centi)?(?:met|lit)(?:er|re)s?|"
    r"[mcµμu]?gy|[mµμu]?sv|(?:centi|milli|micro)?(?:gray|sievert)s?|rads?|rem|"
    r"oz|hu|bq|[µμumk]?g|(?:micro|milli|kilo)?grams?|ms|s|secs?|seconds?|"
    r"milliseconds?|mins?|minutes?|h|hrs?|hours?|d|days?|wks?|weeks?|months?|yrs?|years?)"
    r"(?:\^?[²³23])?(?:/[a-z]+[²³23]?)?(?!\w)", re.I)
RESTRICTED = {
    "done", "signed off", "usable", "fully",
    "equivalent", "complete", "completed", "finished", "final", "ready", "verified",
    "validated", "approved", "safe", "accurate", "correct", "acceptable", "standard of care",
}
QUALIFIERS = {
    "not less than", "not more than", "more than", "less than", "greater than",
    "must", "shall", "should", "nearly",
    "minimum", "at least", "no less than", "maximum", "at most", "up to", "no more than",
    "about", "around", "roughly",
    "always", "never", "only",
}
WORD_NUMBER = re.compile(
    r"\b(?:zero|first|second|third|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
    r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|"
    r"sixty|seventy|eighty|ninety|hundreds?|thousands?|dozens?|half|halves|quarters?|"
    r"couple|several|few|doubl(?:e[ds]?|ing)|twice|tripl(?:e[ds]?|ing)|percent|a|an)\b", re.I)
STEMS = {
    "unsupported qualifier": "approximat exact exceed requir recommend prohibit optiona mandator",
    "unsupported laterality": "left right bilateral unilateral ipsilateral contralateral",
    "unsupported direction": ("anterior posterior superior inferior cranial caudal cephalad medial "
                              "lateral ventral dorsal proximal distal"),
    "unsupported build state": ("buil construct contour draw generat cop[iy] automat manual "
                                "inclu[ds] exclu[ds] omi[ts] undecid"),
}
LIMITS = ("The checks compare citations, numbers, units, codes, structure names and words for "
          "direction, side, limit, obligation and build state with the cited items. In a report draft "
          "they also reject a measurement that the cited findings give only for the other side, "
          "dimensions that no single cited finding contains, and a sentence that loses or adds a "
          "negation when the cited findings are all negative or all positive. Below a kept sentence "
          "the draft lists the words that the cited findings do not contain. They can be correct, "
          "for example in a diagnosis. The checks cannot detect every changed negation, and in a plan "
          "explanation they detect none. They also cannot detect two sides exchanged within one "
          "sentence, a wrong relation between two true items, a wrong inference from true findings, "
          "a wrong synonym or anatomical term, omission of an important item or misplaced emphasis.")

# Side abbreviations. RT also means radiotherapy, L also litres and lumbar.
SIDE = re.compile(r"(?<![\w/^.-])(?<!\d\s)(?:[LlRr]t|LT|[LR](?=\.?(?:\s+(?:· )?(?!spin|vertebr)[^\W\d_]|"
                  r"-sided|:?\s*\d[\d.,]*\s*[cm]m\b|\s*$)))\b\.?")
BOTH = re.compile(r"\b(?:both|bilateral|contralateral)", re.I)
DIMENSIONS = re.compile(r"(?<![\d.,])\d[\d.,]*(?:[\s-]*[^\W\d_]*\s*(?:[×x]|by)\s*\d[\d.,]*)+(?:[\s-]*[^\W\d_]+)?",
                        re.I)
STATEMENT = re.compile(r"[.;]+(?:\s+|$)|,\s+(?![^.;\d]{0,200}\bn?or\b)|"
                       r"\s(?:and|but|however|although|though|whereas|while|except)\s", re.I)
# These phrases state a limit or a doubt, not an absence.
LIMITING = re.compile(r"\b(?:no|not) (?:more|less|\w+er) than\b|"
                      r"\b(?:not|cannot|can[’']t)(?: \w+){0,2} (?:exclud|rule)\w*", re.I)
NEGATION = re.compile(r"\b(?:no|not|nor|none|neither|never|cannot|without|absen(?:t|ce)|lack\w*|"
                      r"negative for|free (?:of|from))\b|n[’']t\b", re.I)
NORMAL = re.compile(r"\b(?:clear(?! cell)|normal|unremarkable|preserved|intact|negative|"
                    r"patent(?! (?:foramen|ductus))|free(?=\W*$))\b", re.I)
NORMAL_STATE = re.compile(NORMAL.pattern + r"(?: in \w+)?\W*$", re.I)
# A negation can restate these findings, and these words can restate a negation.
GONE = re.compile(r"\b(?:resol|remov|resect|obscur|\w+ectomy)", re.I)
RESTATED = re.compile(GONE.pattern + r"|\b(?:non|un(?:displac|obstruct|enhanc|complicat|involv|dilat)|"
                      r"(?:below|under) \d)", re.I)
APART = re.compile(r"(?<=[\w)] )(?:without|with no)\b", re.I)
CHANGE = re.compile(r"\b(?:chang|gr[eo]w|progress|increas|decreas|new)", re.I)
# "No enlarged nodes" does not deny the nodes.
NARROWER = re.compile(CHANGE.pattern + r"|\b(?:enlarg|larger?|smaller|suspicious|patholog|signific|definite|"
                      r"other|further|additional|residual|focal|acute|above|over)", re.I)
WORD = re.compile(r"(?<!\w)[^\W\d_]{2,}(?!\w)")
ORDINARY = re.compile(
    r"the|an?|and|or|of|in|on|at|to|from|for|with|within|by|as|is|are|was|were|be|been|has|have|had|its?|"
    r"this|that|these|those|there|which|while|also|than|then|but|however|both|each|all|any|some|due|per|"
    r"via|into|after|before|since|show\w*|demonstrat\w+|reveal\w*|see[ns]?|note[ds]?|identif\w+|"
    r"detect\w*|found|present|measur\w+|sized?|diameter|describ\w+|suggest\w*|consistent|compatible|"
    r"likely|probabl[ey]|possibl[ey]|evidence|evident|findings?|appear\w*|remain\w*|contain\w*|non|do(?:es)?|"
    r"locat\w+|involv\w+|visible|visuali[sz]ed|observed|represent\w*|correspond\w*|image[sd]?|imaging|"
    r"scans?|stud(?:y|ies)|examination", re.I)


JOINED_UNIT = re.compile(r"(?<![^\W_])(\d+(?:\.\d+)?)(?=" + UNIT.pattern + r")", UNIT.flags)


def codes(text):
    # The quantity check already binds these suffixes to their numbers.
    text = JOINED_UNIT.sub(r"\1 ", text)
    return {t for t in re.findall(r"[^\W_]+", text)
            if (any(c.isdigit() for c in t) and any(c.isalpha() for c in t))
            or re.fullmatch(r"[IVX]+", t) or any(c.isnumeric() and not c.isdecimal() for c in t)}


def quantities(text):
    # Normalize signs before binding a trailing unit to a range or dimension pair.
    text = "".join("-" if ud.category(c) == "Pd" or c in "−⁻₋➖" else c for c in text)
    text = re.sub(r"(?<=\d)\s*[-×x]\s*(?=\d)", " to ", text)
    text = re.sub(r"([+-])\s+(?=[.,]?\d)", r"\1", text)
    attached = set()
    pairs = []
    previous = None
    chain = 0
    matches = sorted((m for pattern in (NUMBER, FRACTION, WORD_NUMBER) for m in pattern.finditer(text)),
                     key=lambda m: m.start())
    for match in matches:
        start = JOIN.match(text, match.end()).end()
        suffix = UNIT.match(text, start) or COUNT_UNIT.match(text, start)
        # Keep unfamiliar labels attached to digits too, including compound units.
        if not suffix and match.re == NUMBER:
            label = FOLLOWING.match(text, start)
            if label and label[0].lower() not in CONNECTIVES:
                suffix = label
        unit = suffix[0] if suffix else ""
        raw = match[0]
        if match.re == WORD_NUMBER:
            value = raw.casefold()
            if value in ("a", "an") and not unit:
                continue
        elif match.re == FRACTION or "," in raw or raw.count(".") > 1:
            value = raw
        else:
            try:
                value = Decimal(raw)
            except InvalidOperation:
                raise ValueError("Invalid numerical expression") from None
        if suffix:
            attached.add(start)
            if match.re == WORD_NUMBER:
                attached.add(match.start())
        if not previous or text[previous:match.start()].strip().lower() not in ("to", "by", "x", "±"):
            chain = len(pairs)
        if unit:
            pairs[chain:] = [(earlier, own or unit) for earlier, own in pairs[chain:]]
        pairs.append((value, unit))
        previous = match.end()
    yield from pairs
    for match in UNIT.finditer(text):
        pos = match.start()
        if pos in attached or (pos and re.match(r"[\w’']", text[pos-1])):
            continue
        if match[0] == "RADS":  # A reporting category such as BI-RADS.
            continue
        # Initials in dotted abbreviations are not standalone units.
        if pos >= 2 and re.fullmatch(r"[a-zA-Z]\.[a-zA-Z]\.", text[pos-2:pos+2]):
            continue
        if not re.fullmatch(r"[A-Z]\d+|SV", match[0]):
            yield None, match[0]


def distance(value, unit):
    if not isinstance(value, Decimal):
        return value, unit
    if re.fullmatch(r"mm|millimet(?:re|er)s?", unit, re.I):
        return value, "mm"
    if re.fullmatch(r"cm|centimet(?:re|er)s?", unit, re.I):
        sign, digits, exponent = value.as_tuple()
        return Decimal((sign, digits, exponent + 1)), "mm"
    return value, unit


def display(value):
    if isinstance(value, dict):
        if {"value", "unit"} <= value.keys():
            rest = {k: v for k, v in value.items() if k not in ("value", "unit")}
            numbers = value["value"]
            if not isinstance(numbers, list):
                numbers = [numbers]
            separator = " to " if len(numbers) == 2 else " / "
            return separator.join(f"{n} {value['unit']}" for n in numbers) + " · " + display(rest)
        return " · ".join(f"{key.replace('_', ' ')} = {display(v)}" for key, v in value.items()
                          if v not in ([], {}))
    if isinstance(value, list):
        return " / ".join(map(display, value))
    return "unspecified" if value is None else str(value)


def escape(text):
    return re.sub(r"([\\*_`\[\]#!|])", r"\\\1", html.escape(" ".join(text.split()), quote=False))


def contains(text, word):
    return re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", text, re.I) is not None


def words(text):
    return re.sub(r"[_\s‐‑–—-]+", " ", text).casefold()


def split_directions(text):
    # Require both stems for compounds such as anterolateral.
    directions = STEMS["unsupported direction"].replace(" ", "|")
    return re.sub(r"\b(anter|poster|super|infer|medi|later|ventr|dors|proxim|dist|crani|caud)o"
                  rf"(?={directions})",
                  lambda m: m[1] + ("ior " if m[1] in ("anter", "poster", "super", "infer") else "al "), text)


def spell_sides(text):
    return SIDE.sub(lambda m: "left" if m[0][0] in "Ll" else "right", " ".join(text.split()))


def sides(text):
    return {"left", "right"} if BOTH.search(text) else set(re.findall(r"\b(left|right)", text.casefold()))


def amounts(finding):
    """List the quantities of the text and of the measurements, each with the sides it belongs to."""
    text = spell_sides(finding["text"])
    written, measured, bound = [], [], set()
    for row in map(spell_sides, map(display, finding.get("measurements", []))):
        for pair in quantities(row):
            measured.append((distance(*pair), sides(row) or sides(text)))
            if sides(row):
                bound.add(distance(*pair))
    for part in re.split(r"[.;,]\s+", text):
        for pair in quantities(part):
            if len(sides(part)) == 1:
                written.append((distance(*pair), sides(part)))
            elif distance(*pair) not in bound:
                written.append((distance(*pair), sides(text)))
    return written, measured


def content(text):
    return [w for w in WORD.findall(NEGATION.sub(" ", text.replace("_", " ")))
            if not ORDINARY.fullmatch(w) and not UNIT.fullmatch(w)]


def same(a, b):
    """Compare the beginning of two words, so that "calcified" matches "calcifications"."""
    a, b = (w.casefold().replace("ae", "e").replace("oe", "e").removesuffix("s") for w in (a, b))
    return (a.endswith("iti") == b.endswith("iti")
            and 2 * len(commonprefix([a, b])) > max(len(a), len(b)))


def missing(text, evidence):
    """List the content words of a text that the evidence does not contain."""
    known, found = set(content(evidence)), {w.casefold(): w for w in content(text)}
    return [w if w[1:] != w[1:].lower() else w.lower() for w in found.values()
            if not any(same(w, k) for k in known)]


def stated(finding):
    return spell_sides(". ".join([finding["text"], *(
        " ".join(str(m[k]) for k in ("laterality", "structure", "name", "value", "unit") if k in m)
        for m in finding.get("measurements", []))]))


def denies(finding, text):
    """Whether a finding only says what is absent. A mixed finding gives no decision."""
    negative = False
    for part in STATEMENT.split(finding):
        if NEGATION.search(part):
            # "Nodule without calcification" and "no change in the nodule" still report a nodule.
            apart = APART.search(part)
            if apart:
                absent = missing(part[apart.end():], part[:apart.start()])
                if absent and len(missing(" ".join(absent), text)) == len(absent):
                    return False
            elif CHANGE.search(part) and not NARROWER.search(text):
                return False
            negative = True
        elif re.search(r"\w", part) and not NORMAL_STATE.search(part):
            return False
    return negative


def negates(text, evidence):
    """Whether a sentence denies something that the evidence states."""
    evidence = re.sub(r"\bnon-?\w+", " ", evidence, flags=re.I)
    for part in STATEMENT.split(text):
        found = NEGATION.search(part)
        if found:
            denied = part[found.end():] if content(part[found.end():]) else part
            other = missing(denied, evidence)
            if not any(map(NARROWER.match, other)) and len(other) < len(missing(denied, "")):
                return True
    return False


def reason(text, ids, sources, structures, report):
    if not ids or any(not isinstance(i, str) or i not in sources for i in ids):
        return "missing or unknown citation"
    text = " ".join(text.split())
    cited = [" ".join(sources[i].split()) for i in ids]
    if report:
        text, *cited = map(spell_sides, [text, *cited])
        structures = set(map(spell_sides, structures))
    claim = words(text)
    evidence = "\n".join(map(words, cited))
    for name in structures:
        if contains(claim, words(name)) and not contains(evidence, words(name)):
            return "uncited structure"
    for word in RESTRICTED:
        if contains(claim, word) and not contains(evidence, word):
            return "unsupported wording"
    for word in QUALIFIERS:
        if contains(claim, word) and not contains(evidence, word):
            return "unsupported qualifier"
    if set(text).intersection(">≥<≤~≈±") - set(evidence):
        return "unsupported qualifier"
    claim, evidence = map(split_directions, (claim, evidence))
    for failure, group in STEMS.items():
        for stem in group.split():
            if re.search(r"\b" + stem, claim) and not re.search(r"\b" + stem, evidence):
                return failure
    if codes(text) - codes("\n".join(cited)):
        return "unsupported code"
    numbers = {distance(*pair) for source in cited for pair in quantities(source)}
    for value, unit in quantities(text):
        if value is None:
            return "unit without a number"
        if distance(value, unit) not in numbers:
            # "BI-RADS 4." repeats "BI-RADS 4 lesion", where the word after the number is no unit.
            if report and not unit and isinstance(value, Decimal) and any(
                    value == known and not UNIT.fullmatch(label) for known, label in numbers):
                continue
            if isinstance(value, str) and value.isalpha():
                return "number written as a word"
            return "unsupported measurement" if unit else "unsupported number"
    return None


def report_reason(text, cited):
    """Compare sides, dimensions and negation with the findings that a report sentence cites."""
    text = spell_sides(text)
    places = [amounts(finding) for finding in cited]
    other = {"left", "right"} - sides(text) if len(sides(text)) == 1 else None
    for value, unit in quantities(text):
        owners = [side for groups in places for group in groups for amount, side in group
                  if amount == distance(value, unit)]
        if (unit or isinstance(value, Decimal)) and owners and all(side == other for side in owners):
            return "measurement of the other side"
    for match in DIMENSIONS.finditer(text):
        needed = Counter(distance(*pair) for pair in quantities(match[0]))
        # The text and the measurements can repeat each other, so count them separately.
        if all(needed - (Counter(a for a, side in written if side != other) |
                         Counter(a for a, side in measured if side != other)) for written, measured in places):
            return "unsupported dimensions"
    text, *evidence = (LIMITING.sub("possible", t) for t in (text, *map(stated, cited)))
    if not any(p.search(text) for p in (NEGATION, NORMAL, RESTATED)) and all(denies(e, text) for e in evidence):
        return "lost negation"
    evidence = ". ".join(evidence)
    if not any(p.search(evidence) for p in (NEGATION, NORMAL, GONE)) and negates(text, evidence):
        return "added negation"
    return None


def sentences(answer, section, sources, structures, report=False, findings=None):
    """Split a section into the sentences that pass the checks and the rejected ones."""
    kept, rejected = [], []
    for row in rows(answer, section, dict(text=str, ids=list)):
        text, ids = " ".join(row["text"].split()), row["ids"]
        if not text:
            raise ValueError("Empty sentence")
        failure = reason(text, ids, sources, structures, report)
        cited = [findings[i] for i in dict.fromkeys(ids)] if findings and not failure else []
        failure = failure or cited and report_reason(text, cited)
        if failure:
            rejected.append(dict(section=section, text=text, reason=failure))
        else:
            kept.append(dict(text=text, ids=ids))
            words = missing(spell_sides(text), "\n".join(map(stated, cited))) if cited else []
            if words:
                kept[-1]["not_in_examination" if section == "technique" else "not_in_findings"] = words
    return kept, rejected


NEW_WORDS = dict(not_in_findings="Not in the cited findings", not_in_examination="Not in the examination entered")


def bullets(kept):
    return [f"- {escape(row['text'])} [{', '.join(map(escape, row['ids']))}]" +
            "".join(f"\n  - {note}: {escape(', '.join(row[key]))}." for key, note in NEW_WORDS.items() if key in row)
            for row in kept]


def finish(lines, rejected):
    if rejected:
        lines.extend(["", "## Rejected sentences", "",
                      *(f"- {row['section']} ({row['reason']}) {escape(row['text'])}" for row in rejected)])
    return "\n".join(lines) + "\n"


def finding_sources(data):
    """Check a findings document and give the text that each finding id stands for."""
    check_schema(data, "report-findings")
    findings = {f["id"]: f for f in data["findings"]}
    if len(findings) != len(data["findings"]) or {"examination", "clinical_question"} & findings.keys():
        raise ValueError("Use unique finding ids distinct from examination and clinical_question")
    return {k: display({field: v for field, v in f.items() if field != "id"}) for k, f in findings.items()}


def draft_record(client, data):
    """Ask for a report and check every sentence against the findings it cites."""
    sources = finding_sources(data)
    findings = {f["id"]: f for f in data["findings"]}
    names = {m["structure"] for f in data["findings"] for m in f.get("measurements", []) if "structure" in m}
    sections = ("technique", "findings", "impression")
    meta, answer = client.ask("report", data, record(**dict.fromkeys(sections, SENTENCES)))
    kept, rejected = {}, []
    for section in sections:
        if section == "technique":
            evidence = {"examination": display(data["examination"])}
            group = {k: dict(text=text) for k, text in evidence.items()}
        else:
            evidence, group = sources, findings
        kept[section], failed = sentences(answer, section, evidence, names, report=True, findings=group)
        rejected.extend(failed)
    used = {i for group in kept.values() for row in group for i in row["ids"]}
    if not used and not rejected:
        raise ValueError("Endpoint returned an empty report")
    return dict(meta, limits=LIMITS, sections=kept, rejected=rejected,
                unused=[k for k in sources if k not in used])


def draft(client, data):
    result, sources = draft_record(client, data), finding_sources(data)
    lines = ["# Report draft", "", "A language model wrote this draft from supplied findings, not images.",
             "It requires the radiologist’s review and signature.", LIMITS,
             f"Model {escape(result['model'])} · Template {result['template_version']}", "", LIMITS]
    for section, kept in result["sections"].items():
        lines.extend(["", "## " + section.title(), "", *bullets(kept)])
    if result["unused"]:
        lines.extend(["", "## Findings not used in the draft", "",
                      *(f"- {escape(k)} — {escape(sources[k])}" for k in result["unused"])])
    return finish(lines, result["rejected"])


def explain(plan, client=None):
    # A plan without quotations is explained from its citations.
    check_schema(plan, "target-plan")
    lines, items = summary(plan, LIMITS)
    if client is None:
        return "\n".join(lines + ["", "The language model is disabled or not configured.", ""])
    meta, answer = client.ask("plan", items, record(sentences=SENTENCES))
    if answer.get("sentences") == []:
        raise ValueError("Endpoint returned an empty explanation")
    names = {o["name"] for o in plan["organs_at_risk"].values()} | {v["name"] for v in plan["volumes"]}
    names.update(o["name"] for v in plan["volumes"] for o in v["outputs"])
    for group in ("anatomy", "organs_at_risk"):
        names.update(item["source"]["roi"] for item in plan[group].values() if "source" in item)
    lines.extend(["", "## Language model explanation", "",
                  f"Model {escape(meta['model'])} · Template {meta['template_version']}",
                  LIMITS, ""])
    kept, rejected = sentences(answer, "sentences", items, names)
    return finish(lines + bullets(kept), rejected)
