"""Check protocol quotations against extracted rules and printed distances."""
from decimal import Decimal
from pathlib import Path
import re
import unicodedata

from target_engine.spec import spec_hash
from .protocol_schema import read_json
from .quotations import fingerprints, is_fingerprint


def references(node):
    """Traverse in a stable order, independent of JSON object key order."""
    if isinstance(node, list):
        for item in node:
            yield from references(item)
    elif isinstance(node, dict):
        if isinstance(node.get("rule_refs"), list):
            yield from node["rule_refs"]
        for key in sorted(node):
            yield from references(node[key])


_TRANSLATE = str.maketrans({**dict.fromkeys("‐‑‒–—―−", "-"),
                            **dict.fromkeys("‘’‚‛‹›", "'"),
                            **dict.fromkeys('“”„‟«»', '"'), **dict.fromkeys("\xad\u200b\u200c\u200d\ufeff")})


_DASH = re.compile(r"(?<![A-Za-z0-9])-|-(?![A-Za-z0-9])")
_UNICODE_DASH = re.compile(r"[‐‑‒–—―−]")
_RANGE_DASH = re.compile(r"(?<=\d)[‐‑‒–—―−](?=\d)")


def _normal(text):
    if not isinstance(text, str):
        raise ValueError("expected a string")
    # Keep the integer part separate before NFKC turns 1½ into 11⁄2.
    text = re.sub(r"(?<=\d)(?=[¼½¾⅐-⅞])", " ", text)
    text = unicodedata.normalize("NFKC", text)
    # A numeric range keeps its dash; any other dash must not hide the word after it.
    text = _RANGE_DASH.sub("-", text)
    text = _UNICODE_DASH.sub(" - ", text).translate(_TRANSLATE)
    # A hyphen inside a word or between a number and its unit keeps its neighbours.
    result = " ".join(_DASH.sub(" - ", text).split())
    if not result:
        raise ValueError("empty quotation or identifier")
    return result


def _passages(node):
    if isinstance(node, list):
        for value in node:
            yield from _passages(value)
    if isinstance(node, dict):
        if "quote" in node:
            _normal(node["locator"])
            yield _normal(node["quote"]), node["locator"]
        for value in node.values():
            yield from _passages(value)


def _load_rules(directory, sources):
    path = directory / "rule_sources.json"
    rules = {}
    seen = set()
    try:
        mapping = read_json(path)
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("expected a slug to source mapping")
        for slug, source in mapping.items():
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", slug):
                raise ValueError("invalid slug")
            if not isinstance(source, str) or not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", source):
                raise ValueError(f"invalid source id for {slug}")
        for slug, source in sorted(mapping.items()):
            path = directory / f"{slug}.json"
            records = read_json(path)
            if not isinstance(records, list):
                raise ValueError("expected a list of rules")
            for rule in records:
                key = _normal(rule["rule_id"])
                if key in seen:
                    raise ValueError(f"duplicate rule {key}")
                seen.add(key)
                passages = list(_passages(rule))
                if not passages:
                    raise ValueError(f"no quotations for {key}")
                if source in sources:
                    rules[source, key] = passages, spec_hash(rule)
    except (KeyError, TypeError, ValueError, OSError, RecursionError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return rules


_CELL = re.compile(r"[|¦\t\r\n\u2028\u2029\u2500-\u257f]")


def _characters(text):
    bad = {c for c in text.translate(_TRANSLATE) if unicodedata.category(c) == "Cf"}
    # Greek variables in the dose expression BEDα/β form mathematical notation.
    text = re.sub(r"\bBEDα/β\b", "BED α/β", text)
    for word in re.findall(r"[^\W\d_]+", text.translate(_TRANSLATE)):
        scripts = {unicodedata.name(c, "").split(" ")[0] for c in word if c.isalpha()}
        if len(scripts) > 1:
            bad.update(word)
    if bad:
        raise ValueError("format character or mixed scripts: " + ", ".join(f"U+{ord(c):04X}" for c in sorted(bad)))


def check_rules(protocol, rules_dir):
    if rules_dir is not None and fingerprints(protocol):
        raise ValueError("The quotation check needs the texts of the quotations. Set GUIDELINE_QUOTES_DIR.")
    sources = {protocol["source_id"], *protocol.get("additional_sources", [])}
    rules = _load_rules(Path(rules_dir), sources) if rules_dir is not None else None
    cited = set()
    for ref in references(protocol):
        source, key = ref["source_id"], _normal(ref["rule_id"])
        if source not in sources:
            raise ValueError(f"reference outside protocol source: {source}")
        _characters(ref["quote"])
        quote = _normal(ref["quote"])
        if rules is None:
            continue
        cited.add((source, key))
        if (source, key) not in rules:
            raise ValueError(f"unknown rule {key} for {source}")
        if not any(locator == ref["locator"] and
                   quote == passage
                   for passage, locator in rules[source, key][0]):
            raise ValueError(f"{key}: quote not found at locator {ref['locator']}")
    if rules is not None:
        return spec_hash([(source, key, rules[source, key][1]) for source, key in sorted(cited)])


def citation_set(reading):
    """Compare the same evidence independently of reference order and typography."""
    return frozenset((r["source_id"], _normal(r["rule_id"]), _normal(r["locator"]))
                     for r in reading["rule_refs"])


def millimetres(value, unit):
    distance = Decimal(str(value))
    if unit == "cm":
        sign, digits, exponent = distance.as_tuple()
        distance = Decimal((sign, digits, exponent + 1))
    return int(distance) if distance == distance.to_integral() else float(distance)


OPPOSITE = {"left": "right", "right": "left", "anterior": "posterior",
            "posterior": "anterior", "superior": "inferior", "inferior": "superior"}
_DIRECTIONS = {
    "left": "left|lateral|medial|mediolateral|bilateral|left-right|(?-i:LR|L[-/]R)|right[-/]left|left/right|medial[-/]lateral|medio/lateral",
    "right": "right|lateral|medial|mediolateral|bilateral|left-right|(?-i:LR|L[-/]R)|right[-/]left|left/right|medial[-/]lateral|medio/lateral",
    "anterior": "anterior|ventral|(?-i:AP|A[-/]P)|anterior(?:ly)?[-/]posterior|antero-?posterior|antero-?lateral|front",
    "posterior": "posterior|dorsal|(?-i:AP|A[-/]P)|anterior(?:ly)?[-/]posterior|antero-?posterior|postero-?lateral",
    "superior": "superior|cranial|cephalad|cephalic(?:al)?|above|upper|top|cranio-?caudal|supero-?inferior|(?-i:SI|S[-/]I|CC)|superior[-/]inferior|cranial[-/]caudal",
    "inferior": "inferior|caudal|caudad|below|lower|bottom|cranio-?caudal|supero-?inferior|(?-i:SI|S[-/]I|CC)|superior[-/]inferior|cranial[-/]caudal",
}
# A compound names both axes. Lateral and medial cover both sides.
for prefix, axes in {"antero": ("anterior",), "postero": ("posterior",),
                     "supero": ("superior",), "infero": ("inferior",),
                     "cranio": ("superior",), "caudo": ("inferior",),
                     "medio": ("left", "right"), "latero": ("left", "right")}.items():
    for suffix in ("anterior", "posterior", "superior", "inferior", "medial", "lateral", "cranial", "caudal"):
        ends = {"medial": ("left", "right"), "lateral": ("left", "right"),
                "cranial": ("superior",), "caudal": ("inferior",)}.get(suffix, (suffix,))
        for axis in set(axes + ends):
            _DIRECTIONS[axis] += f"|{prefix}-?{suffix}"

_GENERAL = re.compile(
    r"\b(?:all directions|other directions|other margins|circumferential|isotropic(?:al)?|uniform|"
    r"elsewhere|remaining|on all sides|same margin|likewise|also|radial|around(?! +[.0-9]))(?:ly)?\b", re.I)
# Cross-references such as "likewise" rule out an unstated zero but do
# not say which positive distance applies to an individual direction.
_GENERAL_PROOF = re.compile(
    r"\b(?:all directions|other directions|other margins|circumferential|isotropic(?:al)?|uniform|"
    r"on all sides|radial)(?:ly)?\b", re.I)
_PLANE = re.compile(r"\b(?:axial|sagittal|coronal|transverse)(?:ly)?\b", re.I)
_ANATOMY = re.compile(
    r"\b(?:(?:anterior|posterior) (?:superior|inferior) iliac spine|"
    r"(?:inferior|superior) (?:vena cava|mesenteric|rectal|gluteal|vesical|epigastric|"
    r"hypogastric|pubic ram(?:us|i)))\b", re.I)
_BOUND = re.compile(
    r"(?P<minimum>\b(?:at least|minimum|minimal|more than|greater than|or more|(?:not|no) less than)\b|\b(?:exceeding|over|min)\b\.?|⩾|≧|≥|>=?)"
    r"|(?P<maximum>\b(?:up to|maximum|maximal|(?:no|not) more than|at most|less than|or less)\b|\b(?:under|max)\b\.?|⩽|≦|≤|<=?)"
    r"|(?P<approximate>\b(?:approximately|around|about|roughly|circa)\b|\bapprox\b\.?|\b(?:ca|nearly|almost)\b\.?|[~≈≃≅∼])"
    r"|(?P<optional>\b(?:may|optional|can be|could|might|discretion|permitted|allowed|acceptable)\b)", re.I)
_NUMBER = r"(?:\d+(?:[.,]\d+)?|\.\d+)"
_UNIT = r"(?:(?-i:mm|cm)|(?:milli|centi)met(?:er|re)s?)\b(?!\s*(?:[/^%]|(?:Hg|per|squared|cubed)\b))"
_SUFFIX = rf" *-? *{_UNIT}"
_FIRST = rf"{_NUMBER}(?:{_SUFFIX})?"
_LAST = rf"{_NUMBER}{_SUFFIX}"
_MEASURE = re.compile(
    rf"(?<![\w./+\-^])(?<!\d,)\+?(?:"
    rf"(?P<range>(?<!\d )(?:between {_FIRST} and {_LAST}|{_FIRST} *(?:-? *to |-) *{_LAST}))|"
    rf"(?P<options>{_NUMBER}(?:(?:, +(?:and |or )?| (?:and|or) | */ *){_NUMBER})*"
    rf"(?:, +(?:and |or )?| (?:and|or) | */ *){_LAST})|{_LAST})", re.I)
_NEGATION = re.compile(
    r"\b(?:no(?! (?:less|more) than\b)|not(?! (?:less|more) than\b)|without|none|omit(?:s|ted|ting)?|"
    r"omissions?|except(?:ion|ions)?|exclud(?:e[ds]?|ing)|exclusions?|unless|other than|never|but|"
    r"cannot|\w+n't|avoid(?:ing|ed|s)?|neither|nor|rather than|instead of)\b", re.I)
_STOP = re.compile(
    r"[!?]|(?<!\be\.g)(?<!\bi\.e)(?<!\bapprox)(?<!\bet al)(?<!\bfig)(?<!\bfigs)(?<!\bvs)"
    r"(?<!\bcf)(?<!\bmax)(?<!\bmin)(?<!\bca)(?<!\bno)(?<!\b[a-z])(?<!\betc)(?<!\bref)(?<!\bsec)(?<!\bal)(?<!\bincl)(?<!\btab)\."
    r"(?!\s*(?-i:[a-z]))(?=\s|$|(?-i:[A-Z][a-z])|(?<=(?-i:[a-z]{3})\.)(?-i:[A-Z]))", re.I)
_WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()


_WORD_VALUES = {word: i for i, word in enumerate(_WORDS)}
for tens, name in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2):
    _WORD_VALUES[name] = tens * 10
    for i, one in enumerate(_WORDS[1:10], 1):
        _WORD_VALUES[name + "-" + one] = tens * 10 + i
_WORD_PATTERN = r"\b(?:" + "|".join(sorted(_WORD_VALUES, key=len, reverse=True)).replace("-", "[- ]") + r")\b"
_SPELLED = re.compile(_WORD_PATTERN, re.I)
_SPELLED_LENGTH = re.compile(
    rf"(?P<words>{_WORD_PATTERN}(?:(?:, +(?:and |or )?| (?:and|or) ){_WORD_PATTERN})*)"
    rf" *-? *(?P<unit>{_UNIT})", re.I)
_FRACTION = re.compile(rf"(?<![\w.])(?P<n>\d+) *[/⁄] *(?P<d>\d+){_SUFFIX}", re.I)
_ENDPOINT = rf"(?:{_WORD_PATTERN}|{_NUMBER})"
_WORD_RANGE = re.compile(
    rf"\b(?:(?:between )(?P<a>{_ENDPOINT}) and (?P<b>{_ENDPOINT})|"
    rf"(?P<c>{_ENDPOINT}) *(?:to\b|-) *(?P<d>{_ENDPOINT})){_SUFFIX}", re.I)
_TWO_BOUNDS = re.compile(rf"\bat least (?P<a>{_NUMBER})(?:{_SUFFIX})? and at most (?P<b>{_NUMBER}){_SUFFIX}", re.I)
_CONDITION = re.compile(r"\b(?:if|when|where|unless|in case of|only|except)\b", re.I)
_REGION = re.compile(r"\b(?:upper|mid|lower|low) pelvis\b", re.I)
_CONTRACT_WORD = re.compile(
    r"\b(?:trim(?:s|med|ming)?|contract(?:ion|s|ed|ing)?|shrink(?:s|ing)?|shrunk(?:en)?|"
    r"subtract(?:ed|s|ing|ion)?|minus|inside|within|retract(?:ed|s|ing|ion)?)\b", re.I)
_WALL_WORD = re.compile(r"\b(?:walls?|rind|shells?|rings?|thickness)\b", re.I)
_EXPANSION = re.compile(
    r"\b(?:margins?|expansions?|expand(?:s|ed|ing)?|isotropic(?:al)?(?:ly)?|around|beyond|"
    r"added|generous(?:ly)?|grow(?:s|n|ing)?|extend(?:s|ed|ing)?(?! over\b)|extensions?)\b", re.I)
_OTHER_QUANTITY = re.compile(
    r"\b(?:thickness of a slice|slices?|length|long|diameter|size|below the|above the|"
    r"from the|extending over|measuring)\b", re.I)
_VOLUME = re.compile(rf"(?<![\w.]){_NUMBER} *(?:cm *3|cm3|cc|ml)\b", re.I)
_CLEAR_BORDER = {"inferior": r"caudal(?:ly)?", "superior": r"cranial(?:ly)?"}
_STATED_WORDS = {
    "inferior": r"inferior(?:ly)?|caudal(?:ly)?",
    "superior": r"superior(?:ly)?|cranial(?:ly)?",
    "anterior": r"anterior(?:ly)?|ventral",
    "posterior": r"posterior(?:ly)?|dorsal",
    "left": r"left|lateral(?:ly)?|medial(?:ly)?",
    "right": r"right|lateral(?:ly)?|medial(?:ly)?",
}


def _unit(token):
    return "mm" if token.lower().startswith("m") else "cm"


def _endpoint(token):
    if token[0].isalpha():
        return Decimal(_WORD_VALUES[token.lower().replace(" ", "-")])
    return _number(token)


def _number(token):
    if "," in token and len(token.split(",")[1]) == 3:
        raise ValueError("ambiguous decimal comma")
    return Decimal(token.replace(",", "."))


def _sentences(text):
    left = 0
    for stop in _STOP.finditer(text):
        yield left, stop.end()
        left = stop.end()
    if text[left:].strip():
        yield left, len(text)


def _boundaries(text, start, end):
    for i in (start, end):
        if not 0 < i < len(text):
            continue
        a, b = text[:i], text[i:]
        if (re.search(r"\w$", a) and re.match(r"\w", b)
                or re.search(r"\w-$", a) and re.match(r"\w", b)
                or re.search(r"\w$", a) and re.match(r"-\w", b)
                or re.search(r"\d[.,]?$", a) and re.match(r"[.,]?\d", b)
                or re.search(r"[±+/<>=≈~≃≅≤≥^%-] *$", a) and re.match(r"[.\d]", b)
                or re.search(r"(?:\d|[mc]m) *$", a, re.I) and re.match(r" *[±+/<>=≈~≃≅≤≥^%]", b)
                or re.search(r"\d *$", a) and re.match(r" *[a-zA-Z]", b) and
                re.match(r" *(?:[mc]m|gy|ml|days?|min|ng|times|cgy)\b", b, re.I)):
            raise ValueError("clause cuts a numeric token, unit, qualifier or word")
        for m in (*_MEASURE.finditer(text), *_FRACTION.finditer(text)):
            if m.start() < i < m.end():
                raise ValueError("clause cuts a numeric token or unit (keep both range parameter endpoints)")


def _locations(node, clause):
    _characters(clause)
    clause = _normal(clause)
    failure = "clause not found in own cited quote"
    candidates = []
    for ref in node["rule_refs"]:
        # A table number separated by a spaced dash is a label, not a range endpoint.
        text = _normal(ref["quote"])
        parsed = re.sub(r"(\bTable \d+ )- ", r"\1— ", text, flags=re.I)
        start = text.find(clause)
        while start >= 0:
            end = start + len(clause)
            try:
                _boundaries(parsed, start, end)
            except ValueError as exc:
                failure = str(exc)
            else:
                spans = [(a, b) for a, b in _sentences(parsed) if a < end and b > start]
                a, b = spans[0][0], spans[-1][1]
                candidates.append((ref, parsed[a:b], start-a, end-a))
            start = text.find(clause, start + 1)
    if not candidates:
        raise ValueError(failure)
    return candidates


def _specific(direction):
    return rf"(?<!-)\b(?:{_DIRECTIONS[direction]})(?:ly)?\b(?!-)"


def _directions(text):
    return {d for d in _DIRECTIONS if re.search(_specific(d), text, re.I)}


_FALSE_DIRECTION = re.compile(
    r"\b(?:SI joint(?:s)?|LR patients?|lower risk|right (?:after|away)|left (?:unmodified|intact|unchanged|alone)|"
    r"(?:is|was|are|were|be|been) left|(?:see|described|shown|mentioned|noted|listed|discussed|as) (?:above|below)|"
    r"(?:above|below) (?:text|table|figure|section))\b", re.I)


def _blank(match):
    return " " * len(match[0])


def _masked(text):
    # Mask the entire phrase before taking the clause, even when the noun
    # which disambiguates an adjective lies outside the clause.
    noun = (r"(?:(?:border|edge|margins|limit|aspect|pole|part|end|surface|wall|tip|third|quarter|"
            r"portion|segment|level|region|side|lobe|extent|bladder|rectum|prostate|vessel|artery|vein|sacrum|symphysis|mesorectum|obturator|femur|ilium|urethra|capsule)s?"
            r"|hal(?:f|ves)|boundar(?:y|ies))")
    word = "(?:" + "|".join(dict.fromkeys(_DIRECTIONS.values())) + ")"
    pattern = (rf"\b{word}\b(?! to\b)(?=(?: (?!the |of |and |or )\w+){{0,3}} {noun}\b"
               rf"(?! of (?:\d|at least|minimum|not less than)))|\b{noun} of (?!\d)(?:\w+ ){{0,3}}?{word}\b(?= \w)")
    masked = _REGION.sub(_blank, _ANATOMY.sub(_blank, _FALSE_DIRECTION.sub(_blank, text)))
    return re.sub(pattern, _blank, masked, flags=re.I)


def _check_unstated(step, parameters, direction):
    if not direction:
        raise ValueError("not_stated requires a direction")
    sources = [step] + [parameters[v["parameter"]] for v in step.values()
                        if isinstance(v, dict) and "parameter" in v]
    if fingerprints(sources):
        return  # The review record replaces the check where the texts are not stored.
    for ref in references(sources):
        text = _normal(ref["quote"])
        for a, b in _sentences(text):
            sentence = text[a:b]
            if re.search(rf"\b(?:{_STATED_WORDS[direction]})\b", sentence, re.I):
                raise ValueError(f"not_stated contradicts a direction word in {ref['rule_id']}")
            named = _directions(_masked(sentence))
            measured = _MEASURE.search(sentence) or _SPELLED_LENGTH.search(sentence)
            if _GENERAL.search(sentence) or (measured and (not direction or not named or direction in named)):
                raise ValueError(f"not_stated contradicts a distance in {ref['rule_id']}")


def _bounds(sentence, start, end, node, reasons, spans):
    # "7 mm around the vessel" names the target, not an approximate distance.
    found = [m for m in _BOUND.finditer(sentence)
             if not (m.lastgroup == "approximate" and m[0].lower() == "around"
                     and any(b <= m.start() and not sentence[b:m.start()].strip() for _, b in spans))]
    declared = node.get("qualifier")
    if "option_context" in reasons:
        if not any(m.lastgroup == "optional" for m in found) or declared == "optional":
            raise ValueError("expected option wording without an optional qualifier")
        found = [m for m in found if m.lastgroup != "optional"]
    if "threshold" in reasons:
        # Only inequalities on separate numbers outside the length clause.
        kept = []
        for m in found:
            tail = sentence[m.end():]
            if ((m.end() <= start or m.start() >= end)
                    and re.fullmatch(r"[<>≤≥]=?", m[0])
                    and re.match(r" *(?:[0-9]|[A-Z][0-9])", tail)
                    and (not _MEASURE.match(tail.lstrip()) or "other_length" in reasons)):
                continue
            kept.append(m)
        if len(kept) == len(found):
            raise ValueError("expected a separate numeric threshold")
        found = kept
    if "two_bounds" in reasons:
        if declared or [m.lastgroup for m in found] != ["minimum", "maximum"]:
            raise ValueError("expected only the two bounds of the range")
        return
    if "bound_not_applicable" in reasons:
        # Only discard identifiable non-quantitative uses. Intervening words
        # alone never establish that a bound is unrelated to the distance.
        kept = []
        for m in found:
            tail = sentence[m.end():]
            if (m[0].lower() in ("around", "about") and
                    (re.match(r" (?:a|an|the)\b", tail, re.I) or
                     any(m.start() >= b for _, b in spans))):
                continue
            kept.append(m)
        if len(kept) == len(found):
            raise ValueError("no unrelated bound for bound_not_applicable")
        found = kept
    if "other" not in reasons:
        for m in found:
            if m.lastgroup != "optional" and (m.start() < start or m.end() > end):
                raise ValueError(f"qualifier omitted from clause: {m[0]}")
    labels = {m.lastgroup for m in found}
    if "other" in reasons:
        if declared and declared not in labels:
            raise ValueError("no matching qualifier")
        labels = {m.lastgroup for m in found if any(
            m.end() <= a and re.fullmatch(r"[\s:,(]*(?:of )?(?:an? )?(?:margin of )?", sentence[m.end():a], re.I)
            or m.start() >= b and m[0].lower() != "around" and re.fullmatch(r" *,? *", sentence[b:m.start()])
            for a, b in spans)}
        if not labels:
            # A preceding quantity can carry its own bound. Preserve the guard
            # against dropping a bound shared by an uninterrupted list.
            for m in found:
                if declared or m.lastgroup == "optional":
                    continue
                if not re.search(r"\d.*[,):]", sentence[m.end():start]):
                    raise ValueError("qualifier omitted from clause")
            return
    if labels != ({declared} if declared else set()):
        raise ValueError(f"qualifier does not match bound words {[m[0] for m in found]}")


def _residue(sentence, spans, reasons):
    if "other" in reasons:
        return
    rest = list(sentence)
    for a, b in spans:
        rest[a:b] = " " * (b-a)
    residue = re.sub(r"\bTable \d+ — ", "", "".join(rest), flags=re.I)
    if re.search(r"(?<!\w)\d+ +\d", sentence):
        raise ValueError("split digits in sentence")
    sign = r"(?:±|\+ */ *-)"
    if re.search(rf"\d *{sign}|{sign} *\d|×|\b(?:minus|negative)\b", residue, re.I):
        raise ValueError("negative, split or ambiguous measurement or other quantities")
    if re.search(r"\brespectively\b", residue, re.I) and "respectively" not in reasons:
        raise ValueError("respectively requires manual assignment")
    if "other_length" in reasons:
        if not _MEASURE.search(residue):
            raise ValueError("expected another length")
        residue = _MEASURE.sub(_blank, residue)
    # Identifiers have letters joined to digits. A quantity with a unit
    # (including one printed without a space) remains a quantity.
    extra = (_MEASURE.search(residue) or _SPELLED.search(residue)
             or re.search(r"(?<!\w)\d+(?!\w)|\b(?:hundred|thousand|million|half|quarter|dozen)\b|"
                          r"\b\d+(?:[.,]\d+)?(?:c?gy|ml|cc|kg|mg|cm|mm|days?|min|hours?)\b", residue, re.I))
    if "other_quantity" in reasons:
        if not extra or _MEASURE.search(residue) or _SPELLED_LENGTH.search(residue):
            raise ValueError("expected another non-length quantity")
    elif extra:
        raise ValueError("expected one measurement and no other quantities in sentence")


def _measurements(sentence, start, end, node, reasons):
    expected = [Decimal(str(x)) for x in _values(node)]
    matches = [m for m in _MEASURE.finditer(sentence) if start <= m.start() and m.end() <= end]
    values, spans = [], []
    fraction = _FRACTION.search(sentence)
    word_range = _WORD_RANGE.search(sentence)
    # A hyphen inside twenty-five joins one number, not two endpoints.
    if word_range and word_range["c"] and _SPELLED_LENGTH.fullmatch(word_range[0]):
        word_range = None
    if fraction:
        if "fraction" not in reasons or not start <= fraction.start() < fraction.end() <= end:
            raise ValueError("fraction requires manual fraction evidence for the whole length")
        if ("value" not in node or not int(fraction["d"]) or
                expected[0] * int(fraction["d"]) != int(fraction["n"])):
            raise ValueError("fraction does not match value")
        matches = []
        values = expected
        spans.append(fraction.span())
    elif "fraction" in reasons:
        raise ValueError("missing fraction")
    elif "two_bounds" in reasons or word_range and _SPELLED.search(word_range[0]):
        if "range" not in node:
            raise ValueError("a range must be encoded as a range parameter")
        if "two_bounds" in reasons:
            match = _TWO_BOUNDS.search(sentence)
        elif "spelled_range" in reasons:
            match = word_range
        else:
            raise ValueError("spelled range requires manual spelled_range evidence")
        if not match or not start <= match.start() < match.end() <= end:
            raise ValueError("expected the complete range with both ends")
        matches = []
        values = [_endpoint(v) for v in match.groups() if v]
        spans.append(match.span())
    elif "spelled_range" in reasons:
        raise ValueError("expected a spelled range")
    elif "spelled_number" in reasons:
        if matches:
            raise ValueError("spelled_number requires a number word with a length unit")
        for m in _SPELLED_LENGTH.finditer(sentence):
            if start <= m.start() and m.end("words") <= end:
                if "range" in node or re.search(r"\b(?:between|to) $|[-/] *$", sentence[:m.start()], re.I):
                    raise ValueError("use spelled_range for a spelled range")
                values.extend(_endpoint(w[0]) for w in _SPELLED.finditer(m["words"]))
                spans.append(m.span())
    for a, b in spans:
        if any(_unit(u) != node["unit"] for u in re.findall(_UNIT, sentence[a:b], re.I)):
            raise ValueError("wrong unit")
        if re.search(r"- *$", sentence[:a]):
            raise ValueError("negative or ambiguous measurement")
    printed = set()
    for m in matches:
        if re.search(r"- *$", sentence[:m.start()]):
            raise ValueError("negative or ambiguous measurement")
        if m["range"] and "range" not in node:
            raise ValueError("a range must be encoded as a range parameter")
        if "range" in node and not m["range"]:
            raise ValueError("expected a printed range with the same ends (use two_bounds for paired bounds)")
        pairs = re.findall(rf"({_NUMBER})(?: *-? *({_UNIT}))?", m[0], re.I)
        units = [_unit(u or pairs[-1][1]) for _, u in pairs]
        printed.update(units)
        for (n, _), unit in zip(pairs, units):
            value = _number(n)
            if unit != node["unit"]:
                value *= Decimal("10" if unit == "cm" else "0.1")
            values.append(value)
        spans.append(m.span())
    if not values:
        if re.search(r"\b(?:hundred|thousand|million)\b", sentence, re.I):
            raise ValueError("spelled_number supports English numbers only through ninety-nine")
        if _SPELLED_LENGTH.search(sentence):
            raise ValueError("use spelled_number for English lengths through ninety-nine")
        raise ValueError("missing whole numeric token with length unit or non-length unit")
    if ("value" in node and len(values) in (1, 2) and matches
            and not matches[0]["options"]):
        # A parenthesized conversion may lie inside or outside the clause.
        for alt in _MEASURE.finditer(sentence):
            if len(matches) == 2 and alt.span() != matches[1].span():
                continue
            if alt.span() == spans[0] or alt["range"] or alt["options"]:
                continue
            a, b = sorted((matches[0], alt), key=lambda x: x.start())
            if (re.fullmatch(r" *\( *", sentence[a.end():b.start()]) and re.match(r" *\)", sentence[b.end():])
                    and _unit(re.search(_UNIT, a[0], re.I)[0]) != _unit(re.search(_UNIT, b[0], re.I)[0])):
                unit = _unit(re.search(_UNIT, alt[0], re.I)[0])
                converted = _number(re.search(_NUMBER, alt[0])[0]) * (10 if unit == "cm" else 1)
                if converted == expected[0] * (10 if node["unit"] == "cm" else 1):
                    spans = [(a.start(), b.end())]
                    values = values[:1]
                    break
    if values != expected and any(unit != node["unit"] for unit in printed):
        # A printed unit may differ when the converted value is equal.
        raise ValueError(f"wrong unit, expected {node['unit']}")
    if "range" in node and values != expected:
        raise ValueError("expected a printed range with the same ends")
    if "value" in node and values != expected:
        raise ValueError("numbers absent or not one measurement matching the printed numeric token")
    if "options" in node and (set(values) != set(expected) or len(values) != len(expected)):
        raise ValueError("option numbers absent or extra measurement (check for wrong unit)")
    separated = any(not re.fullmatch(r" *(?:, *(?:and |or )?|and |or |/ *)", sentence[a:b], re.I)
                    for (_, a), (b, _) in zip(spans, spans[1:]))
    if "separated_options" in reasons and ("options" not in node or not separated):
        raise ValueError("expected separated options")
    if separated and reasons.isdisjoint({"other", "separated_options"}):
        raise ValueError("option measurements must form one list")
    _residue(sentence, spans, reasons)
    _bounds(sentence, start, end, node, reasons, spans)


def _zero(sentence, start, end, direction, reasons):
    clause = sentence[start:end]
    word = _specific(direction) if direction else r"(?!)"
    absence = (rf"\b(?:no (?:(?:additional|further|{word}) )?(?:margin|expansion)|no extra margin|"
               rf"without (?:a |any )?(?:margin|expansion)|expansion is omitted|"
               rf"{word} (?:direction )?(?:margin |expansion )?is omitted)\b")
    if re.search(r"\b(?:if|when|unless|in case of|only)\b", sentence, re.I) or re.search(
            r"\b(?:inadequate|insufficient|inappropriate|unacceptable|contraindicated|avoid|incorrect|never)\b",
            sentence, re.I):
        raise ValueError("zero must be asserted")
    measures = list(_MEASURE.finditer(clause))
    if measures:
        if "zero_words" in reasons:
            raise ValueError("expected zero in words")
        m = measures[0]
        if len(measures) != 1 or m["range"] or m["options"] or _number(re.search(_NUMBER, m[0])[0]):
            raise ValueError("stated zero contains a nonzero measurement")
    elif "zero_words" in reasons:
        m = re.search(rf"\b(?:no (?:{word} )?CTV margin|not expanded|do not expand|"
                      rf"omit (?:the )?(?:{word} )?(?:margin|expansion))\b", clause, re.I)
    else:
        m = re.search(rf"{absence}|\bzero{_SUFFIX}", clause, re.I)
        if not m and _GENERAL_PROOF.search(sentence[:start]):
            m = re.search(rf"\bexcept (?:for )?(?:the )?{word}(?: direction)?\b", clause, re.I)
    if not m:
        raise ValueError("stated zero requires explicit absence or zero length (use zero_words for omissions)")
    span = start + m.start(), start + m.end()
    rest = sentence[:span[0]] + " " + sentence[span[1]:]
    if _BOUND.search(sentence) or (_NEGATION.search(rest) and reasons.isdisjoint({"negation_not_applicable", "other"})):
        raise ValueError("bound or negation in zero sentence")
    _residue(sentence, [span], reasons)


def _orientation(sentence, clause, direction, node, border, reasons):
    text = _REGION.sub(_blank, _FALSE_DIRECTION.sub(_blank, sentence))
    if border and "border_orientation" in reasons and "offset" in node:
        # The offset undergoes its own complete proof, including the bound.
        text = text.replace(_normal(node["offset"]["clauses"][0]), " ", 1)
    if (border and direction in _CLEAR_BORDER
            and re.search(rf"\b{_CLEAR_BORDER[direction]}\b", clause, re.I)):
        # "caudally" and "cranially" state the border direction themselves.
        others = [d for d in _DIRECTIONS if d != direction and re.search(_specific(d), text, re.I)]
        if (not others and node["landmark"] in ("centroid", direction)
                and not _MEASURE.search(text) and not _SPELLED_LENGTH.search(text)):
            return
    if _MEASURE.search(text) or _SPELLED_LENGTH.search(text) or _BOUND.search(text):
        raise ValueError(f"missing direction {direction}: measurement or bound cannot prove a border or side direction")
    try:
        _residue(text, [], reasons)
    except ValueError as exc:
        raise ValueError(f"missing direction proof: {exc}") from exc
    if not border:
        named = _directions(text)
        specific = re.search(rf"(?<!-)\b{direction}\b(?!-)", clause, re.I)
        if named - {direction} or (reasons.isdisjoint({"direction_implied", "other"})
                                    and (not specific or direction not in named)):
            raise ValueError(f"missing direction {direction} for side")
        return
    landmark = node["landmark"]
    tokens = list(re.finditer("|".join(_specific(d) for d in _DIRECTIONS), text, re.I))
    if "border_orientation" in reasons:
        explicit = re.search(r"\b(\w+) border\b", text, re.I)
        if (explicit and not re.match(r" of\b", text[explicit.end():], re.I)
                and _directions(explicit[1]) - {direction}):
            raise ValueError("conflicting border direction")
        if len(tokens) > 1 and landmark != "centroid" and landmark not in _directions(tokens[-1][0]):
            raise ValueError("conflicting landmark direction")
        return
    if len(tokens) > 1:
        raise ValueError("multiple direction words: declare border_orientation to distinguish border from landmark")
    masked = re.sub(r"\b(above|below)\b|\b\w+(?= (?:to|of|from)\b)", " ", text, flags=re.I)
    if (direction not in _directions(masked) or direction not in _directions(clause)
            or re.search(r"\b(?:border|edge|side|wall|surface|aspect)s? of\b", text, re.I)
            or _ANATOMY.search(text) or re.search(r"\b(?:sacrum|bladder|rectal|rectum|iliac|wall|symphysis|mesorectum)\b", text, re.I)
            or landmark not in ("centroid", direction)):
        raise ValueError(f"missing direction {direction} for border or distinct landmark direction")


_CONTEXT = {
    "evaluation": r"\b(?:insufficient|inadequate|too small|too large|not enough)\b",
    "past_practice": r"\b(?:previously|formerly|historically|in the past|was used|were used)\b",
    "question": r"\?",
    "addition": r"\b(?:plus|in addition to|added to)\b",
    "figure": r"\b(?:figs?|figures?|scale[ -]?bars?)\b",
}


def _prove(location, node, direction, field, reasons, encoded, op=None):
    _, sentence, start, end = location
    border, side = field == "border", field == "side"
    zero = "zero" in node
    if not (border or side or zero):
        for volume in _VOLUME.finditer(sentence):
            if volume.start() < end and volume.end() > start:
                raise ValueError("volume, not a length")
    if (border or side or zero) and reasons & {
            "spelled_number", "fraction", "spelled_range", "two_bounds", "separated_options"}:
        raise ValueError("measurement reason requires a distance")
    if "border_orientation" in reasons and not border:
        raise ValueError("border_orientation only for borders")
    if "zero_words" in reasons and not zero:
        raise ValueError("zero_words only for stated zeros")
    if border and reasons & {"direction_implied", "bound_not_applicable"}:
        raise ValueError("use border_orientation for manual border orientation")
    if reasons.isdisjoint({"table_header", "other"}) and len(list(_sentences(sentence))) != 1:
        raise ValueError("expected one plain sentence")
    text = re.sub(r"\bnot enough\b", "", sentence, flags=re.I) if "evaluation" in reasons else sentence
    # "in case of no visible extension" states when the instruction applies.
    text = re.sub(r"\b(in case of|if|when|where) no\b", r"\1", text, flags=re.I)
    negated = _NEGATION.search(text)
    if not zero and negated and reasons.isdisjoint({"negation_not_applicable", "other"}):
        raise ValueError("negation or exception in sentence")
    if not negated and "negation_not_applicable" in reasons:
        raise ValueError("no negation or exception")
    for code, pattern in _CONTEXT.items():
        if "other" not in reasons and bool(re.search(pattern, sentence, re.I)) != (code in reasons):
            raise ValueError(f"check sentence context: {code}")
    if _PLANE.search(sentence) and "other" not in reasons:
        raise ValueError("missing direction for plane")
    if border or side:
        _orientation(sentence, sentence[start:end], direction, node, border, reasons)
        return
    masked = _masked(sentence)
    named = _directions(masked[start:end])
    all_named = _directions(masked)
    if re.search(r"(?<![-/])\bmedial(?:ly)?\b(?![-/])", masked, re.I) and reasons.isdisjoint({"other", "direction_implied"}):
        raise ValueError("medial direction requires context")
    if zero and not direction and all_named:
        raise ValueError("directional omission cannot prove a scalar zero")
    if zero:
        _zero(sentence, start, end, direction, reasons)
        if direction and direction not in named and direction in all_named and _MEASURE.search(sentence):
            raise ValueError("zero conflicts with a measurement in the requested direction")
    if direction:
        if ((named and direction not in named)
                or (all_named and direction not in all_named and "other" not in reasons)):
            raise ValueError(f"missing direction {direction}, conflicting sentence")
        if direction not in named and direction in all_named and _GENERAL.search(sentence):
            raise ValueError(f"quotation addresses {direction} separately")
        if (direction not in named and reasons.isdisjoint({"direction_implied", "other"})
                and not _GENERAL_PROOF.search(masked[start:end])):
            raise ValueError(f"missing direction {direction}")
    if reasons.isdisjoint({"direction_implied", "other"}) and all_named - encoded:
        raise ValueError("missing direction or unencoded direction in sentence")
    if not zero:
        _measurements(sentence, start, end, node, reasons)
    if not (border or side or zero):
        if op == "contract" and not _CONTRACT_WORD.search(sentence):
            raise ValueError(f"operation {op} is not stated in the sentence")
        if op == "wall" and not _WALL_WORD.search(sentence):
            raise ValueError(f"operation {op} is not stated in the sentence")
        if op == "expand":
            cue = _EXPANSION.search(sentence)
            if not cue and _OTHER_QUANTITY.search(sentence) and reasons.isdisjoint({"other_quantity", "other"}):
                raise ValueError("quantity is not a margin or expansion of the target")
            if not cue and not reasons:
                raise ValueError("missing expansion cue in sentence")
    if "direction_implied" in reasons and not direction:
        raise ValueError("direction_implied requires a direction")


def _check_item(node, direction, field, encoded, op=None, row=None):
    if field == "border":
        clause = node["border_clause"]
    elif field == "side":
        clause = node.get("side_clause", node["rule_refs"][0]["quote"])
    else:
        if len(node["clauses"]) != 1:
            raise ValueError("expected exactly one clause containing the complete value or option set")
        clause = node["clauses"][0]
    if fingerprints(node):
        # The texts are not stored here. The review record tells which citation proved the item.
        keys = ("source_id", "rule_id", "locator", "quote")
        ref = next((r for r in node["rule_refs"] if row and all(r[k] == row.get(k) for k in keys)), node["rule_refs"][0])
        return ref, clause, row and row["sentence"]
    cells = any(_CELL.search(unicodedata.normalize("NFKC", ref["quote"])) for ref in node["rule_refs"])
    manual = node.get("evidence_check")
    locations = _locations(node, clause)
    modes = [set()]
    if manual:
        codes = manual["reason_code"]
        modes.append(set(codes) if isinstance(codes, list) else {codes})
    for reasons in modes:
        for loc in locations:
            try:
                if cells and reasons.isdisjoint({"table_header", "other"}):
                    raise ValueError("multiple table cells: use single-cell evidence or table_header")
                _prove(loc, node, direction, field, reasons, encoded, op)
            except ValueError as exc:
                error = exc
                continue
            if manual and not reasons:
                raise ValueError("manual evidence refused because the automatic check passes")
            return loc[0], clause, loc[1].strip()
    raise error


def _values(node):
    if "range" in node:
        return [node["range"][k] for k in ("min", "max")]
    return node["options"] if "options" in node else [node["value"]]


def _same_distance(value, other):
    # Separate parameters can receive different selections, even with identical ranges.
    if "parameter" in value or "parameter" in other:
        return value.get("parameter") == other.get("parameter")
    if "value" in value and "value" in other:
        return millimetres(value["value"], value["unit"]) == millimetres(other["value"], other["unit"])
    return value == other


def _operation(step):
    inputs = step["inputs"]
    if step["op"] == "limit_extent" and len(inputs) == 2:
        landmark = step["landmark"]
        label = {"superior": "upper end", "inferior": "lower end", "centroid": "centroid"}.get(
            landmark, f"{landmark} edge")
        relation = "with an offset from" if "offset" in step else "at"
        return f"cut {inputs[0]} {relation} the {label} of {inputs[1]}"
    return step["op"] + " " + ", ".join(inputs)


def check_step(step, parameters, volume, variant, report, recorded):
    def distance(value):
        return parameters[value["parameter"]] if "parameter" in value else value

    for field, value in sorted(step.items(), key=lambda pair: (
            isinstance(pair[1], dict) and pair[1].get("zero") == "not_stated", pair[0])):
        orientation = field in ("border", "side")
        if not orientation and not (field.endswith("_mm") or field == "offset"):
            continue
        node = step if orientation else distance(value)
        direction = value if orientation else value.get("toward", field.removesuffix("_mm"))
        direction = direction if direction in _DIRECTIONS else None
        info = dict(volume=volume, step=step["id"], field=field)
        if variant:
            info["variant"] = variant
        path = f"{volume}.{step['id']}.{field}"
        if not orientation and "parameter" in value:
            info["parameter"] = value["parameter"]
            path += f" ({value['parameter']})"
        encoded = {direction}
        if not orientation:
            encoded.update(k[:-3] for k, v in step.items() if k.endswith("_mm") and _same_distance(value, v))
        detail = {k: node[k] for k in ("value", "unit", "qualifier", "options", "range", "zero") if k in node}
        if direction:
            detail["direction"] = direction
        if field == "border":
            detail["landmark"] = step["landmark"]
        rows = iter(recorded.get((volume, variant, step["id"], field), ()))
        def review(ref, clause, sentence, row):
            conditional = (bool(row and row.get("conditional")) if sentence is None or is_fingerprint(sentence)
                           else bool(_CONDITION.search(sentence)))
            report["review_sheet"].append(dict(info, operation=_operation(step), encoded=detail, clause=clause, sentence=sentence,
                quote=ref["quote"], rule_refs=node["rule_refs"], conditional=conditional,
                rule_id=ref["rule_id"], locator=ref["locator"], source_id=ref["source_id"],
                **node.get("evidence_check", {"mode": "automatic"})))
        try:
            if field == "offset" and direction not in (step["border"], OPPOSITE[step["border"]]):
                raise ValueError("toward must lie on the border axis")
            if field == "border":
                report["clip_borders"].append(dict(volume=volume, step=step["id"], border=direction,
                    landmark=step["landmark"], offset=step.get("offset"),
                    evidence_mode="manual" if "evidence_check" in node else "automatic",
                    **({"variant": variant} if variant else {})))
            if 0 in node.get("options", []):
                report["zero_distances"].append(dict(info, zero="stated", rule_refs=node["rule_refs"],
                                                     clauses=node["clauses"]))
            if "zero" in node:
                report["zero_distances"].append(dict(info, **node))
                if node["zero"] == "not_stated":
                    _check_unstated(step, parameters, direction)
                    for ref in node["rule_refs"]:
                        review(ref, "No clause (not stated)", ref["quote"], next(rows, None))
                    continue
            proof = node
            if field == "border" and "offset" in step:
                proof = dict(step, offset=distance(step["offset"]))
            row = next(rows, None)
            ref, clause, sentence = _check_item(proof, direction, field, encoded, step["op"], row)
            review(ref, clause, sentence, row)
        except ValueError as exc:
            clauses = node.get(field+"_clause", node.get("clauses", []))
            raise ValueError(f"{path}: {clauses!r}: {exc}") from exc
        if "evidence_check" in node:
            check = node["evidence_check"]
            report["manual_evidence"].append(dict(info, rule_id=ref["rule_id"],
                reason_code=check["reason_code"], note=check["note"]))
        if "qualifier" in node:
            if field == "offset":
                info["toward"] = direction
            printed = _values(node)
            mm = [millimetres(v, node["unit"]) for v in printed]
            report["qualified_distances"].append(dict(info, rule_id=ref["rule_id"], qualifier=node["qualifier"],
                **({"notice": "optional distance"} if node["qualifier"] == "optional" else {}),
                unit=node["unit"], value=printed[0] if "value" in node else printed,
                value_mm=mm[0] if "value" in node else mm))
