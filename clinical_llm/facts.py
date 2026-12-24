"""Propose grounded answers and require explicit, separately recorded confirmation."""
from bisect import bisect_right, bisect_left
from datetime import datetime, timezone
from hashlib import sha256
import json
import re
import unicodedata as ud

from guideline_registry import validate_protocol
from guideline_registry.conditions import check_value
from guideline_registry.protocol_schema import check_schema
from guideline_registry.protocol_validation import validate_facts
from guideline_registry.quotations import read_protocol
from guideline_registry.watch import DATA

from .shapes import ANSWERS, rows
from .transport import parse

LIMIT = ("The program checks that each excerpt occurs in the text. It cannot establish that "
         "the excerpt supports the answer. Read each excerpt beside its question and check "
         "negation, history, other patients and differential diagnoses.")


MAX_EXCERPTS = 8


def proposal_digest(proposal):
    fields = {k: v for k, v in proposal.items() if k != "proposal_sha256"}
    canonical = json.dumps(fields, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return sha256(canonical.encode("utf-8")).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def protocol(identifier, rules=None):
    if not re.fullmatch("[a-z0-9-]+", identifier):
        raise ValueError("Invalid protocol identifier")
    path = DATA / "protocols" / (identifier + ".json")
    p = read_protocol(path)
    if p["id"] != identifier:
        raise ValueError("Protocol identifier mismatch")
    validate_protocol(p, rules_dir=rules, protocol_path=path)
    return p, sha256(path.read_bytes()).hexdigest()


def offered(p):
    return {k: {field: v[field] for field in ("question", "note", "type", "values") if field in v}
            for k, v in p["facts"].items() if v.get("kind") not in ("policy", "source_conflict")}


def normalize(text):
    return " ".join("".join(c for c in ud.normalize("NFKC", text)
                            if ud.category(c) != "Cf" and c != "\u034f").split())


def indexed(text):
    # Keep combining sequences and Hangul composition together. Map expansions
    # back to whole source spans and verify the actual slice before accepting.
    chars, spans = [], []
    start = 0
    for end in range(1, len(text) + 1):
        if end < len(text):
            following = ud.normalize("NFKD", text[end])
            if ud.combining(following[0]):
                continue
            cluster = ud.normalize("NFKC", text[start:end])
            if ud.normalize("NFKC", cluster + following) != cluster + ud.normalize("NFC", following):
                continue
        for c in ud.normalize("NFKC", text[start:end]):
            if ud.category(c) == "Cf" or c == "\u034f":
                continue
            if c.isspace():
                c = " "
                if chars and chars[-1] == c:
                    spans[-1] = (spans[-1][0], end)
                    continue
            chars.append(c)
            spans.append((start, end))
        start = end
    return "".join(chars), spans


BREAK = re.compile(r"(?<=[.!?])(?=\s)|(?:\r\n|\n|\r(?!\n))[^\S\r\n]*(?:\r\n|\n|\r)")
# A full stop after these words, after a single letter or before a lower-case word does not end a sentence.
ABBREVIATIONS = {"e.g", "i.e", "etc", "vs", "approx", "fig", "figs", "no", "nos", "ref", "refs", "sec", "cf",
                 "al", "dr", "mr", "mrs", "ms", "prof", "st", "ca", "resp", "incl", "max", "min", "pt", "pts"}


def sentence_breaks(text):
    """Offsets where a sentence or paragraph ends."""
    breaks = []
    for m in BREAK.finditer(text):
        end = m.end()
        if m.group(0) == "" and text[m.start() - 1] == ".":
            word_match = re.search(r"([^\s(\[]+)\.$", text[:m.start()])
            word = word_match[1].casefold() if word_match else ""
            following = re.match(r"\s*(\S)", text[end:])
            if (word in ABBREVIATIONS or (len(word) == 1 and word.isalpha())
                    or (following and following[1].islower())):
                continue
        if breaks and not text[breaks[-1]:end].strip():
            breaks[-1] = end  # a paragraph break right after a full stop ends one sentence, not two
            continue
        breaks.append(end)
    return breaks


def comparable(text):
    return "".join(c for c in normalize(text).casefold() if not c.isspace() and not ud.category(c).startswith("P"))


def word(c):
    return c.isalnum() or c == "_" or ud.category(c).startswith("M")


def locate(text, index, question, excerpt):
    needle = normalize(excerpt)
    target = comparable(question)
    if target and comparable(needle) == target:
        raise ValueError("question only")
    haystack, spans = index
    boundaries = [0, *sentence_breaks(text), len(text)]
    places = []
    failure = "short excerpt" if len(needle) < 8 else "excerpt absent"
    pos = haystack.find(needle) if needle else -1
    while pos >= 0:
        stop = pos + len(needle)
        start, end = spans[pos][0], spans[stop - 1][1]
        partial = ((pos and word(haystack[pos - 1]) and word(needle[0])) or
                   (stop < len(haystack) and word(haystack[stop]) and word(needle[-1])))
        if partial:
            failure = "partial word"
        elif normalize(text[start:end]) == needle:
            # Show the sentence before and after as well, across paragraph breaks, so that
            # attribution ("Family history:") and later corrections stay in view.
            first, last = bisect_right(boundaries, start) - 1, bisect_left(boundaries, end)
            left = boundaries[max(first - 1, 0)]
            right = boundaries[min(last + 1, len(boundaries) - 1)]
            while left < start and text[left].isspace():
                left += 1
            context = text[left:right].rstrip()
            if target and len(needle) >= 8 and comparable(context) == target:
                raise ValueError("question only")
            places.append(dict(start=start, end=end, context=context, context_start=left))
        pos = haystack.find(needle, pos + 1)
    if not places or len(needle) < 8:
        raise ValueError(failure)
    return dict(text=text[places[0]["start"]:places[0]["end"]], places=places)


def question_text(key, definition):
    return definition.get("question") or f"Which value in {definition['unit']} applies to {key}?"


def validate(name, definition, value):
    check_value(name, definition, value)
    if isinstance(value, list) and len(set(value)) != len(value):
        raise ValueError("duplicate enum member")


def propose(client, identifier, text, rules=None, *, evaluation=False):
    client.check(text)
    p, digest = protocol(identifier, rules)
    questions = offered(p)
    if not questions:
        raise ValueError("This protocol asks no clinical questions. There is nothing to read from the note.")
    metadata, response = client.ask("facts", dict(questions=questions, text=text), ANSWERS)
    rejected, answers = [], {}
    for field in sorted(response.keys() - {"answers"}):
        rejected.append(dict(id=field, reason="unexpected top-level key"))
    for item in rows(response, "answers", dict(id=str, value=object, excerpts=object)):
        key = item["id"]
        if key not in questions:
            rejected.append(dict(id=key, reason="id not offered"))
        else:
            answers.setdefault(key, []).append(item)
        excerpts = item["excerpts"]
        if not isinstance(excerpts, list) or any(not isinstance(e, str) for e in excerpts):
            rejected.append(dict(id=key, reason="malformed excerpt"))
        if item["value"] is None and excerpts:
            rejected.append(dict(id=key, reason="excerpts on empty answer"))
    index = indexed(text)
    facts = {}
    for key, definition in {**p["facts"], **p["parameters"]}.items():
        question = question_text(key, definition)
        row = facts[key] = dict(question=question, status="left_to_clinician",
                                value=None, excerpts=[], reason="")
        if key not in questions:
            continue
        if key not in answers:
            row.update(status="dropped", reason="no answer returned")
            continue
        item = answers[key][0]
        value = item["value"]
        if len(answers[key]) != 1:
            row.update(status="dropped", reason="duplicate id")
        elif value is None:
            row.update(status="not_found")
        else:
            try:
                validate(key, definition, value)
            except ValueError:
                row.update(status="dropped", reason="invalid value")
                continue
            excerpts = item["excerpts"]
            seen = set()
            for excerpt in excerpts if isinstance(excerpts, list) else []:
                if not isinstance(excerpt, str):
                    continue
                normalized = normalize(excerpt)
                if normalized in seen:
                    continue
                seen.add(normalized)
                if len(row["excerpts"]) >= MAX_EXCERPTS:
                    rejected.append(dict(id=key, reason="excerpt limit reached"))
                    break
                try:
                    row["excerpts"].append(locate(text, index, question, excerpt))
                except ValueError as exc:
                    rejected.append(dict(id=key, reason=str(exc)))
            if row["excerpts"]:
                row.update(status="proposed", value=value)
            else:
                row.update(status="dropped", reason="no passing excerpt")
    if not evaluation and not any(row["status"] in ("proposed", "not_found") for row in facts.values()):
        raise ValueError("Missing usable answers to offered questions")
    result = dict(schema="rtsegmentator.clinical-facts-proposal", schema_version="2.1",
                  protocol_id=identifier, protocol_sha256=digest, text_sha256=sha256(text.encode()).hexdigest(),
                  time=now(), semantic_limit=LIMIT, facts=facts, rejections=rejected, **metadata)
    result["proposal_sha256"] = proposal_digest(result)
    check_schema(result, "clinical-facts-proposal")
    return result


def recheck(proposal, text):
    if proposal.get("schema_version") != "2.1":
        raise ValueError("This proposal uses an older or unknown format. Create it again.")
    check_schema(proposal, "clinical-facts-proposal")
    if proposal_digest(proposal) != proposal["proposal_sha256"]:
        raise ValueError("Proposal digest mismatch")
    if proposal["semantic_limit"] != LIMIT:
        raise ValueError("Unexpected semantic limit")
    p, digest = protocol(proposal["protocol_id"])
    if digest != proposal["protocol_sha256"] or sha256(text.encode()).hexdigest() != proposal["text_sha256"]:
        raise ValueError("Protocol or text digest mismatch")
    index = indexed(text)
    questions = offered(p)
    if proposal["facts"].keys() != p["facts"].keys() | p["parameters"].keys():
        raise ValueError("Proposal fields do not match protocol")
    for key, definition in {**p["facts"], **p["parameters"]}.items():
        row = proposal["facts"][key]
        if row["question"] != question_text(key, definition):
            raise ValueError("Question mismatch")
        if key not in questions:
            if row["status"] != "left_to_clinician":
                raise ValueError("Reserved decision")
        elif row["status"] == "left_to_clinician":
            raise ValueError("Unexpected reserved question")
        if row["status"] == "proposed":
            validate(key, questions[key], row["value"])
            if not row["excerpts"]:
                raise ValueError("Missing excerpt")
        elif row["excerpts"] or row["value"] is not None:
            raise ValueError("Unexpected evidence or value")
        if len({m["text"] for m in row["excerpts"]}) != len(row["excerpts"]):
            raise ValueError("Duplicate excerpt")
        for match in row["excerpts"]:
            if locate(text, index, row["question"], match["text"]) != match:
                raise ValueError("Excerpt or offsets changed")
    return p


def visible(text, lines=True):
    # Note text is escaped wholly: line breaks inside a quotation must not look like listing lines.
    def escape(c):
        if (c == "\n" and lines) or (ud.category(c) not in ("Cc", "Cf") and c not in INVISIBLE):
            return c
        raw = c.encode("utf-16-be").hex().upper()
        return "".join("\\u" + raw[i:i+4] for i in range(0, len(raw), 4))
    return "".join(map(escape, text))


INVISIBLE = {"\u034f", "\u115f", "\u1160", "\u3164", "\uffa0"}


def listing(proposal, record=None):
    lines = [LIMIT, "",
             f"Protocol: {proposal['protocol_id']}",
             f"Note SHA-256: {proposal['text_sha256']}",
             f"Proposal SHA-256: {proposal['proposal_sha256']}",
             "Confirm with --proposal-sha256 set to the proposal digest above."]
    reserved = []
    for key, row in proposal["facts"].items():
        title = f"{key}  {row['question']}"
        if row["status"] == "left_to_clinician":
            reserved.append(title)
            continue
        if record and key not in record["accepted"]:
            continue
        lines.extend(["", title, json.dumps(row["value"], ensure_ascii=False)
                      if row["status"] == "proposed" else "No answer proposed."])
        for match in row["excerpts"]:
            for place in match["places"]:
                sentence = place["context"]
                a = place["start"] - place["context_start"]
                b = place["end"] - place["context_start"]
                lines.append(visible(sentence[:a], False) + ">>>" + visible(sentence[a:b], False)
                             + "<<<" + visible(sentence[b:], False))
    if record:
        lines.extend(["", "Values set by hand"])
        for key, value in {**record["typed"], **record["typed_parameters"]}.items():
            lines.extend([f"{key}  {proposal['facts'][key]['question']}", json.dumps(value, ensure_ascii=False)])
        lines.append("Confirmed by " + record["confirmed_by"])
    else:
        lines.extend(["", "Questions left to the clinician", *reserved, "", "Rejected replies"])
        lines.extend(f"{key}  {row['reason']}" for key, row in proposal["facts"].items() if row["status"] == "dropped")
        lines.extend(f"{item['id']}  {item['reason']}" for item in proposal["rejections"])
    return visible("\n".join(lines) + "\n")


def confirm(proposal, text, accept, settings, who, reviewed):
    p = recheck(proposal, text)
    if reviewed != proposal["proposal_sha256"]:
        raise ValueError("The proposal differs from the listing you reviewed. Review it again.")
    accepted, typed, parameters = {}, {}, {}
    if not who.strip():
        raise ValueError("Confirmation requires a reviewer")
    for key in accept:
        if key in accepted or proposal["facts"].get(key, {}).get("status") != "proposed":
            raise ValueError("Accept each proposed id individually and only once")
        accepted[key] = proposal["facts"][key]["value"]
    for assignment in settings:
        key, sep, raw = assignment.partition("=")
        if not sep or key in accepted or key in typed or key in parameters:
            raise ValueError("Expected a distinct ID=VALUE")
        if key in p["parameters"]:
            parameters[key] = parse(raw)
        elif key in p["facts"]:
            definition = p["facts"][key]
            value = raw if definition["type"] == "enum" else parse(raw)
            validate(key, definition, value)
            typed[key] = value
        else:
            raise ValueError("Unknown setting")
    if not (accepted or typed or parameters):
        raise ValueError("Select or type an answer")
    result = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0", protocol_id=p["id"],
                  facts={**accepted, **typed}, parameter_selections=parameters)
    validate_facts(p, result)
    return result, dict(confirmed_by=who, time=now(), accepted=accepted, typed=typed,
                        model=proposal["model"], template_version=proposal["template_version"],
                        proposal_sha256=proposal["proposal_sha256"],
                        typed_parameters=parameters, protocol_sha256=proposal["protocol_sha256"], text_sha256=proposal["text_sha256"])
