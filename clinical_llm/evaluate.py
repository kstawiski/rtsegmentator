"""Score each offered question once against the vignette's stated answers."""
from collections import Counter

from .facts import offered, propose, protocol, sentence_breaks, validate
from .transport import parse


def counts():
    return dict(correct=0, wrong=0, missed=0, spurious=0, inferred=0, absent=0,
                grounded=0, ungrounded=0, failed=0, dropped=Counter())


def evidence_ranges(case, questions):
    expected, evidence = case["expected"], case["evidence"]
    stated = {key for key, value in expected.items() if value is not None}
    if expected.keys() != questions.keys() or evidence.keys() != stated:
        raise ValueError("Provide every offered question and evidence for each stated answer.")
    text = case["text"]
    edges = [0, *sentence_breaks(text), len(text)]
    sentences = [(text[a:b].strip(), a, b) for a, b in zip(edges, edges[1:])]
    ranges = {}
    for key, entries in evidence.items():
        validate(key, questions[key], expected[key])
        if not isinstance(entries, list) or not entries or any(
                not entry or entry not in {s for s, _, _ in sentences} for entry in entries):
            raise ValueError("Evidence must list whole sentences from the note.")
        ranges[key] = [(a, b) for s, a, b in sentences if s in entries]
    for key, values in case.get("acceptable_inference", {}).items():
        if key not in questions or key in stated or not isinstance(values, list):
            raise ValueError("List inferences only for unanswered questions.")
        for value in values:
            validate(key, questions[key], value)
    return ranges


def same(actual, expected):
    return set(actual) == set(expected) if isinstance(actual, list) else actual == expected


def evaluate(client, directory):
    overall, per_fact, cases = dict(counts(), unoffered=0), {}, []
    tested = set()
    failed = {}
    for path in sorted(directory.glob("*.json")):
        case = parse(path.read_text())
        identifier, expected = case["protocol_id"], case["expected"]
        questions = offered(protocol(identifier)[0])
        evidence = evidence_ranges(case, questions)
        try:
            result = propose(client, identifier, case["text"], evaluation=True)
        except ValueError as exc:
            # A failed note counts against every question it asks; none of them is tested by it.
            failed[path.name] = str(exc)
            for key in questions:
                for counter in (overall, per_fact.setdefault(identifier + "/" + key, counts())):
                    counter["failed"] += 1
            continue
        rejected = {r["id"] for r in result["rejections"]}
        labels, grounding, dropped = {}, {}, {}
        cases.append(dict(file=path.name, model=result["model"], template_version=result["template_version"],
                          labels=labels, grounding=grounding, dropped=dropped))
        overall["unoffered"] += len({r["id"] for r in result["rejections"] if r["reason"] == "id not offered"})
        for key in questions:
            name = identifier + "/" + key
            row = result["facts"][key]
            truth, actual = expected[key], row["value"]
            if truth is not None:
                tested.add(name)
            # An answer dropped for any reason other than silence was still a claim.
            claimed = row["status"] == "dropped" and row["reason"] != "no answer returned"
            if actual is None and truth is None and claimed:
                label = "spurious"
            elif actual is None:
                label = "absent" if truth is None else "missed"
            elif truth is None:
                allowed = case.get("acceptable_inference", {}).get(key, [])
                label = "inferred" if any(same(actual, v) for v in allowed) else "spurious"
            else:
                label = "correct" if same(actual, truth) else "wrong"
            labels[key] = label
            if label == "correct":
                # Grounded: no excerpt was rejected, every accepted excerpt lies in an evidence
                # sentence, and every evidence sentence is cited.
                places = [place for match in row["excerpts"] for place in match["places"]]
                inside = all(any(a <= p["start"] and p["end"] <= b for a, b in evidence[key]) for p in places)
                covered = all(any(a <= p["start"] and p["end"] <= b for p in places) for a, b in evidence[key])
                found = places and inside and covered and key not in rejected
                grounding[key] = "grounded" if found else "ungrounded"
            if row["status"] == "dropped":
                dropped[key] = row["reason"]
            for counter in (overall, per_fact.setdefault(name, counts())):
                counter[label] += 1
                if key in grounding:
                    counter[grounding[key]] += 1
                if key in dropped:
                    counter["dropped"][dropped[key]] += 1
    if not cases and not failed:
        raise ValueError("Empty evaluation set")
    overall["failed_notes"] = len(failed)
    return dict(overall=overall, per_fact=per_fact, cases=cases, failed=failed,
                untested=sorted(per_fact.keys() - tested))
