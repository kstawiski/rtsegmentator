"""Resolve predicates over finite answer domains without inventing answers."""
from itertools import combinations, product

from .conditions import evaluate, leaves


LIMIT = 4096


def _columns(rows):
    """A column matters if two rows differing only there disagree."""
    if len(set(rows.values())) < 2:
        return set()
    return {i for i in range(len(next(iter(rows))))
            if any(rows[row[:i] + (0,) + row[i+1:]] != value for row, value in rows.items())}


def restrictions(condition, facts):
    """Citations on failed requirements. A true alternative defeats the restriction."""
    if evaluate(condition, facts)[0] is not False:
        return
    if condition.get("restriction"):
        yield from condition["rule_refs"]
    for child in condition.get("all", condition.get("any", [])):
        yield from restrictions(child, facts)


def outcomes(item, facts, definitions, stats):
    """Return the decision table and the questions indexing its rows.

    Every unanswered leaf of the inclusion condition and, when inclusion is not
    decided false, of each variant indexes a row, including leaves behind a
    short-circuited term that can still change the selected variant or the
    restriction citations. Count the remaining domains before constructing
    them, including power sets.
    """
    include = item.get("include_when", {"always": True})
    branches = item.get("variants", [])
    value = evaluate(include, facts)[0]
    conditions = [include] + ([b["when"] for b in branches] if value is not False else [])
    names = sorted({key for condition in conditions for _, key, _ in leaves(condition)
                    if facts.get(key, "unknown") == "unknown"})
    domains = []
    size = 1
    for key in names:
        definition = definitions[key]
        values = definition.get("values", [False, True])
        subsets = definition["type"] == "enum_set"
        size *= 2 ** len(values) if subsets else len(values)
        if size > LIMIT:
            if item["name"] not in stats["limit_reached"]:
                stats["limit_reached"].append(item["name"])
            return names, None
        if subsets:
            values = [list(group) for n in range(len(values)+1) for group in combinations(values, n)]
        domains.append(values)
    stats["largest"] = max(size, stats["largest"])
    complete = not names
    rows = {}
    for row in product(*(range(len(domain)) for domain in domains)):
        answers = dict(facts)
        answers.update((k, domain[i]) for k, domain, i in zip(names, domains, row))
        applies = evaluate(include, answers)[0]
        matches = [b["id"] for b in branches if applies and evaluate(b["when"], answers)[0]]
        if len(matches) > 1 and complete:
            raise ValueError(f"{item['name']}: multiple true variants")
        refs = tuple(tuple(sorted(r.items())) for r in restrictions(include, answers))
        variant = "overlap" if len(matches) > 1 else (matches[0] if matches else None)
        rows[row] = (applies, variant, refs)
    return names, rows


def decide(item, facts, definitions, stats):
    names, rows = outcomes(item, facts, definitions, stats)
    if rows is None:
        return None
    choices = set(rows.values())
    if any(variant == "overlap" for _, variant, _ in choices):
        # More than one variant matches some completion of the open answers.
        return None, names, choices
    relevant = sorted(names[i] for i in _columns(rows))
    values = {v for v, _, _ in choices}
    # Two ways to exclude a structure can yield different clinical states.
    value = values.pop() if len(values) == 1 else None
    if value is False and relevant:
        value = None
    return value, relevant, choices


def conflict_questions(protocol, facts, stats):
    """Withhold each reading. Other answers can change whether it matters."""
    pending = set()
    visible = set()
    for key, fact in protocol["facts"].items():
        if fact.get("kind") != "source_conflict":
            continue
        withheld = dict(facts, **{key: "unknown"})
        for item in [*protocol["volumes"], *protocol["organs_at_risk"].values()]:
            conditions = [item.get("include_when", {"always": True}),
                          *(b["when"] for b in item.get("variants", []))]
            if not any(k == key for c in conditions for _, k, _ in leaves(c)):
                continue
            names, rows = outcomes(item, withheld, protocol["facts"], stats)
            if key not in names:
                continue
            if rows is None:
                visible.add(key)
                pending.update(set(names) - {key})
                continue
            i = names.index(key)
            contexts = {}
            for row, result in rows.items():
                contexts.setdefault(row[:i] + row[i+1:], set()).add(result)
            changes = {row: len(results) > 1 for row, results in contexts.items()}
            if any(changes.values()):
                visible.add(key)
                names.pop(i)
                pending.update(names[j] for j in _columns(changes))
    return visible, pending
