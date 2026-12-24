"""Typed conditions. None denotes a decision that needs more information."""


def check_value(name, definition, value):
    kind = definition["type"]
    if kind == "boolean":
        valid = type(value) is bool
    elif kind == "enum":
        valid = value in definition["values"]
    else:
        valid = isinstance(value, list) and all(v in definition["values"] for v in value)
    if not valid:
        raise ValueError(f"{name}: invalid {kind} value")


def leaves(condition):
    """Yield all atomic predicates, including ones in nondeciding branches."""
    if "always" in condition:
        return
    if "not" in condition:
        yield from leaves(condition["not"])
    elif "all" in condition or "any" in condition:
        for child in condition.get("all", condition.get("any")):
            yield from leaves(child)
    elif "known" in condition:
        yield "known", condition["known"], None
    else:
        op = "equals" if "equals" in condition else "includes"
        yield op, condition[op]["fact"], condition[op]["value"]


def validate_condition(condition, facts):
    used = set()
    for op, name, value in leaves(condition):
        if name not in facts:
            raise ValueError(f"unknown fact {name}")
        used.add(name)
        if op == "known":
            continue
        definition = facts[name]
        if (op == "includes") != (definition["type"] == "enum_set"):
            raise ValueError(f"{name}: invalid operator {op}")
        check_value(name, definition, [value] if op == "includes" else value)
    return used


def evaluate(condition, facts):
    """Return (True, False or None, set of unknown facts blocking the result)."""
    if "always" in condition:
        return condition["always"], set()
    if "not" in condition:
        result, blockers = evaluate(condition["not"], facts)
        return (None if result is None else not result), blockers
    for op, decisive in (("all", False), ("any", True)):
        if op in condition:
            blockers = set()
            for child in condition[op]:
                result, unknown = evaluate(child, facts)
                if result is decisive:
                    return decisive, set()
                blockers.update(unknown)
            return (None, blockers) if blockers else (not decisive, set())
    op, name, expected = next(leaves(condition))
    value = facts.get(name, "unknown")
    if value == "unknown":
        return None, {name}
    if op == "known":
        return True, set()
    return (expected in value if op == "includes" else expected == value), set()


def prove_exclusive(volume, facts, notes):
    """Check only assignments relevant to this volume, before expanding any sets."""
    from itertools import combinations, product

    variants = volume["variants"]
    conditions = [volume["include_when"], *(v["when"] for v in variants)]
    names = sorted({name for c in conditions for _, name, _ in leaves(c)})
    domains = []
    count = 1
    for name in names:
        definition = facts[name]
        values = definition.get("values", [False, True])
        subsets = definition["type"] == "enum_set"
        count *= 2 ** len(values) if subsets else len(values)
        if count > 4096:
            return False
        if subsets:
            values = [list(s) for n in range(len(values) + 1) for s in combinations(values, n)]
        domains.append(values)
    gap = None
    for row in product(*domains):
        witness = dict(zip(names, row))
        if evaluate(volume["include_when"], witness)[0]:
            matches = [v["id"] for v in variants if evaluate(v["when"], witness)[0]]
            if not matches and gap is None:
                gap = witness
            if len(matches) > 1:
                raise ValueError(f"{volume['name']}: multiple true variants {matches[:2]} for {witness}")
    if gap is not None:
        notes.append(dict(code="variants_coverage_gap", volume=volume["name"], example=gap))
    return True


def witness(conditions, definitions, fixed=None):
    """Find one completion. Only membership bits mentioned in predicates matter."""
    from itertools import combinations

    facts = {k: v for k, v in (fixed or {}).items() if v != "unknown"}
    predicates = [leaf for condition in conditions for leaf in leaves(condition)]

    def search():
        pending = set()
        for condition in conditions:
            value, unknown = evaluate(condition, facts)
            if value is False:
                return None
            pending.update(unknown)
        if not pending:
            return facts.copy()
        key = min(pending, key=lambda k: (definitions[k]["type"] == "enum_set", k))
        definition = definitions[key]
        domain = definition.get("values", [False, True])
        if definition["type"] == "enum_set":
            bits = sorted({v for op, k, v in predicates if k == key and op == "includes"})
            domain = (list(group) for n in range(len(bits)+1) for group in combinations(bits, n))
        for value in domain:
            facts[key] = value
            result = search()
            if result is not None:
                return result
        del facts[key]
        return None

    return search()


def conflict_witness(protocol, key):
    """A different inclusion decision or a different selected variant changes the plan."""
    from itertools import combinations
    definitions = protocol["facts"]
    targets = [*protocol["volumes"], *protocol["organs_at_risk"].values()]
    for target in targets:
        include = target.get("include_when", {"always": True})
        for condition in [include, *({"all": [include, v["when"]]} for v in target.get("variants", []))]:
            if not any(k == key for _, k, _ in leaves(condition)):
                continue

            def substitute(node, reading):
                if "not" in node:
                    return {"not": substitute(node["not"], reading)}
                for op in ("any", "all"):
                    if op in node:
                        return {op: [substitute(child, reading) for child in node[op]]}
                value = evaluate(node, {key: reading})[0]
                return node if value is None else {"always": value}

            for a, b in combinations(definitions[key]["values"], 2):
                left, right = substitute(condition, a), substitute(condition, b)
                for x, y in ((left, right), (right, left)):
                    common = witness([x, {"not": y}], definitions)
                    if common is not None:
                        for name, fact in definitions.items():
                            common.setdefault(name, [] if fact["type"] == "enum_set" else
                                              fact.get("values", [False])[0])
                        return [{**common, key: reading} for reading in (a, b)]
    raise ValueError(f"{key}: conflict never changes a plan")


def deciding_refs(condition, facts):
    """Keep citations supporting the actual result, including nested negation."""
    yield from condition.get("rule_refs", [])
    if "not" in condition:
        yield from deciding_refs(condition["not"], facts)
    for op in ("any", "all"):
        if op in condition:
            value = evaluate(condition, facts)[0]
            for child in condition[op]:
                if evaluate(child, facts)[0] == value:
                    yield from deciding_refs(child, facts)
