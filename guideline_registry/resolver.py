"""Compile a protocol and structured facts without choosing clinical defaults."""
from itertools import product
from math import prod

from target_engine.empty import EMPTY_INPUTS
from target_engine.spec import spec_hash, validate_spec
from . import answers as domains
from .conditions import deciding_refs, evaluate, leaves, witness
from .evidence_text import what_to_check
from .protocol_evidence import millimetres
from .protocol_schema import check_currency
from .protocol_currency import currency_record
from .quotations import without_fingerprints
from .protocol_validation import (engine_omissions, engine_refs, organs, parameter_names, references,
                                  specification, structure, validate_facts, validate_structure)


_STATUS = {True: "included", False: "excluded", None: "unresolved"}


def _checklist(protocol, facts, stats):
    result = {}
    for key, entry in protocol["organs_at_risk"].items():
        answer = domains.decide(entry, facts, protocol["facts"], stats)
        if answer:
            value, unknown, choices = answer
        else:
            value, unknown = evaluate(entry.get("include_when", {"always": True}), facts)
            choices = []
        item = dict(entry, status=_STATUS[value], unknown_facts=sorted(unknown), role="organ_at_risk")
        item["state"] = _STATUS[value]
        if value is True:
            item["constructibility"] = {"equivalent": "full", "approximation": "partial",
                                        "unavailable": "none"}[entry["definition_match"]]
            if entry["definition_match"] == "unavailable":
                item["action"] = "to be drawn manually"
                item["state"] = "to be drawn manually"
            else:
                item["executed_steps"] = [f"Copy {entry['source']['roi']} to {entry['name']}."]
        elif value is False:
            refs = [dict(r) for _, _, citations in choices for r in citations]
            if refs:
                item["restriction_refs"] = engine_refs(refs)
            item.update(rules_not_executed=[], advice=[])
            item["state"] = "excluded by rule" if refs else "not indicated by the answers given"
        else:
            # Inclusion is undecided, so no instruction or advice holds yet.
            item.update(common_manual_rules=[], rules_not_executed=[], advice=[])
        result[key] = item
    return result


def _decision(volume, facts, proven, answer=None):
    condition = volume["include_when"]
    result, blockers = evaluate(condition, facts)
    if answer:
        result, pending, choices = answer
        blockers = set(pending)
    used = {name for _, name, _ in leaves(condition)}
    status = _STATUS[result]
    selected = volume
    if "variants" in volume:
        selected = dict(volume, steps=[], constructibility=None, rules_not_executed=volume.get("rules_not_executed", []))
        refs = []
        if result is True:
            matches = []
            for branch in volume["variants"]:
                when = branch["when"]
                used.update(name for _, name, _ in leaves(when))
                applies, unknown = evaluate(when, facts)
                if answer:
                    applies = not pending and any(v == branch["id"] for _, v, _ in choices)
                    unknown = set()
                if applies:
                    matches.append(branch)
                blockers.update(unknown)
            if len(matches) > 1:
                raise ValueError(f"{volume['name']}: multiple true variants")
            if matches and (proven or not blockers):
                blockers.clear()
                selected.update(matches[0])
                for field in ("rules_not_executed", "advice"):
                    selected[field] = volume.get(field, []) + matches[0].get(field, [])
                refs.extend(deciding_refs(matches[0]["when"], facts))
                refs.extend(matches[0]["rule_refs"])
            else:
                status = "unresolved" if blockers else "no_applicable_rule"
        if "definition" in volume or volume.get("rules_not_executed") or volume.get("advice"):
            refs.extend(volume["rule_refs"])
        selected["rule_refs"] = refs
    decision = dict(name=volume["name"], role=volume["role"], dicom_type=volume["dicom_type"],
                    constructibility=selected["constructibility"],
                    rules_not_executed=selected["rules_not_executed"],
                    condition=condition, status=status,
                    evaluation={True: "true", False: "false", None: "unresolved"}[result],
                    facts_used={k: facts.get(k, "unknown") for k in sorted(used)},
                    unknown_facts=sorted(blockers), unresolved_parameters=[], blocked_by=[],
                    dropped_operands=[], qualified_distances=[], outputs=[])
    decision["advice"] = selected.get("advice", [])
    if "definition" in volume:
        decision["definition"] = volume["definition"]
    if answer and result is False:
        refs = [dict(r) for _, _, citations in choices for r in citations]
        if refs:
            decision["restriction_refs"] = engine_refs(refs)
    if "id" in selected:
        decision["variant"] = selected["id"]
    return selected, decision


def _note(fact):
    return {"note": fact["note"]} if "note" in fact else {}


def _source_conflicts(protocol, case, visible):
    facts = case["facts"]
    conflicts = {}
    for key, fact in protocol["facts"].items():
        if key in visible:
            conflicts[key] = dict(question=fact["question"], readings=fact["readings"],
                                  rule_refs=fact["rule_refs"], **_note(fact),
                                  value=facts.get(key, "unknown"), basis=case.get("basis", {}).get(key))
    return conflicts


def _plan(protocol, facts, sources, currency, decisions, checklist, spec, manual, report, unproven, stats):
    registry = currency_record(protocol, sources, currency)
    titles = report.get("organ_protocol_titles", {})
    verification = report["evidence_verification"]
    status = verification["status"]
    if status != "verified":
        code = "invalid" if status == "absent" and "warning" in verification else status
        message = verification.get("warning", f"Quotation verification record is {status}")
        registry["warnings"].append(dict(code=f"evidence_verification_{code}",
            message=message + ". Run verify with rule records.", detail={}))
    registry["warnings"].extend(_target_notices(decisions))
    visible, needed = domains.conflict_questions(protocol, facts["facts"], stats)
    if stats["limit_reached"]:
        registry["warnings"].append(dict(code="enumeration_limit",
            message=f"The limit of {domains.LIMIT} answer combinations was reached.",
            detail=dict(parts=stats["limit_reached"])))
    if manual:
        registry["warnings"].append(dict(code="manual_evidence",
            message="Some distances could not be checked automatically. Check them in the paper. "
                    "Each is listed under its structure.",
            detail=dict(count=len(manual))))
    executed = {item["name"]: {step["id"] for step in item["steps"]}
                for item in (spec or {}).get("structures", [])}

    def active_border(border):
        decision = decisions[border["volume"]]
        return (decision.get("variant") == border.get("variant") and
                any(border["step"] in executed[o["name"]] for o in decision["outputs"]))

    visual = set()
    for item in [*decisions.values(), *checklist.values()]:
        if item["status"] not in ("included", "unresolved"):
            continue
        for rule in item.get("rules_not_executed", []):
            keys = rule.get("anatomy", [])
            visual.update([keys] if isinstance(keys, str) else keys)
    for item in [*decisions.values(), *checklist.values()]:
        needed.update(item["unknown_facts"])
    questions = {key: dict(question=fact["question"], **_note(fact))
                 for key, fact in protocol["facts"].items()
                 if facts["facts"].get(key, "unknown") == "unknown"}
    return dict(schema="rtsegmentator.target-plan", schema_version="1.0",
                protocol_id=protocol["id"], title=protocol["title"], topic=protocol["topic"],
                **registry, encoder_notes=protocol["encoder_notes"],
                manual_evidence=[dict(row, what_to_check=what_to_check(row["reason_code"])) for row in manual],
                evidence_verification=verification, exclusivity_unproven=sorted(unproven),
                clip_borders=list(filter(active_border, report["clip_borders"])),
                visual_references=sorted(visual - (spec or {}).get("inputs", {}).keys()),
                unknown_facts={k: q for k, q in questions.items() if k in needed},
                unanswered_not_needed={k: q for k, q in questions.items() if k not in needed},
                source_conflicts=_source_conflicts(protocol, facts, visible),
                clinical_decision="The clinical decision on every structure remains with the clinician.",
                enumeration=stats,
                organ_protocols=[dict(link, title=titles[link["id"]]) if link["id"] in titles else dict(link)
                                 for link in protocol.get("organ_protocols", [])],
                answered_questions=[_answer(protocol["facts"][k], v) for k, v in facts["facts"].items()
                                    if v != "unknown"],
                facts=facts["facts"], basis=facts.get("basis", {}),
                parameter_selections=facts.get("parameter_selections", {}),
                declarations=facts.get("declarations", {}), parameters=protocol["parameters"],
                anatomy=protocol["anatomy"], organs_at_risk=checklist,
                volumes=list(decisions.values()), spec_sha256=spec_hash(spec) if spec else None)


def _choices(names, parameters, selected, limit, decision):
    pending = sorted(names - selected.keys())
    ranges = [k for k in pending if "range" in parameters[k]]
    options = [parameters[k]["options"] for k in pending if k not in ranges]
    blockers = pending if prod(map(len, options)) > limit else ranges
    decision["unresolved_parameters"] = blockers
    if blockers and decision["status"] == "included":
        decision["status"] = "unresolved"
    if decision["status"] != "included" or decision["constructibility"] == "none":
        return
    fixed = {k: selected[k] for k in sorted(names & selected.keys())}
    for combination in product(*options):
        yield {**fixed, **dict(zip(pending, combination))}


def _operands(volume, decision, decisions):
    """Propagate exclusions, then trace only surviving steps from the output."""
    if not volume["steps"]:
        return volume
    steps, dropped, blocked_refs = [], set(), {}
    excluded = {name for name, dep in decisions.items() if dep["status"] == "excluded"}
    empty = excluded.copy()
    for step in volume["steps"]:
        op = step["op"]
        kept = []
        for i, name in enumerate(step["inputs"]):
            if name not in empty:
                kept.append(name)
                continue
            action = EMPTY_INPUTS[op][int(i > 0)]
            if action == "block":
                blocked_refs[step["id"]] = name
                continue
            dropped.add(name)
            if action == "empty":
                kept.clear()
                break
        if not kept:
            empty.add(step["id"])
        else:
            if len(kept) == 1 and op in ("preserve", "subtract"):
                op = "union"
            retained = dict(step, inputs=kept, op=op)
            if kept != step["inputs"]:
                retained["dropped_operands"] = [name for name in step["inputs"] if name in empty]
            steps.append(retained)

    final = volume["steps"][-1]["id"]
    reachable = {final}
    for step in reversed(steps):
        if step["id"] in reachable:
            reachable.update(step["inputs"])
    decision["dropped_operands"] = sorted(dropped)
    blocked = []
    unknown = set(decision["unknown_facts"])
    waiting = False
    for name in sorted(reachable & decisions.keys()):
        dep = decisions[name]
        if dep["status"] == "unresolved":
            waiting = True
        elif dep["status"] != "included" or dep["constructibility"] == "none":
            blocked.append(name)
        if dep["status"] in ("blocked", "unresolved"):
            unknown.update(dep["unknown_facts"])
    if decision["status"] in ("included", "unresolved"):
        decision["unknown_facts"] = sorted(unknown)
        if decision["status"] == "included":
            if final in empty:
                operands = {k for step in volume["steps"] for k in step["inputs"]}
                leaves = operands - {step["id"] for step in volume["steps"]}
                reason = "all_operands_excluded" if leaves <= excluded else "empty_after_exclusions"
                decision.update(status="excluded", reason=reason)
            elif reachable & blocked_refs.keys():
                refs = {blocked_refs[k] for k in reachable & blocked_refs.keys()}
                decision.update(status="blocked", reason="reference_excluded", blocked_by=sorted(refs))
            elif blocked:
                decision.update(status="blocked", blocked_by=blocked)
            elif waiting:
                decision["status"] = "unresolved"
    return dict(volume, steps=[s for s in steps if s["id"] in reachable])


def _construction_limits(protocol, decision, active, dependencies, decisions):
    mappings = {**protocol["anatomy"], **protocol["organs_at_risk"]}
    used = {k: {field: mappings[k][field] for field in ("definition_match", "definition_note")}
            for k in sorted(active & mappings.keys())}
    levels = [decision["constructibility"]]
    omissions = list(decision["rules_not_executed"])
    for key in sorted(active & protocol["organs_at_risk"].keys()):
        for rule in protocol["organs_at_risk"][key].get("rules_not_executed", []):
            levels.append("partial")
            omissions.append(dict(rule, organ=key))
    for dep in dependencies:
        parent = decisions[dep]
        used.update(parent["inputs_used"])
        levels.append(parent["effective_constructibility"])
        for rule in parent["rules_not_executed"]:
            inherited = {"volume": dep, **rule}
            if inherited not in omissions:
                omissions.append(inherited)
    # A volume with no selected variant has no construction rule to rate.
    effective = min(levels, key=("none", None, "partial", "full").index)
    decision.update(inputs_used=used, effective_constructibility=effective, rules_not_executed=omissions)


def _refs(protocol, volume, names, facts):
    # Shared definitions live in plan.anatomy and plan.organs_at_risk. They
    # may cite instructions for a different variant of this same volume.
    yield from volume["rule_refs"]
    yield from deciding_refs(volume["include_when"], facts)
    yield from references(volume.get("advice", []))
    yield from references(volume["steps"])
    yield from references(volume["rules_not_executed"])
    for key in sorted(names):
        yield from protocol["parameters"][key]["rule_refs"]


def _evidence(report, volume):
    live = {step["id"] for step in volume["steps"]}

    def used(item):
        return (item["volume"] == volume["name"] and item.get("variant") == volume.get("id")
                and item["step"] in live)

    qualified = [{k: v for k, v in item.items() if k not in ("volume", "variant")}
                 for item in report["qualified_distances"] if used(item)]
    return qualified, [item for item in report["manual_evidence"] if used(item)]


def _annotations(decision, values, steps, parameters):
    # The engine carries numeric parameters with free-text labels into the result.
    labels = values.copy()
    for item in decision["qualified_distances"]:
        field = item["field"]
        label = {"margin_mm": "margin", "offset": "offset", "thickness_mm": "wall thickness"}.get(
            field, field.removesuffix("_mm") + " margin")
        mm = (millimetres(values[item["parameter"]], item["unit"])
              if "parameter" in item else item["value_mm"])
        bound = {"minimum": "a minimum", "maximum": "a maximum", "approximate": "an approximate value",
                 "optional": "an optional distance"}
        toward = f" toward {item['toward']} of the landmark" if field == "offset" else ""
        labels[f"{item['step']}: {label} built at {mm} mm{toward}. The guideline states {bound[item['qualifier']]}."] = mm
    qualified = {item["step"] for item in decision["qualified_distances"] if item["field"] == "offset"}
    for step in steps:
        if "offset" in step and step["id"] not in qualified:
            offset = step["offset"]
            if "parameter" in offset:
                key = offset["parameter"]
                mm = millimetres(values[key], parameters[key]["unit"])
            else:
                mm = millimetres(offset["value"], offset["unit"])
            labels[f"{step['id']}: offset built at {mm} mm toward {offset['toward']} of the landmark."] = mm
    return labels


def _waiting(decision):
    """An undecided part is not missing yet, unless every remaining answer leaves it to be drawn manually."""
    return decision["status"] == "unresolved" and decision["effective_constructibility"] != "none"


def _companions(protocol, decisions, built):
    """Attach relations after all decisions, including forward references, are known."""
    for volume in protocol["volumes"]:
        group = volume.get("part_of_target")
        if not group:
            continue
        key = volume["name"]
        companions = []
        absent = waiting = False
        for name in group["with"]:
            other = decisions[name]
            outputs = [item["name"] for item in other["outputs"]]
            companions.append(dict(name=name, status=other["status"], outputs=outputs,
                                   constructibility=other["effective_constructibility"] or "unknown"))
            if other["status"] != "excluded" and not outputs:
                if _waiting(other):
                    waiting = True
                else:
                    absent = True
        if decisions[key]["status"] == "excluded" or (
                decisions[key]["effective_constructibility"] == "none" and all(
                    c["status"] == "excluded" or c["constructibility"] == "none" for c in companions)):
            absent = waiting = False
        info = dict(name=group["name"], companions=companions, warnings=["target_part_missing"] if absent else [])
        decisions[key]["part_of_target"] = info
        if waiting:
            # A build with these answers exports the target without its undecided part.
            info = dict(info, warnings=["target_part_missing"])
        for item in built[key]:
            item["annotations"]["part_of_target"] = info


def _shared(groups, field):
    if not groups:
        return []
    shared = set.intersection(*({r[field] for r in group} for group in groups))
    result = {}
    for group in groups:
        for rule in group:
            key = rule[field]
            if key in shared:
                entry = result.setdefault(key, dict(rule, rule_refs=[]))
                entry["rule_refs"] = engine_refs(entry["rule_refs"] + rule["rule_refs"])
    return list(result.values())


def _common_rules(volume, decision, facts, protocol, decisions, answer):
    """Intersect feasible branches after inheriting limits from live inputs."""
    if decision["evaluation"] != "true":
        # Inclusion is undecided, so no rule, limit or advice holds under every answer.
        decision.update(common_manual_rules=[], rules_not_executed=[], advice=[],
                        effective_constructibility=None)
        return
    if "variants" not in volume or "variant" in decision:
        decision["common_manual_rules"] = decision["rules_not_executed"]
        return
    if answer:
        ids = {v for _, v, _ in answer[2]}
        possible = [b for b in volume["variants"] if b["id"] in ids]
    else:
        ids = None
        possible = [v for v in volume["variants"] if
                    witness([volume["include_when"], v["when"]], protocol["facts"], facts) is not None]
        pending = set(decision["unknown_facts"])
        for branch in possible:
            pending.update(evaluate(branch["when"], facts)[1])
        decision["unknown_facts"] = sorted(pending)
    if ids is not None and possible and None not in ids and all(
            _branch_excluded(branch, decision, decisions) for branch in possible):
        # Every variant a completion can select loses all its operands.
        decision.update(status="excluded", reason="all_operands_excluded", unknown_facts=[])
        return
    groups = []
    for branch in possible:
        probe = dict(decision, constructibility=branch["constructibility"],
                     rules_not_executed=branch["rules_not_executed"])
        live = _operands(branch, probe, decisions)
        active = {k for step in live["steps"] for k in step["inputs"]}
        _construction_limits(protocol, probe, active, sorted(active & decisions.keys()), decisions)
        groups.append(volume.get("rules_not_executed", []) + probe["rules_not_executed"])
    common = _shared(groups, "reason") if groups else volume.get("rules_not_executed", [])
    advice = [volume.get("advice", []) + b.get("advice", []) for b in possible]
    if possible and all(b["constructibility"] == "none" for b in possible):
        decision["effective_constructibility"] = "none"
    decision.update(common_manual_rules=common, rules_not_executed=common,
                    advice=_shared(advice, "text") if advice else volume.get("advice", []))


def _branch_excluded(branch, decision, decisions):
    """Whether the branch loses every operand once it is selected."""
    probe = dict(decision, status="included", constructibility=branch["constructibility"],
                 rules_not_executed=branch["rules_not_executed"])
    _operands(branch, probe, decisions)
    return probe["status"] == "excluded" and probe.get("reason") == "all_operands_excluded"


def _clear_excluded(decision):
    """An excluded structure carries no construction content."""
    decision.update(rules_not_executed=[], advice=[], inputs_used={}, qualified_distances=[],
                    outputs=[], effective_constructibility=None)
    decision.pop("common_manual_rules", None)


def _target_notices(decisions):
    groups = {}
    for item in decisions.values():
        if "part_of_target" in item and item["status"] != "excluded":
            groups.setdefault(item["part_of_target"]["name"], []).append(item)
    for name, parts in groups.items():
        waiting = [p["name"] for p in parts if _waiting(p)]
        missing = [p["name"] for p in parts if not p["outputs"] and not _waiting(p)]
        if missing:
            manual = all(p["effective_constructibility"] == "none" for p in parts)
            message = f"{name} is drawn manually." if manual else f"{name} is incomplete."
            yield dict(code="target_drawn_manually" if manual else "target_part_missing",
                       message=message + " Review " + ", ".join(missing) + ".",
                       detail=dict(target=name, volume=missing[0], parts=missing))
        elif waiting and any(p["outputs"] for p in parts):
            yield dict(code="target_parts_undecided",
                       message=(f"{name} waits for answers. Not decided yet: {', '.join(waiting)}. "
                                "A build now would leave it incomplete."),
                       detail=dict(target=name, volume=waiting[0], parts=waiting))


def _answer(fact, value):
    def label(v):
        if isinstance(v, bool):
            return "Yes" if v else "No"
        reading = fact.get("readings", {}).get(v, {})
        return reading.get("label", fact.get("labels", {}).get(v, v.replace("_", " ")))
    text = (", ".join(map(label, value)) or "None") if isinstance(value, list) else label(value)
    return dict(question=fact["question"], answer=value, label=text)


def _steps(protocol, item, original):
    """Name intermediate results by position, leaving engine identifiers private."""
    names = {k: v["source"]["roi"] for k, v in protocol["anatomy"].items() if "source" in v}
    names.update({k: v["name"] for k, v in protocol["organs_at_risk"].items()})
    for index, (step, rule) in enumerate(zip(item["steps"], original), 1):
        operands = [names.get(k, k) for k in step["inputs"]]
        verbs = {"expand": "Expand", "contract": "Contract", "union": "Combine",
                 "intersection": "Intersect", "slicewise_hull": "Form a hull on each slice of",
                 "wall": "Form a wall around", "fill_holes": "Fill holes in",
                 "keep_largest_component": "Keep the largest component of",
                 "keep_components_touching": "Keep components touching", "split_side": "Split",
                 "limit_extent": "Limit", "preserve": "Preserve", "subtract": "Subtract"}
        op = step["op"]
        text = verbs[op] + " " + " and ".join(operands)
        if op == "union" and len(operands) == 1:
            text = "Copy " + operands[0]
        elif op == "subtract":
            text = "Subtract " + " and ".join(operands[1:]) + " from " + operands[0]
        elif op == "keep_components_touching":
            text = f"Keep components of {operands[0]} touching " + " and ".join(operands[1:])
        elif op == "limit_extent":
            landmark = rule["landmark"]
            if landmark != "centroid":
                landmark += " edge"
            text = f"Set the {rule['border']} border of {operands[0]} at the {landmark} of {operands[1]}"
        elif op == "split_side":
            text = f"Keep the part of {operands[0]} {step['side']} of the centroid of {operands[1]}"
        elif op == "fill_holes":
            text += " (" + step["mode"].replace("_", " ") + ")"
        for field, mm in step.items():
            if field.endswith("_mm"):
                distance = rule["offset" if field == "offset_mm" else field]
                source = protocol["parameters"][distance["parameter"]] if "parameter" in distance else distance
                direction = distance.get("toward", field[:-3])
                qualifier = source.get("qualifier", "")
                if source.get("zero") == "not_stated":
                    qualifier = "not stated"
                if field == "offset_mm":
                    text += f", offset {abs(mm)} mm toward {direction}"
                else:
                    text += f", {direction} {abs(mm)} mm"
                if qualifier:
                    text += f" ({qualifier})"
        yield text + "."
        names[step["id"]] = f"the result of step {index}"


def step_refs(step, parameters):
    """The references of one step, its distances and their parameters."""
    refs = list(step["rule_refs"])
    for value in step.values():
        if isinstance(value, dict):
            refs.extend(value.get("rule_refs", []))
            if "parameter" in value:
                refs.extend(parameters[value["parameter"]]["rule_refs"])
    return engine_refs(refs)


def _inherit_targets(order, decisions, built):
    built_by_name = {s["name"]: s for group in built.values() for s in group}
    for key in order:
        decision = decisions[key]
        targets = set()
        for item in built[key]:
            group = item["annotations"].get("part_of_target")
            if group and group["warnings"]:
                targets.add(group["name"])
            for step in item["steps"]:
                for operand in step["inputs"]:
                    parent = built_by_name.get(operand)
                    if parent:
                        targets.update(parent["annotations"].get("incomplete_targets", []))
        if targets and built[key]:
            decision.update(incomplete_targets=sorted(targets), effective_constructibility="partial")
            for item in built[key]:
                item["annotations"].update(incomplete_targets=sorted(targets), constructibility="partial")


def resolve(protocol, facts, sources, currency, *, max_combinations=4, vocabulary=None, rules_dir=None, protocol_path=None, today=None):
    """Return (spec or None, plan). Pass the registry vocabulary to check membership
    at resolution time, or use an already vocabulary-validated protocol.
    """
    if type(max_combinations) is not int or max_combinations < 1:
        raise ValueError("max_combinations must be a positive integer")
    if isinstance(currency, dict):
        currency = [currency]
    check_currency(currency)
    report = validate_structure(protocol, sources, currency, vocabulary, rules_dir, protocol_path=protocol_path, today=today)
    return resolve_validated(protocol, facts, sources, currency, report, max_combinations)


def resolve_validated(protocol, facts, sources, currency, report, max_combinations=4):
    """Resolve facts using the validation report for this exact registry snapshot."""
    validate_facts(protocol, facts)
    unproven = {note["volume"] for note in report["notes"] if note["code"] == "variants_exclusivity_unproven"}
    stats = dict(limit=domains.LIMIT, largest=0, limit_reached=[])
    volumes, decisions, answers = {}, {}, {}
    originals = {v["name"]: v for v in protocol["volumes"]}
    for name, item in originals.items():
        answers[name] = domains.decide(item, facts["facts"], protocol["facts"], stats)
        volumes[name], decisions[name] = _decision(item, facts["facts"], name not in unproven, answers[name])
    checklist = _checklist(protocol, facts["facts"], stats)
    selected = {key: int(v) if isinstance(v, float) and v.is_integer() else v
                for key, v in facts.get("parameter_selections", {}).items()}
    facts = dict(facts, parameter_selections=selected)
    built = {key: [] for key in volumes}
    needed = {}
    manual = []
    for key in report["order"]:
        volume, decision = volumes[key], decisions[key]
        volume = _operands(volume, decision, decisions)
        qualified, checks = _evidence(report, volume)
        for distance in qualified:
            parameter = distance.get("parameter")
            if parameter in selected and "range" in protocol["parameters"][parameter]:
                bounds = protocol["parameters"][parameter]["range"]
                if not bounds["min"] <= selected[parameter] <= bounds["max"]:
                    relation = "above" if selected[parameter] > bounds["max"] else "below"
                    distance["notice"] = (f"{parameter} {relation} the printed range, "
                                          f"permitted by the {distance['qualifier']}")
        decision["qualified_distances"] = qualified
        decision["zero_distances"] = [
            dict(step=step["id"], field=field, **distance)
            for step in volume["steps"] for field, distance in sorted(step.items())
            if field.endswith("_mm") and "zero" in distance
        ]
        names = parameter_names(volume)
        active = {i for step in volume["steps"] for i in step["inputs"]}
        dependencies = sorted(active & volumes.keys())
        refs = list(_refs(protocol, volume, names, facts["facts"]))
        for dep in dependencies:
            refs.extend(decisions[dep]["rule_refs"])
        decision["rule_refs"] = engine_refs(refs)
        _construction_limits(protocol, decision, active, dependencies, decisions)
        for dep in dependencies:
            if decisions[dep]["status"] != "excluded":
                names.update(needed[dep])
        needed[key] = names
        if decision["status"] in ("excluded", "no_applicable_rule"):
            continue
        alternatives = bool(names - selected.keys())
        choices = _choices(names, protocol["parameters"], selected, max_combinations, decision)
        for index, values in enumerate(choices, 1):
            name = f"{key}_a{index}" if alternatives else key
            links = {}
            for dep in dependencies:
                links[dep] = next(o["name"] for o in decisions[dep]["outputs"]
                                  if o["parameters"].items() <= values.items())
            item = structure(volume, name, values, links, decision["rule_refs"], protocol["parameters"])
            omissions = engine_omissions(decision["rules_not_executed"])
            annotations = dict(protocol_id=protocol["id"],
                               parameters=_annotations(decision, values, volume["steps"], protocol["parameters"]),
                               constructibility=decision["effective_constructibility"], rules_not_executed=omissions)
            if decision["dropped_operands"]:
                annotations["dropped_operands"] = decision["dropped_operands"]
            if checks:
                annotations["manual_evidence"] = checks
            if qualified:
                annotations["qualified_distances"] = qualified
            if alternatives:
                annotations["alternative_of"] = key
            if "variant" in decision:
                annotations["variant"] = decision["variant"]
            item["annotations"] = annotations
            built[key].append(item)
            decision["outputs"].append(dict(name=name, alternative_of=key if alternatives else None,
                                            parameters=values, executed_steps=list(_steps(protocol, item, volume["steps"])),
                                            steps=[dict(id=step["id"], rule_refs=step_refs(step, protocol["parameters"]))
                                                   for step in volume["steps"]]))

        if decision["status"] == "unresolved":
            _common_rules(originals[key], decision, facts["facts"], protocol, decisions, answers[key])
        if built[key]:
            manual.extend(checks)

    for decision in decisions.values():
        if decision["status"] == "excluded":
            _clear_excluded(decision)
        state = decision["status"].replace("_", " ")
        if state == "excluded" and decision["evaluation"] == "false":
            state = "excluded by rule" if "restriction_refs" in decision else "not indicated by the answers given"
        elif state == "excluded" and decision.get("reason") == "all_operands_excluded":
            state = "not indicated by the answers given"
        elif state == "no applicable rule":
            state = "no rule of the protocol applies"
        elif state == "included" and decision["constructibility"] == "none":
            state = "to be drawn manually"
        elif (state == "unresolved" and decision["evaluation"] == "true"
              and not decision["unknown_facts"] and decision["unresolved_parameters"]):
            state = "value to choose"
        decision["state"] = state
    _companions(protocol, decisions, built)
    _inherit_targets(report["order"], decisions, built)
    structures = [s for group in built.values() for s in group] + organs(protocol, checklist, facts["facts"])
    spec = specification(protocol, structures) if structures else None
    if spec:
        # An organ can be an operand even when its own export is undecided.
        used = {key for item in structures for step in item["steps"] for key in step["inputs"]}
        spec["evidence_verification"] = report["evidence_verification"]["status"]
        for key in spec["inputs"].keys() - used:
            spec["inputs"].pop(key, None)
        spec["declarations"] = {k: v["status"] for k, v in facts.get("declarations", {}).items()
                                if k in spec["inputs"]}
        validate_spec(spec)
        spec = without_fingerprints(spec)
    return spec, without_fingerprints(
        _plan(protocol, facts, sources, currency, decisions, checklist, spec, manual, report, unproven, stats))
