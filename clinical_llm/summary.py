"""Build the local summary and its citation table from the same plan records."""
import re

from guideline_registry.conditions import evaluate, leaves
from guideline_registry.source_sections import clinician_locator


def deciding(condition, facts):
    """Only branches accounting for the result can explain an exclusion."""
    if "not" in condition:
        yield from deciding(condition["not"], facts)
    elif "all" in condition or "any" in condition:
        result = evaluate(condition, facts)[0]
        for child in condition.get("all", condition.get("any")):
            if evaluate(child, facts)[0] == result:
                yield from deciding(child, facts)
    else:
        for _, key, _ in leaves(condition):
            yield key


def origins(entry):
    return list(dict.fromkeys("supplied contour" if source.get("kind") == "supplied_rtstruct" else "segmentation"
                              for source in [entry.get("source", {}), *entry.get("alternatives", [])]))


def origin(entry):
    """The build takes the first source that has the contour. The plan cannot know which one that is."""
    first, *other = origins(entry)
    return first + "".join(f", or from the {kind} if the {first} has none" for kind in other)


DECLARED = {"outside_field_of_view": "outside the field of view", "not_supported": "not supported",
            "anatomically_absent": "anatomically absent", "failed": "failed"}


def declared(entry, plan, names):
    """What a declaration changes for an included structure, and whether the build can still attempt it."""
    if entry["status"] != "included" or not (entry.get("outputs") or entry.get("executed_steps")):
        return None, True
    keys = entry.get("inputs_used") or [key for key, organ in plan["organs_at_risk"].items() if organ is entry]
    missing = [(names[key], DECLARED[plan["declarations"][key]["status"]])
               for key in keys if key in plan["declarations"]]
    if not missing:
        return None, True
    if len(missing) == len(keys):
        reasons = " and ".join(f"{name} was declared {state}" for name, state in missing)
        return f"Will not be {'built' if entry.get('outputs') else 'copied'}: {reasons}.", False
    listed = " and ".join(f"{name} (declared {state})" for name, state in missing)
    return f"Will be built without {listed}, or not at all.", True


def status(entry, parameters=None):
    state = entry["status"]
    if state == "no_applicable_rule":
        return "No rule of the guideline applies to these answers."
    if state == "excluded":
        if entry.get("state") == "excluded by rule" or entry.get("restriction_refs"):
            return "Excluded by a rule of the guideline."
        if entry.get("reason") in ("all_operands_excluded", "empty_after_exclusions"):
            return "Excluded after inputs were removed."
        return "Not indicated by the answers given."
    if state == "unresolved":
        if entry.get("state") == "value to choose":
            chosen = [((parameters or {}).get(key, {}).get("label") or words(key))
                      for key in entry.get("unresolved_parameters", [])]
            return "A value is still to be chosen: " + ", ".join(chosen) + "."
        return "Not decided yet."
    if state == "blocked":
        return "Construction is blocked."
    if entry.get("definition_match") in ("approximation", "equivalent") and entry.get("rules_not_executed"):
        return f"Will be copied from the {origin(entry)}. Manual work remains."
    if entry.get("definition_match") == "approximation":
        return f"Will be copied from the {origin(entry)} as an approximation. Check it."
    if entry.get("definition_match") == "equivalent":
        return f"Will be copied from the {origin(entry)}."
    if not entry.get("outputs"):
        return "To be drawn manually."
    if entry["effective_constructibility"] == "full":
        return "Will be built by rule."
    return "Will be built in part. Manual work remains."


def parameter_name(key, parameter=None):
    label = (parameter or {}).get("label")
    return label or key.replace("_", " ")


def sentence(text):
    """Upper-case only the first letter so abbreviations keep their capitals."""
    return text[:1].upper() + text[1:]


QUALIFIERS = {"minimum": "at least ", "maximum": "at most ", "approximate": "about ", "optional": "optionally "}

COMPANIONS = {"included": "included", "excluded": "excluded", "unresolved": "not decided yet",
              "blocked": "construction blocked", "no_applicable_rule": "no rule applies"}


def place(ref):
    """The paper's section, table or figure for a reference, else its locator."""
    if ref.get("place"):
        return ref["place"]
    try:
        return clinician_locator(ref["locator"])
    except (KeyError, ValueError):
        return ref["locator"]


def citation(refs):
    """Each source and place once, after the quotations that the plan shows for it."""
    places = {}
    for ref in refs:
        quotes = places.setdefault((ref["source_id"], place(ref)), {})
        if ref.get("quote"):
            quotes[f'“{ref["quote"]}” '] = None
    return " ".join("".join(quotes) + f"({source}, {where})" for (source, where), quotes in places.items())


def cited(text, refs):
    return f"{text} {citation(refs)}" if refs else text


def allowed(parameter):
    unit = parameter["unit"]
    if "range" in parameter:
        bounds = parameter["range"]
        return f"{bounds['min']} {unit} to {bounds['max']} {unit}"
    return " or ".join(f"{v} {unit}" for v in parameter["options"])


def words(value):
    return value.replace("_", " ")


def label(value, record):
    if record.get("label"):
        return record["label"]
    if isinstance(value, list):
        return ", ".join(map(words, value)) or "None"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return words(value)


def question(record):
    return words(" ".join(filter(None, [record["question"], record.get("note")])))


def guidance(amount, qualifier):
    if qualifier == "approximate":
        return f"The guideline gives about {amount}."
    if qualifier in ("minimum", "maximum"):
        return f"The guideline gives {amount} as a {qualifier}."
    return f"The guideline gives {amount}."


def parameter_guidance(parameter):
    yield guidance(allowed(parameter), parameter.get("qualifier"))
    if parameter.get("qualifier") == "optional":
        yield "The guideline calls this distance optional."


def distance_lines(entry, plan):
    described = set()
    for distance in entry.get("qualified_distances", []):
        key = distance.get("parameter")
        described.add(key)
        unit = distance["unit"]
        value = distance["value"]
        if isinstance(value, list):
            separator = " or " if "options" in plan["parameters"].get(key, {}) else " to "
            amount = separator.join(f"{n} {unit}" for n in value)
        else:
            amount = f"{value} {unit}"
        qualifier = distance["qualifier"]
        field = words(distance["field"].removesuffix("_mm"))
        if distance.get("toward"):
            field += " toward " + distance["toward"]
        if field != "margin":
            yield field.capitalize() + ": " + guidance(amount, qualifier)
        else:
            yield guidance(amount, qualifier)
        if qualifier == "optional":
            yield "The guideline calls this distance optional."
        elif distance.get("notice") and key in plan["parameter_selections"]:
            selected = plan["parameter_selections"][key]
            relation = "above" if qualifier == "minimum" else "below"
            yield (f"The selected {selected} {unit} is {relation} the printed range. "
                   f"The {qualifier} permits it.")
    for output in entry.get("outputs", []):
        for key in sorted(output["parameters"].keys() - described):
            parameter = plan["parameters"][key]
            yield sentence(parameter_name(key, parameter)) + ": " + guidance(allowed(parameter), parameter.get("qualifier"))
    for zero in entry.get("zero_distances", []):
        field = words(zero["field"].removesuffix("_mm"))
        source = "The cited passage gives no distance." if zero["zero"] == "not_stated" else "The guideline states zero."
        yield f"{field.capitalize()} 0 mm. {source}"
    for clip in plan["clip_borders"]:
        if clip["volume"] == entry["name"]:
            text = f"{clip['border'].capitalize()} clip border at the {words(clip['landmark'])}"
            offset = clip.get("offset")
            if offset and "value" in offset:
                text += f", offset {offset['value']} {offset['unit']} toward {offset['toward']}"
            elif offset:
                key = offset["parameter"]
                if key in plan["parameter_selections"]:
                    value = plan["parameter_selections"][key]
                    text += f", offset {value} {plan['parameters'][key]['unit']} toward {offset['toward']}"
            yield text + "."


def display_names(plan):
    names = {}
    for key, entry in {**plan["anatomy"], **plan["organs_at_risk"]}.items():
        roi = entry.get("source", {}).get("roi", key)
        fallback = roi if entry.get("source", {}).get("kind") == "supplied_rtstruct" else words(roi)
        name = entry.get("display_name") or entry.get("label") or entry.get("name") or fallback
        names[key] = name
        names[roi] = name
    return names


def qualified_step(step, names):
    """Keep the qualifier of a distance in words."""
    text = re.sub(r"([\d.]+ mm)( toward [a-z]+)? \((minimum|maximum|approximate|optional)\)",
                  lambda m: QUALIFIERS[m.group(3)] + m.group(1) + (m.group(2) or ""), step)
    text = re.sub(r" \(not stated\)", "", text)
    return re.sub(r"\w+", lambda m: names.get(m[0], m[0]), text)


def executed(entry, plan, names):
    for output in entry.get("outputs", [entry]):
        prefix = ""
        if output.get("alternative_of"):
            yield f"{output['name']} is an alternative for {output['alternative_of']}."
            prefix = output["name"] + ": "
        parameters = output.get("parameters", {})
        recorded = [step["rule_refs"] for step in output.get("steps", [])]
        for index, step in enumerate(output.get("executed_steps", [])):
            if output is entry and step.startswith("Copy "):
                yield f"Copy {entry['name']} from the {origin(entry)}."
                continue
            refs = recorded[index] if index < len(recorded) else []
            match = re.fullmatch(
                r"Expand (.+), margin ([\d.]+ mm)(?: \((minimum|maximum|approximate|optional)\))?\.", step)
            if match:
                source, amount, qualifier = match.groups()
                source = re.sub(r"\w+", lambda m: names.get(m[0], m[0]), source)
                # Only use the selected units when this expansion is the
                # parameter's own margin, never an inherited selection.
                if len(parameters) == 1 and len(output["executed_steps"]) == 1 and any(
                        d.get("parameter") in parameters and d["field"] == "margin_mm"
                        for d in entry.get("qualified_distances", [])):
                    key, value = next(iter(parameters.items()))
                    amount = f"{value} {plan['parameters'][key]['unit']}"
                    yield cited(prefix + f"{source}: Expanded by {amount}.", refs)
                    continue
                direction = " in all directions" if "isotropic expansion" in (entry.get("role") or "").lower() else ""
                if qualifier == "optional":
                    sentence = f"Expanded {source} by {amount}{direction}, optionally."
                else:
                    sentence = f"Expanded {source} by {QUALIFIERS.get(qualifier, '')}{amount}{direction}."
                yield cited(prefix + sentence, refs)
                continue
            # Only a step with a distance shows its references.
            yield cited(prefix + qualified_step(step, names), refs if " mm" in step else [])
        for key, value in parameters.items():
            parameter = plan["parameters"][key]
            refs = parameter.get("rule_refs", [])
            amount = f"{value} {parameter['unit']}"
            _, around, operand = (parameter.get("clauses") or [""])[0].partition(" around ")
            if around:
                yield cited(prefix + f"Used a margin of {amount} around {operand}.", refs)
            elif not output.get("executed_steps") or len(parameters) > 1 or prefix:
                yield cited(prefix + f"Used {amount} for the {parameter_name(key, parameter)}.", refs)


def warning_lines(warning):
    detail = warning["detail"]
    context = ", ".join(detail[k] for k in ("topic", "source_id") if detail.get(k))
    yield (context + ": " if context else "") + warning["message"]
    for correction in detail.get("corrections", []):
        yield correction["citation"]
        date = correction.get("reviewed_on")
        if correction["reviewed"]:
            yield f"Reviewed on {date}." if date else "Reviewed."
        else:
            yield "Not reviewed."
        if correction.get("review_note"):
            yield correction["review_note"]
    for field, title in (("superseded_by", "Replaced by"), ("current_replacements", "Current replacements"),
                         ("ids", "Records"), ("strategies", "Searches"), ("urls", "Pages"),
                         ("parts", "Structures")):
        if detail.get(field):
            yield title + ": " + ", ".join(detail[field]) + "."
    if detail.get("attention"):
        yield words(detail["attention"]).capitalize() + "."
    for source in detail.get("newer_sources", []):
        title = source.get("title") or source["id"]
        yield f"{title} ({source['year']})." if source["year"] is not None else title


def summary(plan, limits):
    lines = ["# " + plan["title"], "", "Research draft. Every structure needs review by a radiation oncologist.", ""]
    items = {}

    def item(text, context=""):
        number = str(len(items) + 1)
        items[number] = f"{context}: {text}" if context else text
        markdown = re.sub(r"<(?=[A-Za-z/!])", "&lt;", text)
        lines.append(f"- [{number}] {markdown}")

    def heading(title):
        lines.extend(["", "## " + title, ""])

    def group(title, texts, context):
        if texts:
            lines.extend(["", title + ":", ""])
            for text in texts:
                item(text, context)

    for source in [plan["source"], *plan["additional_sources"]]:
        year = f" ({source['year']})" if source["year"] is not None else ""
        item(f"Guideline document {source.get('title') or source['id']}{year}.")
    for topic in [plan["currency"], *plan["additional_topics"]]:
        if topic["last_checked"]:
            item(f"The topic {topic['id']} was last checked on {topic['last_checked']}.")
        else:
            item("Topic not yet checked for new guidelines.", topic["id"])
    record = plan["evidence_verification"]
    if record["status"] == "verified":
        item(f"Quotations verified on {record['date']}." if record.get("date")
             else "Quotations checked, date not recorded.")
    else:
        item({"absent": "Quotations not verified.", "stale": "Verification is out of date.",
              "foreign": "Verification belongs to another file.",
              "invalid": "The verification record is invalid."}.get(
                  record["status"], "Verification status unknown.")
             + (f' {record["warning"]}' if record.get("warning") else ""))
    if record.get("notice"):
        item(record["notice"])
    for name in plan.get("exclusivity_unproven", []):
        item(f"{name}: more than one rule could apply to some answers; check which one the clinician means.")
    if plan.get("clinical_decision"):
        item(plan["clinical_decision"])
    for protocol in plan.get("organ_protocols", []):
        title = protocol.get("title") or words(protocol["topic"])
        item(f"Organs at risk for this region: {title}.")
    lines.extend(["", limits])
    if plan["encoder_notes"]:
        heading("Notes on this protocol")
        item(plan["encoder_notes"].replace("unknown_facts", "Open questions").replace(
            "unanswered_not_needed", "These questions cannot change the plan"))
    if plan.get("answered_questions"):
        heading("Answers given")
        for row in plan["answered_questions"]:
            item(words(row["question"]) + " " + label(row["answer"], row).rstrip(".") + ".")

    names = display_names(plan)
    conflicts = plan.get("source_conflicts", {})
    questions = {**plan["unknown_facts"], **plan["unanswered_not_needed"], **conflicts}
    structures = [*plan["volumes"], *plan["organs_at_risk"].values()]
    for entry in structures:
        name = entry["name"]
        role = "Organ at risk" if entry.get("role") in (None, "organ_at_risk") else entry["role"]
        heading(f"{name} ({role})")
        notice, buildable = declared(entry, plan, names)
        item(notice or status(entry, plan.get("parameters")), f"{name} ({role})")
        for text in dict.fromkeys(citation([ref]) for ref in entry.get("restriction_refs", [])):
            item(text, name)
        if name in plan.get("enumeration", {}).get("limit_reached", []):
            item("Too many open questions to check every combination. Answer more questions to decide this structure.", name)
        if "part_of_target" in entry:
            target = entry["part_of_target"]
            companions = [f"{c['name']} ({COMPANIONS.get(c['status'], words(c['status']))})"
                          for c in target["companions"]]
            listed = ", ".join(companions[:-1]) + " and " + companions[-1] if len(companions) > 1 else \
                (companions[0] if companions else "")
            item(f"Part of {target['name']}" + (f", with {listed}" if listed else "") + ".", name)
        for target in entry.get("incomplete_targets", []):
            item(f"Depends on the incomplete target {target}.", name)
        for operand in entry.get("dropped_operands", []):
            # A dropped intermediate has only a step id, not a display name.
            if operand in names or any(v["name"] == operand for v in structures):
                item(f"Input omitted: {names.get(operand, operand)}.", name)
            else:
                item("An intermediate result was omitted.", name)
        state = entry["status"]
        if state in ("excluded", "no_applicable_rule"):
            condition = entry.get("condition", entry.get("include_when"))
            if condition and evaluate(condition, plan["facts"])[0] is False:
                for key in dict.fromkeys(deciding(condition, plan["facts"])):
                    if key in conflicts and key in plan["facts"]:
                        record = conflicts[key]
                        value = plan["facts"][key]
                        if value in record["readings"]:
                            item("Because: " + question(record) + " " + label(value, record["readings"][value]), name)
            continue
        for key in entry["unknown_facts"]:
            item("Answer first: " + question(questions[key]), name)
        pending_guidance = set()
        for key in entry.get("unresolved_parameters", []):
            parameter = plan["parameters"][key]
            item(f"Choose the {parameter_name(key, parameter)}.", name)
            for line in parameter_guidance(parameter):
                item(line, name)
                pending_guidance.add(line)
        if entry.get("blocked_by"):
            item("Construction depends on " + ", ".join(entry["blocked_by"]) + ".", name)
        if entry.get("definition"):
            item(entry["definition"], name)
        if "definition_note" in entry and (state == "included" or entry["definition_match"] != "unavailable"):
            if (entry["definition_match"] == "approximation" and entry.get("rules_not_executed")
                    and state == "included" and buildable):
                item(f"The {' or '.join(origins(entry))} approximates this organ.", name)
            item(entry["definition_note"], name)
        for key, data in entry.get("inputs_used", {}).items():
            item(f"{names[key]}: {data['definition_note']}", name)
        if state == "included" and buildable:
            group("Executed", list(executed(entry, plan, names)), name)
        distances = dict.fromkeys(distance_lines(entry, plan))
        for line in pending_guidance:
            distances.pop(line, None)
        group("Guideline distances", distances, name)
        common = state == "unresolved"
        rules = entry.get("common_manual_rules" if common else "rules_not_executed", [])
        shared = {}
        for rule in rules:
            shared.setdefault(rule["reason"], []).extend(rule.get("rule_refs", []))
        if state == "included":
            for evidence in plan["manual_evidence"]:
                if evidence["volume"] == name:
                    shared.setdefault(" ".join([evidence["note"], *evidence.get("what_to_check", [])]), [])
        instructions = [cited(reason, refs) for reason, refs in shared.items()]
        advice = [cited(sentence, rule.get("rule_refs", []))
                  for rule in entry.get("advice", [])
                  for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", rule["text"])]
        if common and (instructions or advice):
            lines.extend(["", "Holds under every answer:", ""])
        group("Instructions" if common else "Manual work", list(dict.fromkeys(instructions)), name)
        group("Advice from the guideline", advice, name)

    for field, title in [("unknown_facts", "Open questions"),
                         ("unanswered_not_needed", "These questions cannot change the plan")]:
        if plan[field]:
            heading(title)
            for key, record in plan[field].items():
                waiting = [v["name"] for v in structures if key in v["unknown_facts"]]
                suffix = " Awaiting this answer: " + ", ".join(waiting) + "." if waiting else ""
                item(question(record) + suffix)
    if conflicts:
        heading("Conflicts between passages")
        for record in conflicts.values():
            prompt = record["question"]
            item(question(record))
            for reading, data in record["readings"].items():
                item(cited(label(reading, data), data["rule_refs"]), prompt)
            value = record["value"]
            choice = label(value, record["readings"][value]) if value != "unknown" else "not chosen"
            item(f"Reading: {choice.rstrip('.')}.", prompt)
    if plan["parameter_selections"]:
        heading("Selected values")
        for key, value in plan["parameter_selections"].items():
            parameter = plan["parameters"][key]
            item(f"{sentence(parameter_name(key, parameter))}: {value} {parameter['unit']}.")
            for line in parameter_guidance(parameter):
                item(line, parameter_name(key, parameter))
    if plan["visual_references"]:
        heading("Figures to consult")
        for key in plan["visual_references"]:
            data = plan["anatomy"].get(key, {})
            item(f"{names.get(key, words(key))}: {data.get('definition_note', '')}".rstrip(": "))
    if plan["declarations"]:
        heading("Input declarations")
        for key, declaration in plan["declarations"].items():
            item(f"{names.get(key, words(key))}: {words(declaration['status'])}. {declaration['basis']}")
    notices = {w["detail"]["target"]: w["message"] for w in plan["warnings"] if "target" in w["detail"]}
    for target, message in notices.items():
        heading(target)
        item(message)
    warnings = [w for w in plan["warnings"] if "target" not in w["detail"]]
    if warnings:
        heading("Warnings")
        for warning in warnings:
            for message in warning_lines(warning):
                item(message)
    return lines, items
