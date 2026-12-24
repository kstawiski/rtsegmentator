"""Validate one indexed protocol and compile its engine-compatible fields."""
from graphlib import TopologicalSorter, CycleError
from math import prod
from functools import lru_cache
from pathlib import Path
import re

from target_engine.spec import validate_spec
from . import index
from .conditions import check_value, conflict_witness, deciding_refs, leaves, prove_exclusive, validate_condition, witness
from .protocol_schema import STRUCTURE_NAME_LIMIT, check_schema, read_json
from .watch import DATA
from .protocol_verification import recorded_rows, verification
from .protocol_evidence import OPPOSITE, check_rules, check_step, citation_set, millimetres, references
from .quotations import fingerprints


def engine_refs(refs):
    return list({tuple(sorted(r.items())): r for r in refs}.values())


def index_entry(records, key):
    index = {}
    for record in records:
        if record["id"] in index:
            raise ValueError(f"duplicate index id {record['id']}")
        index[record["id"]] = record
    if key not in index:
        raise ValueError(f"unknown index id {key}")
    return index[key]


def inputs(protocol):
    mappings = {**protocol["anatomy"], **protocol["organs_at_risk"]}
    return {key: {k: entry[k] for k in ("source", "required", "alternatives") if k in entry}
            for key, entry in sorted(mappings.items()) if entry["definition_match"] != "unavailable"}


def engine_omissions(entries):
    return [{k: r[k] for k in ("reason", "rule_refs", "organ", "volume", "anatomy") if k in r} for r in entries]


def organs(protocol, decisions=None, facts=None):
    result = []
    reserved = set(inputs(protocol)) | {v["name"] for v in protocol["volumes"]}
    reserved.update(o["name"] for o in protocol["organs_at_risk"].values())
    step_id = "copy"
    while step_id in reserved:
        step_id += "_"
    for key, entry in sorted(protocol["organs_at_risk"].items()):
        if decisions is not None and decisions[key]["status"] != "included":
            continue
        if entry["definition_match"] == "unavailable":
            continue
        annotations = dict(protocol_id=protocol["id"])
        if entry["definition_match"] == "approximation" or entry.get("rules_not_executed"):
            annotations.update(constructibility="partial",
                               rules_not_executed=engine_omissions(entry.get("rules_not_executed", [])))
        refs = list(references({k: v for k, v in entry.items() if k != "include_when"}))
        if "include_when" in entry:
            refs.extend(deciding_refs(entry["include_when"], facts or {}))
        result.append(dict(name=entry["name"], role="organ_at_risk", dicom_type="ORGAN",
                           rule_refs=engine_refs(refs),
                           annotations=annotations,
                           steps=[dict(id=step_id, op="union", inputs=[key])]))
    return result


def parameter_names(volume):
    return {value["parameter"] for step in volume["steps"] for key, value in step.items()
            if (key.endswith("_mm") or key == "offset") and "parameter" in value}


def structure(volume, name, values, dependencies, refs, parameters):
    steps = []
    for original in volume["steps"]:
        step = {k: v for k, v in original.items() if k not in ("rule_refs", "border_clause", "side_clause", "evidence_check")}
        offset = step.pop("offset", None)
        if "border" in step:
            step["direction"] = OPPOSITE[step.pop("border")]
            if offset:
                step["offset_mm"] = offset
        for key, value in step.items():
            if not key.endswith("_mm"):
                continue
            if "parameter" in value:
                param = value["parameter"]
                step[key] = millimetres(values[param], parameters[param]["unit"])
            elif "zero" in value:
                step[key] = 0
            else:
                step[key] = millimetres(value["value"], value["unit"])
        if offset and offset["toward"] != step["direction"]:
            step["offset_mm"] *= -1
        step["inputs"] = [dependencies.get(k, k) for k in step["inputs"]]
        steps.append(step)
    return dict(name=name, role=volume["role"], dicom_type=volume["dicom_type"],
                steps=steps, rule_refs=engine_refs(refs))


def specification(protocol, structures):
    return dict(schema="rtsegmentator.target-spec", schema_version="1.0",
                inputs=inputs(protocol), structures=structures)


def validate_protocol(protocol, sources=None, topics=None, vocabulary=None, rules_dir=None, *, protocol_path=None, today=None, renew=False):
    """Check a protocol against an index and vocabulary. Return execution order, notes and manual evidence."""
    sources = read_json(DATA / "sources.json") if sources is None else sources
    topics = read_json(DATA / "topics.json") if topics is None else topics
    vocabulary = read_json(DATA / "facts.json") if vocabulary is None else vocabulary
    index._check(topics, index._schema("topics"), "topics")
    return validate_structure(protocol, sources, topics, vocabulary, rules_dir, protocol_path=protocol_path, today=today, renew=renew)


def _validate_alternatives(order, volumes, protocol, reserved):
    # Carry compatible branch selections through diamonds. A shared ancestor
    # contributes one variant and each option parameter counts only once.
    choices = {}
    for name in order:
        volume = volumes[name]
        choices[name] = []
        for branch in volume.get("variants", [volume]):
            ids = {name: branch["id"]} if "variants" in volume else {}
            options = {k for k in parameter_names(branch) if "options" in protocol["parameters"][k]}
            paths = [(ids, options)]
            for dep in sorted({k for step in branch["steps"] for k in step["inputs"] if k in choices}):
                paths = [(a | b, x | y) for a, x in paths for b, y in choices[dep]
                         if all(a[k] == b[k] for k in a.keys() & b.keys())]
            choices[name].extend(paths)
        count = max((prod(len(protocol["parameters"][k]["options"]) for k in opts)
                     for _, opts in choices[name] if opts), default=0)
        if not count:
            # A branch without inherited or local options cannot affect any suffix.
            choices[name] = [({}, set())]
            continue
        if len(f"{name}_a{count}") > STRUCTURE_NAME_LIMIT:
            raise ValueError(f"{name}: alternative name exceeds {STRUCTURE_NAME_LIMIT} characters")
        for key in reserved:
            suffix = re.fullmatch(re.escape(name) + r"_a([1-9][0-9]*)", key)
            if suffix and len(key) <= STRUCTURE_NAME_LIMIT and int(suffix[1]) <= count:
                raise ValueError(f"alternative name collision: {key}")


def _documented_anatomy(name, entry, mappings):
    documented = set()
    for rule in entry.get("rules_not_executed", []):
        keys = rule.get("anatomy", [])
        if isinstance(keys, str):
            keys = [keys]
        for key in keys:
            if key not in mappings:
                raise ValueError(f"{name}: unknown anatomy {key}")
            documented.add(key)
    return documented


def _condition_signature(condition):
    """Comparing predicates must ignore citations and order of terms."""
    for op in ("any", "all"):
        if op in condition:
            return op, frozenset(map(_condition_signature, condition[op]))
    if "not" in condition:
        return "not", _condition_signature(condition["not"])
    return next(leaves(condition), ("always", True))


def _definition(fact):
    return {"scope": "shared", "kind": "clinical", **fact}


@lru_cache(maxsize=1)
def _catalog():
    return read_json(Path(__file__).resolve().parents[1] / "catalog" / "structures.json")


def _check_sources(protocol):
    for key, item in inputs(protocol).items():
        for source in (item["source"], *item.get("alternatives", [])):
            if source["kind"] == "model":
                task, roi = source["task"], source["roi"]
                if roi not in _catalog().get(task, {}).get("names", []):
                    raise ValueError(f"{key}: unknown model task or structure {task}/{roi}")


def _check_groups(volumes):
    groups = {}
    for name, volume in volumes.items():
        if "part_of_target" in volume:
            groups.setdefault(volume["part_of_target"]["name"], set()).add(name)
    for members in groups.values():
        for name in sorted(members):
            peers = volumes[name]["part_of_target"]["with"]
            if set(peers) != members - {name}:
                raise ValueError(f"{name}: inconsistent part_of_target members")


def validate_structure(protocol, sources, topics, vocabulary=None, rules_dir=None, *, protocol_path=None, today=None, renew=False):
    """Check embedded definitions and the graph, optionally against an external vocabulary."""
    check_schema(protocol, "guideline-protocol")
    directory = Path(protocol_path).parent if protocol_path else DATA / "protocols"
    seen_ids = {protocol["id"]}
    organ_protocol_titles = {}
    for link in protocol.get("organ_protocols", []):
        key = link["id"]
        if not re.fullmatch("[a-z0-9]+(-[a-z0-9]+)*", key) or key in seen_ids:
            raise ValueError(f"invalid organ protocol {key}")
        seen_ids.add(key)
        path = directory / (key + ".json")
        if not path.is_file():
            path = DATA / "protocols" / (key + ".json")
        if not path.is_file():
            raise ValueError(f"unknown organ protocol {key}")
        target = read_json(path)
        if target["id"] != key or target["topic"] != link["topic"]:
            raise ValueError(f"organ protocol mismatch for {key}")
        organ_protocol_titles[key] = target["title"]
    index._check(sources, index._schema("sources"), "sources")
    source = index_entry(sources, protocol["source_id"])
    index_entry(topics, protocol["topic"])
    if protocol["topic"] not in source["topics"] or source["status"] not in ("current", "superseded"):
        raise ValueError("source must be current or superseded for this topic")
    if protocol["source_id"] in protocol.get("additional_sources", []):
        raise ValueError("duplicate protocol source")
    for sid in [protocol["source_id"], *protocol.get("additional_sources", [])]:
        record = index_entry(sources, sid)
        if record["status"] not in ("current", "superseded"):
            raise ValueError(f"{sid}: source must be current or superseded")
        for topic in record["topics"]:
            index_entry(topics, topic)
    manifest = check_rules(protocol, rules_dir)
    readings_used = set()

    def condition_facts(condition):
        used = validate_condition(condition, protocol["facts"])
        readings_used.update((key, value) for op, key, value in leaves(condition) if op == "equals")
        return used

    for name, fact in protocol["facts"].items():
        if fact.get("labels", {}).keys() - set(fact.get("values", [])):
            raise ValueError(f"{name}: label for unknown value")
        definition = _definition({k: v for k, v in fact.items() if k not in ("rule_refs", "readings", "labels", "note")})
        if definition["kind"] == "source_conflict":
            if set(fact["values"]) != fact["readings"].keys():
                raise ValueError(f"{name}: readings must match conflict values")
            cited = {ref["source_id"] for ref in references(fact["readings"])}
            if len(cited) != 1:
                raise ValueError(f"{name}: conflict readings must cite one document")
            sets = {citation_set(reading) for reading in fact["readings"].values()}
            if len(sets) != len(fact["values"]):
                raise ValueError(f"{name}: conflict readings need distinct citation sets")
        if "unknown" in definition.get("values", []):
            raise ValueError(f"{name}: unknown is reserved")
        if vocabulary is None:
            continue
        if definition["scope"] == "protocol":
            if name in vocabulary:
                raise ValueError(f"{name}: local fact shadows shared vocabulary")
        elif not isinstance(vocabulary.get(name), dict) or definition != _definition(vocabulary[name]):
            raise ValueError(f"{name}: unknown fact or mismatch with vocabulary")

    entries = []
    for key, entry in sorted(protocol["organs_at_risk"].items()):
        entries.append(dict(key=key, name=entry["name"], definition_match=entry["definition_match"],
                            definition_note=entry.get("definition_note", "—"),
                            task=entry.get("source", {}).get("task", "—"),
                            label=entry.get("source", {}).get("roi", "—"),
                            rule_refs=engine_refs(references(entry))))
    report = dict(organ_entries=entries, review_sheet=[], conflict_witnesses={}, notes=[],
                  manual_evidence=[], qualified_distances=[], zero_distances=[], clip_borders=[])
    withheld = bool(fingerprints(protocol))
    recorded = recorded_rows(protocol, protocol_path) if withheld else {}
    examples = {}
    for name, param in protocol["parameters"].items():
        if not param.get("label"):
            raise ValueError(f"{name}: parameter label is required")
        if "range" in param:
            bounds = param["range"]
            if bounds["min"] > bounds["max"]:
                raise ValueError(f"{name}: reversed range")
            values = [bounds["min"], bounds["max"]]
        else:
            values = param["options"]
            if 0 in values and "qualifier" in param:
                raise ValueError(f"{name}: a zero option cannot have a qualifier")
        # Testing the lowest distance catches negative margins at any option.
        examples[name] = min(values)

    if protocol["anatomy"].keys() & protocol["organs_at_risk"].keys():
        raise ValueError("duplicate input name")
    mappings = {**protocol["anatomy"], **protocol["organs_at_risk"]}
    _check_sources(protocol)
    unavailable = mappings.keys() - inputs(protocol).keys()
    documented = unavailable & protocol["organs_at_risk"].keys()
    checklist = organs(protocol)
    if checklist:
        validate_spec(specification(protocol, checklist))
    organ_names = {s["name"] for s in protocol["organs_at_risk"].values()}
    if len(organ_names) != len(protocol["organs_at_risk"]) or organ_names & inputs(protocol).keys():
        raise ValueError("duplicate organ name")
    if organ_names & unavailable:
        raise ValueError("organ name shadows unavailable anatomy")
    for key, entry in protocol["organs_at_risk"].items():
        # An organ drawn by hand must say how to draw it.
        if entry["definition_match"] == "unavailable" and not entry.get("rules_not_executed"):
            raise ValueError(f"organ {key} for manual drawing has no drawing instructions")
    volumes = {v["name"]: v for v in protocol["volumes"]}
    if len(volumes) != len(protocol["volumes"]) or volumes.keys() & (
            protocol["anatomy"].keys() | protocol["organs_at_risk"].keys() | organ_names):
        raise ValueError("duplicate structure name")
    _check_groups(volumes)
    reserved = mappings.keys() | volumes.keys() | organ_names
    graph = TopologicalSorter()
    facts, parameters = set(), set()
    for entry in protocol["organs_at_risk"].values():
        documented.update(_documented_anatomy(entry["name"], entry, mappings))
        if "include_when" in entry:
            facts.update(condition_facts(entry["include_when"]))
    for name, volume in volumes.items():
        facts.update(condition_facts(volume["include_when"]))
        if "variants" in volume:
            documented.update(_documented_anatomy(name, volume, mappings))
        ids = set()
        for branch in volume.get("variants", [volume]):
            if "when" in branch:
                if branch["id"] in ids:
                    raise ValueError(f"{name}: duplicate variant {branch['id']}")
                ids.add(branch["id"])
                facts.update(condition_facts(branch["when"]))
            kind = branch["constructibility"]
            if (kind == "none") != (not branch["steps"]):
                raise ValueError(f"{name}: only none must have no steps")
            unfinished = branch["rules_not_executed"] or volume.get("rules_not_executed")
            if (kind == "full") == bool(unfinished):
                raise ValueError(f"{name}: inconsistent rules_not_executed")
            parameters.update(parameter_names(branch))
            if parameters - examples.keys():
                raise ValueError(f"{name}: unknown parameters {sorted(parameters - examples.keys())}")
            operands = {key for step in branch["steps"] for key in step["inputs"]}
            documented.update(_documented_anatomy(name, branch, mappings))
            documented.update(operands & mappings.keys())
            if operands & unavailable:
                raise ValueError(f"{name}: unavailable anatomy {sorted(operands & unavailable)}")
            if kind == "full" and any(mappings[k]["definition_match"] == "approximation"
                                      for k in operands & mappings.keys()):
                raise ValueError(f"{name}: cannot be full with an approximation")
            dependencies = operands & volumes.keys()
            graph.add(name, *sorted(dependencies))
            if operands & organ_names:
                raise ValueError(f"{name}: use the organ input key for {sorted(operands & organ_names)}")
            for step in branch["steps"]:
                if step["id"] in volumes or step["id"] in organ_names | unavailable:
                    raise ValueError(f"{name}: step id shadows structure {step['id']}")
                reserved.add(step["id"])
                check_step(step, protocol["parameters"], name, branch.get("id"), report, recorded)
            if kind != "none":
                item = structure({**volume, "steps": branch["steps"]}, name, examples, {},
                                 branch["rule_refs"], protocol["parameters"])
                # Validate each branch independently. Prerequisites are opaque masks here,
                # including manual volumes which will block execution at resolution.
                example = specification(protocol, [item])
                for dep in dependencies - {name}:
                    example["inputs"][dep] = dict(required=True, source=dict(kind="supplied_rtstruct", roi=dep))
                validate_spec(example)
        if "variants" in volume:
            seen = set()
            for variant in volume["variants"]:
                condition = variant["when"]
                signature = _condition_signature(condition)
                if signature in seen:
                    raise ValueError(f"{name}: multiple true variants with identical conditions")
                seen.add(signature)
                if witness([volume["include_when"], condition], protocol["facts"]) is None:
                    raise ValueError(f"{name}: unreachable variant {variant['id']}")
        if "variants" in volume and not prove_exclusive(volume, protocol["facts"], report["notes"]):
            if volume.get("exclusivity") != "checked_at_run_time":
                raise ValueError(f"{name}: over 4096 assignments, declare exclusivity checked_at_run_time")
            report["notes"].append(dict(code="variants_exclusivity_unproven", volume=name))
    if unavailable - documented:
        raise ValueError(f"unavailable anatomy missing from rules_not_executed: {sorted(unavailable - documented)}")
    for key, fact in protocol["facts"].items():
        for value in fact.get("readings", {}):
            if (key, value) not in readings_used:
                raise ValueError(f"{key}: unused conflict reading {value}")
        if fact.get("kind") == "source_conflict":
            report["conflict_witnesses"][key] = conflict_witness(protocol, key)
    for label, used in (("facts", facts), ("parameters", parameters)):
        unused = protocol[label].keys() - used
        if unused:
            raise ValueError(f"unused {label}: {sorted(unused)}")
    try:
        order = list(graph.static_order())
    except CycleError as exc:
        raise ValueError(f"volume dependency cycle: {exc.args[1]}") from exc
    unused = protocol["anatomy"].keys() - documented
    if unused:
        raise ValueError(f"unused anatomy: {sorted(unused)}")
    _validate_alternatives(order, volumes, protocol, reserved)
    status = verification(protocol, protocol_path, manifest, today, report=report, renew=renew)
    if withheld:
        checked = f" checked on {status['date']}" if status["status"] == "verified" else ""
        status["notice"] = f"The quotations{checked} are not stored on this server."
    catalog = dict(id=protocol["id"], topic=protocol["topic"], facts=protocol["facts"],
                   organ_protocols=protocol.get("organ_protocols", []))
    return dict(report, order=order, evidence_verification=status, catalog=catalog,
                organ_protocol_titles=organ_protocol_titles)


def validate_facts(protocol, facts):
    check_schema(facts, "clinical-facts")
    if facts.get("protocol_id", protocol["id"]) != protocol["id"] or (
            facts.get("topic", protocol["topic"]) != protocol["topic"]):
        raise ValueError("facts do not match protocol or topic")
    if facts.get("basis", {}).keys() - facts["facts"].keys():
        raise ValueError("basis without a fact")
    if facts.get("declarations", {}).keys() - inputs(protocol).keys():
        raise ValueError("declaration for unknown input")
    for name, value in facts["facts"].items():
        if name not in protocol["facts"]:
            raise ValueError(f"unknown fact {name}")
        if value != "unknown":
            check_value(name, protocol["facts"][name], value)
    for name, value in facts.get("parameter_selections", {}).items():
        if name not in protocol["parameters"]:
            raise ValueError(f"unknown parameter {name}")
        param = protocol["parameters"][name]
        if "range" in param:
            valid = (value >= 0 and (param.get("qualifier") == "maximum" or value >= param["range"]["min"])
                     and (param.get("qualifier") == "minimum" or value <= param["range"]["max"]))
        else:
            valid = value in param["options"]
        if not valid:
            raise ValueError(f"{name}: selection outside documented values")
