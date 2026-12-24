"""Tool contracts and validation against the portal's protocol catalog."""
import re

from jsonschema import Draft202012Validator

TEXT = {"type": "string", "pattern": r"\S"}
ID = {"type": "string", "pattern": r"^[A-Za-z0-9-]+(?![\s\S])"}
PROTOCOL = {"type": "string", "pattern": r"^[a-z0-9]+(-[a-z0-9]+)*(?![\s\S])"}
JOB = dict(job_id=ID)
BUILD = dict(**JOB, build_id=ID)
NAMES = {"type": "array", "minItems": 1, "uniqueItems": True, "items": TEXT}
KEY = {"pattern": r"^(?=.*\S)[^\r\n]+(?![\s\S])"}
CASE = dict(**JOB, protocol_id=PROTOCOL,
            answers=dict(type="object", propertyNames=KEY, additionalProperties={
                "oneOf": [TEXT, {"type": "boolean"}, dict(NAMES, minItems=0)]}),
            selected_values=dict(type="object", propertyNames=KEY, additionalProperties={"type": "number"}))
DRAFT = " Research draft for review by a radiation oncologist."
PASS = (" Pass only what the clinician stated. Leave a question unanswered rather than guess."
        " Never choose a rule, answer, parameter value or contour.")


class Refusal(Exception):
    def __init__(self, sentence, **fields):
        self.data = dict(error=sentence, **fields)


def definitions(paths, submit):
    tools = {}

    def add(name, description, properties, optional=()):
        name = "rtseg_" + name
        schema = dict(type="object", properties=properties, additionalProperties=False,
                      required=[k for k in properties if k not in optional])
        tools[name] = dict(name=name, description=description, inputSchema=schema)

    add("health", "Check portal and worker health.", {})
    add("models", "List segmentation models." + DRAFT + PASS,
        dict(query=TEXT, modality=TEXT), ("query", "modality"))
    add("job_status", "Show the status of one segmentation job." + DRAFT, JOB)
    add("protocols", "List protocols with currency and evidence verification." + DRAFT + PASS, {})
    add("target_sources", "Check contour availability for each protocol on a job." + DRAFT + PASS, JOB)
    add("protocol_questions", "Show questions, allowed values, parameters and contour inputs." + DRAFT + PASS,
        dict(protocol_id=PROTOCOL))
    add("plan_targets", "Preview the plan and receive a session token." + DRAFT + PASS, CASE)
    add("plan_structure", "Read one complete volume or organ by name without starting a build."
        + DRAFT + PASS, dict(**CASE, structure_name=TEXT))
    build = dict(**CASE, plan_token=TEXT, confirmed_by={
        "type": "string", "maxLength": 200,
        "pattern": r"\S", "not": {"pattern": r"[\x00-\x1f\x7f-\x9f\u2028\u2029]"}
    })
    if paths:
        build["rtstruct_path"] = TEXT
    add("build_targets", "Start a build only after the named clinician read and approved the plan."
        + DRAFT + PASS, build, ("rtstruct_path",))
    add("build_status", "Show a build, counts, structure marks and reasons." + DRAFT,
        dict(**BUILD, structure_name=TEXT), ("structure_name",))
    add("builds", "List builds and counts for a job." + DRAFT, JOB)
    if paths:
        add("download_targets", "Download and verify a target ZIP without overwriting." + DRAFT,
            dict(**BUILD, path=TEXT))
        add("verify_targets", "Verify a local target ZIP against its manifest." + DRAFT, dict(path=TEXT))
        if submit:
            add("submit_series", "Upload a DICOM directory and submit matching series to the named models."
                + DRAFT + PASS, dict(path=TEXT, models=NAMES))
    return tools


def validate(schema, args):
    failure = next(Draft202012Validator(schema).iter_errors(args), None)
    if failure:
        # Never echo arbitrary rejected text, paths or nested values.
        path = list(failure.path)
        if len(path) >= 2 and isinstance(path[1], str) and re.fullmatch(r"[A-Za-z0-9_.-]+", path[1]):
            if path[0] == "answers":
                raise Refusal("Invalid answer type.", question=path[1],
                              allowed=["boolean", "string", "array of distinct strings"])
            if path[0] == "selected_values":
                raise Refusal("Invalid parameter type.", parameter=path[1], allowed=["number"])
        raise Refusal("Invalid tool arguments.")


def validate_case(entry, args):
    facts = {q["key"]: q for q in entry["facts"]}
    for key, value in args["answers"].items():
        if key not in facts:
            raise Refusal("Unknown question.", allowed=list(facts))
        if value == "unknown":
            continue
        q = facts[key]
        kind = q["type"]
        allowed = [True, False] if kind == "boolean" else q["values"]
        valid = ((kind == "boolean" and type(value) is bool)
                 or (kind == "enum" and isinstance(value, str) and value in allowed)
                 or (kind == "enum_set" and isinstance(value, list) and all(v in allowed for v in value)))
        if not valid:
            raise Refusal("Invalid answer.", question=key, type=kind, allowed=allowed, unknown="unknown")
    parameters = {p["name"]: p for p in entry["parameters"]}
    for key, value in args["selected_values"].items():
        if key not in parameters:
            raise Refusal("Unknown parameter.", allowed=list(parameters))
        p = parameters[key]
        if "range" in p:
            low = 0 if p.get("qualifier") == "maximum" else max(0, p["range"]["min"])
            high = None if p.get("qualifier") == "minimum" else p["range"]["max"]
            if value < low or (high is not None and value > high):
                raise Refusal("Invalid parameter value.", parameter=key, allowed=dict(min=low, max=high))
        elif value not in p["options"]:
            raise Refusal("Invalid parameter value.", parameter=key, allowed=p["options"])
