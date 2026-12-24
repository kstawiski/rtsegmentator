"""Session-local adapter over RTsegClient. No clinical decisions are made here."""
from contextlib import nullcontext
import hashlib
import json
import re
from zipfile import BadZipFile

import rtseg_client as portal
from .catalog import Refusal, definitions, validate, validate_case
from .compact import build_structure, compact_plan, models, outcome, protocol_summary
from .files import Files, verification
from .results import REVIEW, bounded

PREVIEW = "Preview the plan with these answers first."
INVALID = "The portal returned an invalid response."
CONNECTION = "The portal could not be reached."
# Fixed sentences of the portal that say what to do. Any other text may hold a path or a name.
SENTENCES = ("Job not found", "Data not found or expired", "Build not found",
             "Targets require a completed segmentation job",
             "The contours of this job are still being read. Try again in a minute.",
             "The plan changed after the preview. Preview it again.",
             "The selected distance is larger than the image.", "Target queue full",
             "All build slots are active", "Build is not complete")
FIELDS = dict(kind=r"[a-z_]+", task=r"[a-z0-9_]+", reason=r"[a-z]+(_[a-z0-9]+)+", roi=r"[\w .+-]{1,64}")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def token(job, facts, digest):
    return hashlib.sha256(canonical([job, facts, digest])).hexdigest()


def portal_error(exc):
    if exc.status is None:
        return dict(error=CONNECTION if exc.payload is None else "The portal operation failed.")
    if 400 <= exc.status < 500:
        detail = exc.payload.get("detail") if isinstance(exc.payload, dict) else None
        if detail in SENTENCES:
            return dict(error=detail)
        fields = detail if isinstance(detail, dict) else dict(reason=detail)
        return dict(error="The portal rejected the request.",
                    **{key: fields[key] for key, pattern in FIELDS.items()
                       if isinstance(fields.get(key), str) and re.fullmatch(pattern, fields[key])})
    if 500 <= exc.status < 600:
        return dict(error="The portal reported a server error.")
    return dict(error=INVALID)


def check_build(record):
    counts = record["counts"]
    for key in ("complete", "partial", "manual_only", "not_constructed"):
        if type(counts[key]) is not int or counts[key] < 0:
            raise Refusal(INVALID)
    if record.get("state") in ("queued", "running"):
        return dict(record, outcome="The build has not finished.")
    return dict(record, outcome=outcome(counts))


class Tools:
    def __init__(self, client, env):
        self.client = client
        self.files = Files(env.get("RTSEG_MCP_ROOTS", ""))
        self.definitions = definitions(bool(self.files.roots), env.get("RTSEG_MCP_ALLOW_SUBMIT") == "1")
        self.limit = int(env.get("RTSEG_MCP_MAX_RESULT_CHARS", "60000"))
        if self.limit < 64:
            raise ValueError
        self.previews = {}

    def call(self, name, args):
        action = name.removeprefix("rtseg_")
        try:
            validate(self.definitions[name]["inputSchema"], args)
            data = self.run(action, args)
            if not isinstance(data, dict):
                raise Refusal(INVALID)
            if action not in ("health", "submit_series"):
                data = {"review": REVIEW, **data}
            result = bounded(data, self.limit, action)
            if action == "plan_targets" and "plan_token" in result:
                self.previews[args["job_id"], args["protocol_id"]] = (
                    result["plan_token"], data["plan"]["plan_sha256"])
            return result, "error" in result
        except Refusal as exc:
            return bounded(exc.data, self.limit, action), True
        except (portal.ManifestError, BadZipFile):
            message = "Target ZIP verification failed."
        except portal.ClientError as exc:
            data = portal_error(exc)
            if len(canonical(data)) <= self.limit:
                return data, True
            message = data["error"]
        except (ConnectionError, TimeoutError):
            message = CONNECTION
        except FileExistsError:
            message = "The destination already exists."
        except OSError:
            message = "The file operation failed."
        except (ValueError, TypeError, KeyError, AttributeError, IndexError):
            message = INVALID
        except Exception:
            message = "The tool operation failed."
        if len(canonical({"error": message})) > self.limit:
            message = PREVIEW if action == "build_targets" else "Error details exceed the result limit."
        return {"error": message}, True

    def entry(self, protocol_id):
        for entry in self.client.protocols():
            if entry["id"] == protocol_id:
                return entry
        raise Refusal("Unknown protocol.")

    def targets(self, args, build):
        job, protocol = args["job_id"], args["protocol_id"]
        case = dict(schema="rtsegmentator.clinical-facts", schema_version="1.0", protocol_id=protocol,
                    facts=args["answers"], parameter_selections=args["selected_values"])
        key = job, protocol
        if build:
            previous = self.previews.get(key)
            if (not previous or previous[0] != args["plan_token"]
                    or token(job, case, previous[1]) != previous[0]):
                raise Refusal(PREVIEW)
        elif "structure_name" not in args:
            self.previews.pop(key, None)
        rtstruct = self.files.file(args["rtstruct_path"]) if "rtstruct_path" in args else None
        entry = self.entry(protocol)
        validate_case(entry, args)
        body = canonical(case)
        plan = self.client.plan_targets(job, body)
        spec = plan["spec_sha256"]
        if plan["protocol_id"] != protocol or (spec is not None and not re.fullmatch("[a-f0-9]{64}", spec)):
            raise Refusal(INVALID)
        if "structure_name" in args:
            records = [*plan["volumes"], *plan.get("organs_at_risk", {}).values()]
            for record in records:
                if record["name"] == args["structure_name"]:
                    return dict(protocol_id=protocol, spec_sha256=spec, currency=plan["currency"],
                                evidence_verification=plan["evidence_verification"], structure=record)
            raise Refusal("Unknown structure.")
        # The portal computed plan_sha256 from the files on disk just now, so the
        # token is checked against the digest of the plan the build would read.
        expected = plan["plan_sha256"]
        if not re.fullmatch("[a-f0-9]{64}", expected):
            raise Refusal(INVALID)
        digest = token(job, case, expected)
        if not build:
            return dict(plan=compact_plan(plan, entry), plan_token=digest)
        if digest != previous[0]:
            self.previews.pop(key)
            raise Refusal(PREVIEW)
        with (self.files.pinned(rtstruct) if rtstruct else nullcontext()) as source:
            self.previews.pop(key)
            created = self.client.start_targets(job, body, rtstruct=source, confirmed_by=args["confirmed_by"],
                                                expected_plan_sha256=previous[1])
        bid = created["id"]
        if not isinstance(bid, str) or not portal.JOB_ID_PATTERN.fullmatch(bid):
            raise Refusal(INVALID)
        try:
            return self.status(job, bid, entry)
        except Exception:
            # Creation succeeded. Preserve the id so a retry does not duplicate it.
            raise Refusal("Build started but status is unavailable.", build_id=bid) from None

    def status(self, job, bid, entry=None, structure_name=None):
        record = check_build(self.client.target_status(job, bid))
        if structure_name is not None:
            for row in record.get("structures", []):
                if row["name"] == structure_name:
                    return {**{key: record[key] for key in ("id", "state", "reason", "detail", "outcome", "counts")
                               if key in record}, "structure": row}
            raise Refusal("Unknown structure.")
        if "structures" in record:
            record["structures"] = [build_structure(row) for row in record["structures"]]
        plan = record["plan"]
        if entry is None or entry["id"] != plan["protocol_id"]:
            # The portal may no longer hold the protocol of an older build.
            entry = next((e for e in self.client.protocols() if e["id"] == plan["protocol_id"]), dict(facts=[]))
        return dict(record, plan=compact_plan(plan, entry),
                    plan_token=token(job, record["facts"], plan.get("plan_sha256")))

    def run(self, action, args):
        client = self.client
        job = args.get("job_id")
        if action == "health":
            return client.health()
        if action == "models":
            return dict(models=sorted(models(client.models(), **args), key=lambda item: "available" in item))
        if action == "job_status":
            record = client.job(job)
            return {k: record[k] for k in ("id", "status", "models", "completed_models", "current_task",
                                           "stage", "stage_done", "stage_total", "target_builds") if k in record}
        if action in ("protocols", "target_sources"):
            return dict(protocols=[protocol_summary(entry, action == "target_sources")
                                   for entry in client.protocols(job)],
                        details="Call rtseg_protocol_questions for questions, notes, parameters and full sources.")
        if action == "protocol_questions":
            entry = self.entry(args["protocol_id"])
            return dict(protocol_id=entry["id"], questions=entry["facts"],
                        **{k: v for k, v in entry.items() if k not in ("id", "facts")})
        if action in ("plan_targets", "plan_structure", "build_targets"):
            return self.targets(args, action == "build_targets")
        if action == "build_status":
            return self.status(job, args["build_id"], structure_name=args.get("structure_name"))
        if action == "builds":
            return dict(builds=[check_build(record) for record in client.target_builds(job)])
        if action == "submit_series":
            return self.files.submit(client, self.limit, **args)
        if action == "download_targets":
            return self.files.download(client, **args)
        if action == "verify_targets":
            path = self.files.file(args["path"])
            with self.files.pinned(path) as source:
                return verification(path, portal.verify_target_zip(source, review=True))
        raise Refusal("Unknown tool.")
