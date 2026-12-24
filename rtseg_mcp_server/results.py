"""Keep JSON boundaries, complete catalogs and inseparable plan/token pairs."""
import json

REVIEW = "Research draft. Review by a radiation oncologist is required."
# Never dropped by truncation: what the result is, whether it is current, and that it needs review.
KEEP = ("review", "id", "state", "counts", "verification_status", "superseded", "input_kind", "task",
        "verified", "build_id", "job_id", "reason", "detail", "outcome")
# Why a structure is partial or missing stays with its row in the shortest structure tier.
MARKS = ("name", "outcome", "partial", "constructibility", "reason", "dicom_type", "partial_causes",
         "missing_required", "unexecuted_rule_count", "truncated_inputs", "omissions")


def encode(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False)


def shorten(value, omit_refs=False):
    if isinstance(value, list):
        return [shorten(v, omit_refs) for v in value]
    if isinstance(value, dict):
        if "rule_id" in value and "locator" in value:
            return {k: value[k] for k in ("source_id", "rule_id", "locator", "place") if k in value}
        return {k: shorten(v, omit_refs) for k, v in value.items()
                if not (omit_refs and k == "rule_refs")}
    return value


def bounded(data, limit, action):
    def fits(item):
        return len(encode(item)) <= limit

    if fits(data):
        return data
    if "protocols" in data:
        return {"error": "Protocol list exceeds the result limit."}

    if "error" in data:
        if "build_id" in data:
            return {"error": "Build started. Check rtseg_builds."}
        return {"error": data["error"]} if fits({"error": data["error"]}) else {"error": "Invalid request."}

    follow = {"build_targets": "build_status",
              "download_targets": "verify_targets"}.get(action, action)
    call = "rtseg_" + follow
    if action == "submit_series":
        # Submission cannot be replayed safely to recover job IDs.
        return {"error": "Submitted. Check job IDs in the portal."}

    def cut(what, fields):
        return dict(fields, cut=True, notice=f"{what} omitted. Raise RTSEG_MCP_MAX_RESULT_CHARS and call {call}.")

    if action in ("verify_targets", "download_targets") and data.get("verified"):
        fields = {k: data[k] for k in ("review", "verified", "path", "counts", "evidence_verification",
                                       "warnings", "currency") if k in data}
        result = cut("Package details", fields)
        return result if fits(result) else {"error": f"Verification fields exceed the result limit. Raise RTSEG_MCP_MAX_RESULT_CHARS and call {call}."}

    if action == "build_status" and "structure" in data:
        return {"error": "Full structure exceeds the result limit."}

    if "plan" not in data and "builds" not in data:
        for omit in (False, True):
            shortened = shorten(data, omit)
            if shortened != data:
                result = cut("Citations" if omit else "Citation details", shortened)
                if fits(result):
                    return result

    if "plan" in data and "counts" in data:
        # Keep the plan even when a completed build repeats its manual work.
        core = {k: data[k] for k in (*KEEP, "plan", "plan_token") if k in data}
        marks = data.get("structures", [])
        # Prefer keeping the marks even if individual inputs and reasons are long.
        minimal = [{k: row[k] for k in MARKS if k in row} for row in marks]
        for fields in (dict(core, structures=marks), dict(core, structures=minimal), core):
            result = cut("Build details", fields)
            if fits(result):
                return result

        # A short follow-up can replace the general structure lookup hint.
        core["plan"] = {k: v for k, v in core["plan"].items() if k != "details"}
        result = dict(core, cut=True, notice="Build details omitted. Raise limit for rtseg_build_status.")
        if fits(result):
            return result

    base = {k: data[k] for k in KEEP if k in data}
    if action == "models" and "models" in data:
        items = []
        result = dict(base, models=items, omitted=len(data["models"]), cut=True,
                      notice="Narrow rtseg_models with query or modality.")
        size = len(encode(result))
        for item in data["models"]:
            size += len(encode(item)) + bool(items)
            if size > limit:
                break
            items.append(item)
        result["omitted"] -= len(items)
        if fits(result):
            return result
        count = len(data["models"])
        error = {"error": f"{count} omitted. Use query or modality."}
        return error if fits(error) else {"error": "Model list exceeds limit. Filter by query."}
    if "builds" in data:
        items = []
        result = cut("Remaining builds", dict(base, builds=items, omitted=len(data["builds"])))
        size = len(encode(result))
        for item in data["builds"]:
            size += len(encode(item)) + bool(items)
            if size > limit:
                break
            items.append(item)
        result["omitted"] -= len(items)
        if fits(result):
            return result
    what = {"plan_targets": "Plan and token", "plan_structure": "Structure",
            "protocol_questions": "Protocol details", "build_targets": "Plan and build details",
            "build_status": "Plan and build details"}.get(action, "Details")
    result = cut(what, base)
    if fits(result):
        return result
    result = dict(base, cut=True, notice=f"{what} omitted. Raise limit for {call}.")
    if fits(result):
        return result
    result = dict(base, cut=True, notice=f"See {call}.")
    if fits(result):
        return result
    # The kept fields do not fit: refuse rather than return a result without them.
    if base.get("state") == "failed":
        return {"error": f"Failure details exceed the result limit. Raise limit for {call}."}
    if action == "build_targets":
        return {"error": "Build started. Check rtseg_builds."}
    return {"error": f"Too large. Raise limit for {call}."}
