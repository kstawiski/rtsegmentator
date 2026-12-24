"""Target-specific summaries and independently verifiable downloads."""
import zipfile

from guideline_registry.protocol_schema import read_json
from platform_support import replace_file
from result_manifest import (MANIFEST_NAME, _source_series, dumps, sha256_bytes,
                             sha256_file, utc_iso)
from rtseg_version import __version__
from target_planning import public
from target_engine.marking import partial_causes
from target_engine.spec import spec_hash

RT = "targets.rtstruct.dcm"
README = (b"Research drafts built by rule from model contours. A radiation oncologist must review "
          b"the plan, inputs, omissions and every structure. A complete build may contain no contours.\n")


def summaries(result):
    by_name = {s["name"]: s for s in result["structures"]}
    dependencies = {}

    def collect(name):
        if name in result["inputs"]:
            return {name}
        if name not in by_name:
            return set()
        if name not in dependencies:
            dependencies[name] = set().union(*(collect(ref) for step in by_name[name]["steps"]
                                               for ref in step["inputs"]))
        return dependencies[name]

    for name, item in by_name.items():
        annotations = item.get("annotations", {})
        group = annotations.get("part_of_target")
        causes = partial_causes(item)
        if group:
            for peer in group["companions"]:
                peer["outcomes"] = {key: by_name[key]["outcome"] for key in peer["outputs"]}
        yield {**{k: item[k] for k in ("name", "dicom_type", "outcome", "reason", "volume_cm3",
                                        "truncated_inputs", "omissions", "missing_required")},
               "constructibility": annotations.get("constructibility", "full"),
               "partial": bool(item["mask"] and causes), "partial_causes": causes,
               "part_of_target": group, "rules_not_executed": annotations.get("rules_not_executed", []),
               "inputs": {key: result["inputs"][key] for key in sorted(collect(name))},
               "warnings": causes + ([item["reason"]] if item["reason"] else [])}


def counts(plan, result=None):
    manual = sum(v["status"] == "included" and not v["outputs"] for v in plan["volumes"])
    manual += sum(o.get("state", o.get("action")) == "to be drawn manually"
                  for o in plan.get("organs_at_risk", {}).values())
    totals = dict(complete=0, partial=0, not_constructed=0, manual_only=manual)
    for item in (result or {}).get("structures", []):
        key = ("not_constructed" if item["outcome"] == "not_constructed" else
               "partial" if partial_causes(item) else "complete")
        totals[key] += 1
    return totals


def _citations(value):
    if isinstance(value, dict):
        if "source_id" in value and "locator" in value:
            yield (value["source_id"], value.get("rule_id"), value["locator"]), value
        for child in value.values():
            yield from _citations(child)
    elif isinstance(value, list):
        for child in value:
            yield from _citations(child)


def package(directory, state, job, show_quotes):
    plan = read_json(directory / "target_plan.json")
    result = read_json(directory / "target_result.json")
    if result["spec_sha256"] != plan["spec_sha256"]:
        raise ValueError("Inconsistent specification")
    models = {v["source"]["task"]: v["sha256"] for v in result["inputs"].values()
              if v.get("source_kind") == "model_rtstruct"}
    if show_quotes:
        quotes = {key: ref["quote"] for key, ref in _citations(plan) if "quote" in ref}
        for key, ref in _citations(result):
            if key in quotes:
                ref["quote"] = quotes[key]
    if plan["spec_sha256"] is not None:
        spec = read_json(directory / "target_spec.json")
        if spec_hash(spec) != plan["spec_sha256"]:
            raise ValueError("Specification digest mismatch")
        # Older builds may include quotations in the stored specification.
        spec = public(spec, False)
        plan["spec_sha256"] = result["spec_sha256"] = spec_hash(spec)
    members = {"target_plan.json": dumps(public(plan, show_quotes)),
               "clinical_facts.json": (directory / "clinical_facts.json").read_bytes(),
               "target_result.json": dumps(public(result, show_quotes)), "README.txt": README}
    if plan["spec_sha256"] is not None:
        members["target_spec.json"] = dumps(spec)
    state["counts"] = counts(plan, result)
    series = _source_series(job)
    if "series_instance_uid" in result:
        series = dict(series or {}, series_instance_uid=result["series_instance_uid"])
    if any(s["mask"] for s in result["structures"]):
        for name in (RT, RT + ".orientation.json"):
            members[name] = directory / name
    files = []
    with zipfile.ZipFile(directory / ".package", "w", zipfile.ZIP_DEFLATED) as archive:
        for name, value in members.items():
            if isinstance(value, bytes):
                archive.writestr(name, value)
                digest = sha256_bytes(value)
            else:
                archive.write(value, name)
                digest = sha256_file(value)
            files.append(dict(path=name, size=archive.getinfo(name).file_size, sha256=digest))
        manifest = dict(schema="rtsegmentator.target-manifest", schema_version="1.0",
                        generator=dict(name="RTsegmentator", version=__version__),
                        created_utc=utc_iso(state["created"]), job_id=job["id"], build_id=state["id"],
                        source_series=series, counts=state["counts"], protocol_id=plan["protocol_id"],
                        source_id=plan["source"]["id"], plan_sha256=sha256_bytes(members["target_plan.json"]),
                        spec_sha256=plan["spec_sha256"], evidence_verification=plan["evidence_verification"],
                        model_rtstructs=[dict(task=k, path=f"{k}_RTSTRUCT.dcm", sha256=v)
                                         for k, v in sorted(models.items())], files=files)
        if "confirmed_by" in state:
            manifest["confirmed_by"] = state["confirmed_by"]
        if "supplied_rtstruct" in state:
            manifest["supplied_rtstruct"] = state["supplied_rtstruct"]
        archive.writestr(MANIFEST_NAME, dumps(manifest))
    replace_file(directory / ".package", directory / "targets.zip")
    state["rois"] = {s["name"]: [s["dicom_type"], bool(partial_causes(s))]
                     for s in result["structures"] if s["mask"]}
    state["show_quotes"] = show_quotes
