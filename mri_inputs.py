"""DICOM sequence assessment and the reviewed multi-series input contract.

Standard diffusion tags and creator-verified Siemens B_value are supported.
Descriptions never supply b-values. Pixel data and rescale tags are unchanged.
"""
from __future__ import annotations

import hashlib
import json
import math
import re


B_VALUE_SOURCE = "(0018,9087)"
SIEMENS_B_VALUE_SOURCE = "(0019,100C); creator (0019,0010)=SIEMENS MR HEADER"
ROLE_PATTERN = r"[a-z0-9_]+"
MR_FIELDS = ("study_uid", "frame_uid", "image_type", "protocol_name", "acquisition_time",
             "acquisition_datetime", "orientation", "pixel_spacing", "slice_thickness",
             "spacing_between_slices", "dimensions", "instances", "b_values", "b_value_sources",
             "is_adc", "hbv_options", "hbv_unavailable_reason", "metadata_consistent",
             "assessment_errors", "unavailable_reason")


def numbers(value):
    try:
        result = [float(v) for v in value]
        return result if all(math.isfinite(v) for v in result) else []
    except (TypeError, ValueError):
        return []


def first(sequence):
    return sequence[0] if sequence else None


def attribute(ds, name, default=None):
    return getattr(ds, name, default) if ds is not None else default


def image_types(ds):
    value = attribute(ds, "ImageType", [])
    return value.split("\\") if isinstance(value, str) else list(map(str, value))


def b_value(ds):
    try:
        value = float(attribute(ds, "DiffusionBValue"))
        return value if math.isfinite(value) and value >= 0 else None
    except (ValueError, TypeError):
        return None


def diffusion_b_value(ds, *, allow_private=True):
    """Return a value and its documented source; never guess a private creator."""
    if attribute(ds, "DiffusionBValue") is not None:
        value = b_value(ds)
        return value, B_VALUE_SOURCE if value is not None else None
    if allow_private and ds is not None and hasattr(ds, "get"):
        creator, element = ds.get((0x0019, 0x0010)), ds.get((0x0019, 0x100C))
        if creator is not None and str(creator.value).strip() == "SIEMENS MR HEADER" and element is not None:
            try:
                raw = element.value
                if isinstance(raw, bytes):
                    raw = raw.decode("ascii").strip(" \0")
                value = float(raw)
                if math.isfinite(value) and value >= 0:
                    return value, SIEMENS_B_VALUE_SOURCE
            except (ValueError, TypeError, UnicodeError):
                pass
    return None, None


def functional_value(frame, shared, ds, sequence, keyword, default=None):
    for container in (frame, shared):
        item = first(attribute(container, sequence, []))
        value = attribute(item, keyword)
        if value is not None:
            return value
    return attribute(ds, keyword, default)


def mr_instance(ds, filename):
    if int(ds.Rows) < 1 or int(ds.Columns) < 1:
        raise ValueError("Invalid image dimensions")
    shared = first(attribute(ds, "SharedFunctionalGroupsSequence", []))
    frames = attribute(ds, "PerFrameFunctionalGroupsSequence", [])
    count = int(attribute(ds, "NumberOfFrames", 1))
    if count < 1:
        raise ValueError("Invalid NumberOfFrames")
    records = []
    for index in range(count):
        frame = frames[index] if index < len(frames) else None
        diffusion = first(attribute(frame, "MRDiffusionSequence", []))
        if diffusion is None:
            diffusion = first(attribute(shared, "MRDiffusionSequence", []))
        value, source = diffusion_b_value(diffusion if diffusion is not None else ds,
                                          allow_private=count == 1)
        path = ("PerFrameFunctionalGroupsSequence/MRDiffusionSequence" if
                attribute(frame, "MRDiffusionSequence") else
                "SharedFunctionalGroupsSequence/MRDiffusionSequence" if
                attribute(shared, "MRDiffusionSequence") else "DiffusionBValue")
        records.append({"frame": index + 1, "b_value": value,
                        "b_value_source": source,
                        "b_value_path": ("Siemens/B_value" if source == SIEMENS_B_VALUE_SOURCE else path) if value is not None else None,
                        "position": numbers(functional_value(frame, shared, ds, "PlanePositionSequence", "ImagePositionPatient", [])),
                        "orientation": numbers(functional_value(frame, shared, ds, "PlaneOrientationSequence", "ImageOrientationPatient", [])),
                        "pixel_spacing": numbers(functional_value(frame, shared, ds, "PixelMeasuresSequence", "PixelSpacing", []))})
    values = sorted({r["b_value"] for r in records if r["b_value"] is not None})
    complete = all(r["b_value"] is not None for r in records)
    return {"file": filename, "sop_uid": str(attribute(ds, "SOPInstanceUID", "")),
            "study_uid": str(attribute(ds, "StudyInstanceUID", "")),
            "frame_uid": str(attribute(ds, "FrameOfReferenceUID", "")),
            "image_type": image_types(ds),
            "description": str(attribute(ds, "SeriesDescription", "")),
            "protocol_name": str(attribute(ds, "ProtocolName", "")),
            "acquisition_time": str(attribute(ds, "AcquisitionTime", "")),
            "acquisition_datetime": str(attribute(ds, "AcquisitionDateTime", "")),
            "rows": int(ds.Rows), "columns": int(ds.Columns), "number_of_frames": count,
            "orientation": records[0]["orientation"], "pixel_spacing": records[0]["pixel_spacing"],
            "slice_thickness": numbers([functional_value(None, shared, ds, "PixelMeasuresSequence", "SliceThickness")]),
            "spacing_between_slices": numbers([functional_value(None, shared, ds, "PixelMeasuresSequence", "SpacingBetweenSlices")]),
            "b_value": values[0] if complete and len(values) == 1 else None,
            "b_values": values, "b_value_complete": complete,
            "b_value_source": "; ".join(sorted({r["b_value_source"] for r in records})) if complete else None, "frames": records}


def volume_problem(instances):
    """Reject known mixed geometry and repeated planes (e.g. diffusion directions)."""
    geometry = {(i["rows"], i["columns"], tuple(f["orientation"]), tuple(f["pixel_spacing"]))
                for i in instances for f in i["frames"]}
    if len(geometry) != 1:
        return "Selected volume has inconsistent dimensions, orientation or spacing"
    _, _, orientation, spacing = next(iter(geometry))
    if len(orientation) != 6 or len(spacing) != 2 or min(spacing) <= 0:
        return "Selected volume has missing orientation or pixel spacing"
    positions = [tuple(f["position"]) for i in instances for f in i["frames"]]
    if any(len(p) != 3 for p in positions):
        return "Selected volume has missing ImagePositionPatient geometry"
    if len(positions) != len(set(positions)):
        return "Selected volume has repeated slice positions; choose a single 3-D volume"
    return ""


def image_geometry(ds):
    """What decides whether an image belongs to the same volume as another one."""
    return (numbers(attribute(ds, "ImagePositionPatient", [])), numbers(attribute(ds, "ImageOrientationPatient", [])),
            (int(ds.Rows), int(ds.Columns)), numbers(attribute(ds, "PixelSpacing", [])),
            (str(attribute(ds, "FrameOfReferenceUID", "")), str(attribute(ds, "StudyInstanceUID", ""))),
            int(attribute(ds, "NumberOfFrames", 1) or 1))


def slice_positions(images):
    """The positions of the images along the slice normal, in ascending order as in the viewer."""
    (a, b, c), (d, e, f) = images[0][1][:3], images[0][1][3:]
    normal = (b * f - c * e, c * d - a * f, a * e - b * d)
    return sorted(sum(x * n for x, n in zip(image[0], normal)) for image in images)


def primary_volume_problem(images, repeated_uids=False):
    """Why a model cannot segment this series, or an empty string. `images` holds image_geometry of every file.

    The models would run on a distorted volume, or run to the end before the RTSTRUCT is refused."""
    positions, orientations, sizes, spacings, references, frames = zip(*images)
    if max(frames) > 1:
        return "Enhanced multi-frame images are not supported. Export the series as single-frame images"
    if repeated_uids:
        return "Different images share one SOP Instance UID. Export the series again from the original source"
    if len(set(sizes)) > 1 or len(set(references)) > 1:
        return "The series mixes images of different size, frame of reference or study. Upload one volume as its own series"
    if len(images) < 2 or not all(len(p) == 3 for p in positions) or not all(len(o) == 6 for o in orientations):
        return ""
    if any(abs(a - b) > 1e-2 for o in orientations for a, b in zip(o, orientations[0])):
        return ("The series mixes image orientations, for example a localizer and axial slices. "
                "Upload the slices without the other images")
    if any(abs(a - b) > 1e-3 * abs(b) for s in spacings for a, b in zip(s, spacings[0])):
        return "The series mixes images of different pixel spacing. Upload one volume as its own series"
    along = slice_positions(images)
    planes = 1 + sum(high - low > 1e-3 for low, high in zip(along, along[1:]))
    if planes < len(images):
        return (f"The series has {len(images)} images but only {planes} slice positions, for example several phases, "
                "echoes or b-values. Upload a series with one image for each slice position")
    return ""


def spacing_warning(images):
    """Tell the user when the slices of a usable volume are not evenly spaced, or return an empty string.

    The image reader gives the models one slice distance, the mean, whatever the positions are."""
    along = slice_positions(images)
    steps = [high - low for low, high in zip(along, along[1:])]
    if len(steps) < 2:
        return ""
    usual = sorted(steps)[(len(steps) - 1) // 2]
    # Rounded positions change a distance by up to 0.1 mm. dcm2niix allows 0.2 mm too.
    tolerance = min(0.2, usual / 2)
    runs = []  # [first image, last image, distance], counted from 1 as in the viewer
    for image, step in enumerate(steps, 1):
        if abs(step - usual) <= tolerance:
            continue
        if runs and runs[-1][1] == image and abs(step - runs[-1][2]) <= tolerance:
            runs[-1][1] = image + 1
        else:
            runs.append([image, image + 1, step])
    # Lost images leave a few double or larger distances. Five equal ones in a row are how the scan was made.
    missing = [run for run in runs if run[2] >= 2 * usual - tolerance and run[1] - run[0] < 5]
    changed = [run for run in runs if run not in missing]

    def listed(items):
        return ", ".join(items[:3]) + (f", and {len(items) - 3} more" if len(items) > 3 else "")

    def mm(distance):
        return f"{round(distance, 2):g} mm"

    notes = []
    if missing:
        gaps = [f"{image} and {image + 1}" for first, last, _ in missing for image in range(first, last)]
        notes.append(f"Slices are missing{f' in {len(gaps)} places' if len(gaps) > 1 else ''}, between images {listed(gaps)} "
                     f"({'up to ' if len(gaps) > 1 else ''}{mm(max(run[2] for run in missing))} apart, usually {mm(usual)}).")
    if changed:
        notes.append("The distance between slices changes: images " + listed(
            [f"{first} {'to' if last - first > 1 else 'and'} {last} are {mm(step)} apart" for first, last, step in changed])
            + f", usually {mm(usual)}.")
    if notes:
        notes.append("The model sees the scan as if all slices were evenly spaced, so "
                     + ("the size and shape of structures" if changed else "structures near a gap") + " can be wrong.")
        notes.append("Export the complete series if you can." if missing else
                     "Use a series with one slice distance if you have one.")
    return " ".join(notes)


def finish_mr_series(series):
    instances = series["instances"]
    if not instances:
        series.update(hbv_options=[], hbv_unavailable_reason=series["unavailable_reason"],
                      dimensions=[series["columns"], series["rows"], 0], is_adc=False)
        return
    first_instance = instances[0]
    for name in ("protocol_name", "acquisition_time", "acquisition_datetime", "orientation",
                 "pixel_spacing", "slice_thickness", "spacing_between_slices"):
        series[name] = first_instance[name]
    series["dimensions"] = [series["columns"], series["rows"], sum(i["number_of_frames"] for i in instances)]
    series["b_values"] = sorted({v for i in instances for v in i["b_values"]})
    series["b_value_sources"] = sorted({f["b_value_source"] for i in instances for f in i["frames"] if f["b_value_source"]})
    series["is_adc"] = any("ADC" in value.upper() for value in series["image_type"])
    series["metadata_consistent"] = all(i["study_uid"] == series["study_uid"] and
                                         i["frame_uid"] == series["frame_uid"] for i in instances)
    reason = series.get("unavailable_reason", "")
    if reason:
        pass
    elif not series["metadata_consistent"]:
        reason = "Series contains different Study or Frame of Reference identifiers"
    elif series["is_adc"]:
        reason = "ADC map is not a high b-value DWI volume"
    elif any(not i["b_value_complete"] for i in instances):
        reason = "Diffusion b-value is missing from a documented tag in one or more instances/frames"
    elif any(len(i["b_values"]) != 1 for i in instances):
        reason = "Mixed-b Enhanced MR object requires frame extraction; upload separate single-b instances"
    options = []
    if not reason:
        for value in reversed(series["b_values"]):
            if value < 800:
                continue
            selected = [i for i in instances if i["b_value"] == value]
            problem = volume_problem(selected)
            if problem:
                reason = problem
                continue
            options.append({"b_value": value, "b_value_source": "; ".join(sorted({i["b_value_source"] for i in selected})),
                            "dimensions": [series["columns"], series["rows"], sum(i["number_of_frames"] for i in selected)],
                            "files": [i["file"] for i in selected]})
            if warning := spacing_warning([(f["position"], f["orientation"]) for i in selected for f in i["frames"]]):
                options[-1]["spacing_warning"] = warning
    series["hbv_options"] = options
    series["hbv_unavailable_reason"] = "" if options else reason or "No documented b-value ≥ 800 s/mm²"


def public_mr_fields(series):
    result = {key: series.get(key) for key in MR_FIELDS if key in series}
    result["instances"] = [{k: v for k, v in i.items() if k != "file"} for i in series.get("instances", [])]
    result["hbv_options"] = [{k: v for k, v in o.items() if k != "files"} for o in series.get("hbv_options", [])]
    if "assessment_errors" in result:
        result["assessment_errors"] = [{"reason": e["reason"]} for e in result["assessment_errors"]]
    return result


def role_contract(task):
    roles = task.get("input_roles") or []
    if not roles:
        return [], None
    reference = task.get("reference_role")
    if (not isinstance(roles, list) or any(not isinstance(r, dict) or
            not isinstance(r.get("role"), str) or not re.fullmatch(ROLE_PATTERN, r["role"]) for r in roles)):
        raise ValueError("Invalid catalogue input_roles")
    names = [r["role"] for r in roles]
    if len(names) != len(set(names)) or reference not in names:
        raise ValueError("Invalid catalogue reference_role or duplicate roles")
    return roles, reference


def role_candidates(primary, series, role):
    candidates = []
    for candidate in series:
        if (candidate["key"] == primary["key"] or not primary.get("study_uid") or
                candidate.get("study_uid") != primary["study_uid"] or candidate.get("modality") != role.get("modality", "MR") or
                candidate.get("metadata_consistent") is False or candidate.get("unavailable_reason")):
            continue
        if role["role"] == "hbv":
            for option in candidate.get("hbv_options", []):
                candidates.append({"series_key": candidate["key"], "b_value": option["b_value"],
                                   "score": option["b_value"]})
        else:
            score = (2 if candidate.get("is_adc") else 1 if re.search(r"\badc\b|apparent diffusion", " ".join(
                [candidate.get("description", ""), candidate.get("protocol_name", "")]), re.I) else 0) if role["role"] == "adc" else 0
            candidates.append({"series_key": candidate["key"], "score": score})
    return sorted(candidates, key=lambda c: (-c["score"], c["series_key"]))


def suggest_role(primary, series, role):
    candidates = role_candidates(primary, series, role)
    if role["role"] == "adc" and candidates and candidates[0]["score"] == 1:
        return None, "ADC requires ImageType ADC evidence or an explicit user choice"
    if not candidates or candidates[0]["score"] <= 0:
        return None, f"Missing {role.get('label', role['role'])}; select a series"
    if len(candidates) > 1 and candidates[0]["score"] == candidates[1]["score"]:
        return None, f"Ambiguous {role.get('label', role['role'])}; select a series"
    return {k: v for k, v in candidates[0].items() if k != "score"}, ""


def resolve_roles(primary, all_series, task, selections):
    roles, reference = role_contract(task)
    if not roles:
        return {}, {}, ""
    by_key = {s["key"]: s for s in all_series}
    records, sources = {}, {}
    for role in roles:
        name = role["role"]
        if name == reference:
            choice, error = {"series_key": primary["key"]}, ""
        elif name in selections:
            choice, error = selections[name], f"Missing {role.get('label', name)}; select a series"
        else:
            choice, error = suggest_role(primary, all_series, role)
        if choice is None:
            if role.get("required", True):
                return {}, {}, error
            continue
        if isinstance(choice, str):
            choice = {"series_key": choice}
        if not isinstance(choice, dict) or set(choice) - {"series_key", "b_value"}:
            raise ValueError(f"Invalid selection for role {name}")
        candidate = by_key.get(choice.get("series_key"))
        if candidate is None:
            raise ValueError(f"Unknown series for role {name}")
        if candidate.get("unavailable_reason") or candidate.get("assessment_errors"):
            raise ValueError(f"Role {name}: " + (candidate.get("unavailable_reason") or "Series assessment failed"))
        if (not primary.get("study_uid") or candidate.get("study_uid") != primary["study_uid"]):
            raise ValueError(f"Role {name} must share the primary StudyInstanceUID")
        if candidate.get("modality") != role.get("modality", "MR"):
            raise ValueError(f"Role {name} requires {role.get('modality', 'MR')} images")
        if candidate.get("metadata_consistent") is False:
            raise ValueError(f"Role {name} has inconsistent Study or Frame of Reference identifiers")
        if name != reference and candidate["key"] == primary["key"]:
            raise ValueError(f"Role {name} must use a companion series")
        record = {"series_key": candidate["key"], "series_uid": candidate["series_uid"],
                  "description": candidate.get("description", ""), "dir": "input" if name == reference else f"input_{name}",
                  "selection_method": ("user" if name == reference or name in selections else
                                       "image_type" if name == "adc" else "b_value"),
                  "study_uid": candidate.get("study_uid"), "frame_uid": candidate.get("frame_uid"),
                  "frame_of_reference_differs": candidate.get("frame_uid") != primary.get("frame_uid")}
        files = candidate["files"]
        if name == "hbv":
            options = candidate.get("hbv_options", [])
            value = choice.get("b_value")
            if value is None and len(options) == 1:
                value = options[0]["b_value"]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("HBV requires an explicit documented b_value ≥ 800 s/mm²")
            option = next((o for o in options if o["b_value"] == value), None)
            if option is None:
                raise ValueError("Invalid HBV b_value: " + (candidate.get("hbv_unavailable_reason") or "b-value not present or below 800 s/mm²"))
            files = option["files"]
            record.update(b_value=value, b_value_source=option["b_value_source"])
        elif "b_value" in choice:
            raise ValueError(f"b_value is only supported for the hbv role, not {name}")
        if name != reference and candidate.get("instances"):
            problem = volume_problem([i for i in candidate["instances"] if i["file"] in files])
            if problem:
                raise ValueError(f"Role {name}: {problem}")
        assessed = [i for i in candidate.get("instances", []) if i["file"] in files]
        if assessed:
            record.update(expected_slices=sum(i["number_of_frames"] for i in assessed),
                          expected_sop_instances={i["sop_uid"]: [f["position"] for f in i["frames"]]
                                                  for i in assessed})
        records[name] = record
        sources[record["dir"]] = files
    keys = [r["series_key"] for r in records.values()]
    if len(keys) != len(set(keys)):
        raise ValueError("Each MRI role must use a different series")
    return records, sources, ""


def input_directories(data):
    names = {"input", "input_ct"}
    roles = data.get("input_roles", {})
    if not isinstance(roles, dict):
        raise ValueError("Invalid stored input_roles")
    for role, record in roles.items():
        if (not re.fullmatch(ROLE_PATTERN, role) or not isinstance(record, dict) or
                record.get("dir") not in {"input", f"input_{role}"}):
            raise ValueError("Unsafe stored role directory")
        names.add(record["dir"])
    if roles and sum(r["dir"] == "input" for r in roles.values()) != 1:
        raise ValueError("Exactly one reference input role is required")
    return ["input"] + sorted(names - {"input"})


def input_identity(data):
    payload = {key: data.get(key) for key in ("input_roles", "input_manifest")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
