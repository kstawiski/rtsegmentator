"""Offline portal planning and job-local model inventory, without worker dependencies."""
from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
from datetime import date
from functools import lru_cache
from hashlib import sha256
import json
import re
from threading import Lock
from weakref import WeakValueDictionary

from guideline_registry import currency_state, validate_protocol
from guideline_registry.protocol_currency import currency_record
from guideline_registry.protocol_schema import WITHHELD, check_schema, read_json
from guideline_registry.protocol_validation import engine_refs, index_entry, inputs
from guideline_registry.protocol_verification import record_path
from guideline_registry.quotations import QuotationError, quotes_path, without_fingerprints
from guideline_registry.source_sections import clinician_locator
from plan_targets import load_protocol
from guideline_registry.resolver import resolve_validated, step_refs
from target_engine.models import model_for
from target_engine.spec import spec_hash


_PLACE_FILE = re.compile(r"[\w.-]+\.txt")
_PLACE_LINE = re.compile(r"\btext L\d+(?:\s*[-–]\s*L?\d+)?")


def _fallback_place(locator):
    """Strip a saved file name and line number from an unmapped locator."""
    text = _PLACE_LINE.sub("", str(locator))
    text = _PLACE_FILE.sub("", text)
    return re.sub(r"\s+", " ", text).strip(" ,;:")


def _place(locator):
    try:
        place = clinician_locator(locator)
    except (KeyError, ValueError):
        place = None
    if not isinstance(place, str) or ".txt" in place or "text L" in place:
        place = _fallback_place(locator)
    return place.strip()


def public(value, show_quotes):
    """Withhold quotations unless asked, and give each citation its paper place."""
    if isinstance(value, dict):
        result = {key: public(item, show_quotes) for key, item in value.items()
                  if show_quotes or key not in WITHHELD}
        if "source_id" in result and "locator" in result:
            place = _place(result["locator"])
            if place:
                result["place"] = place
        return result
    if isinstance(value, list):
        return [public(item, show_quotes) for item in value]
    return value


def normalized(value):
    """Ignore empty optional fields and elapsed time, retaining false and zero."""
    if isinstance(value, list):
        return [normalized(item) for item in value]
    if isinstance(value, dict):
        return {key: clean for key, item in value.items()
                if key != "age_days" and (clean := normalized(item)) not in (None, "", [], {})}
    return value


def protocol_models(record):
    """The model sources of a protocol or a plan."""
    return [s for group in ("anatomy", "organs_at_risk") for entry in record.get(group, {}).values()
            for s in (entry.get("source", {}), *entry.get("alternatives", [])) if s.get("kind") == "model"]


def use_job_models(job, sources):
    """Name the whole-body CT model this job has. Without a result of either, name the newer one to run."""
    from viewer import contained
    present = {task for task in ("total", "total_v3")
               if contained(job, job / "output" / f"{task}_RTSTRUCT.dcm").is_file()}
    for source in sources:
        source["task"] = model_for(source, present or {"total_v3"})


def model_input_digests(job, tasks):
    """SHA-256 of each model RTSTRUCT file the build reads, taken from disk bytes."""
    if not tasks:
        return {}
    from viewer import contained
    digests = {}
    for task in sorted(tasks):
        path = contained(job, job / "output" / f"{task}_RTSTRUCT.dcm")
        try:
            digests[task] = sha256(path.read_bytes()).hexdigest()
        except OSError:
            digests[task] = None
    return digests


def plan_digest(record, protocol_sha256, job, job_meta):
    tasks = {s["task"] for s in protocol_models(record)}
    series = job_meta.get("series")
    content = normalized(dict(plan=record, protocol_sha256=protocol_sha256,
                              job_id=job_meta.get("id") or job.name,
                              series_instance_uid=series.get("series_uid") if isinstance(series, dict) else None,
                              inputs=model_input_digests(job, tasks)))
    return sha256(json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def plan(data, case, *, include_steps=False, job=None, job_meta=None):
    check_schema(case, "clinical-facts")
    identifiers = [*case.get("basis", {}).values(),
                   *(item["basis"] for item in case.get("declarations", {}).values())]
    if "protocol_id" not in case or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]*", v)
                                        for v in identifiers):
        raise ValueError("Expected protocol and basis identifiers")
    _, entries, sources, currency = registry(data)
    protocol, report = deepcopy(entries[case["protocol_id"]])
    if job is not None:
        use_job_models(job, protocol_models(protocol))
    spec, record = resolve_validated(protocol, case, sources, currency, report)
    if spec:
        # The exact executable specification travels with the package even
        # when redistribution of quotations is disabled.
        spec = public(spec, False)
        record["spec_sha256"] = spec_hash(spec)
    check_schema(record, "target-plan")
    if job is not None:
        record["plan_sha256"] = plan_digest(record, report["protocol_file_digest"], job, job_meta)
    if include_steps:
        return spec, dict(plan=record, steps=without_fingerprints(preview_steps(protocol, spec, record)))
    return spec, record


def model_sources(entries):
    for name, entry in entries.items():
        for i, source in enumerate([entry["source"], *entry.get("alternatives", [])]):
            if source["kind"] == "model":
                yield dict(input=name, task=source["task"], roi=source["roi"],
                           required=entry["required"], alternative=i > 0)


def supplied_sources(protocol):
    entries = {**protocol["anatomy"], **protocol["organs_at_risk"]}
    for name, entry in entries.items():
        for i, source in enumerate([entry.get("source", {}), *entry.get("alternatives", [])]):
            if source.get("kind") == "supplied_rtstruct":
                yield dict(input=name, roi=source["roi"], required=entry["required"], alternative=i > 0,
                           definition_note=entry.get("definition_note"))


def preview_steps(protocol, spec, record):
    """Match resolved operands and distances to the selected branch's citations."""
    outputs = {}
    for volume, decision in zip(protocol["volumes"], record["volumes"]):
        branch = next((v for v in volume.get("variants", []) if v["id"] == decision.get("variant")), volume)
        for output in decision["outputs"]:
            outputs[output["name"]] = {s["id"]: s for s in branch.get("steps", [])}
    result = {}
    for item in (spec or {}).get("structures", []):
        steps = []
        for step in item["steps"]:
            original = outputs.get(item["name"], {}).get(step["id"], {})
            refs = step_refs(original, protocol["parameters"]) if original else engine_refs(item["rule_refs"])
            steps.append(dict(step, border=original.get("border"), rule_refs=refs))
        result[item["name"]] = steps
    return result


class RegistryError(RuntimeError):
    pass


def identity(path):
    """A changed or replaced file gets another identity."""
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


_loading = Lock()


@lru_cache(maxsize=256)
def _digest(path, version):
    return sha256(path.read_bytes()).digest()


def registry(data):
    try:
        if (data / "protocols").is_symlink():
            raise RegistryError()
        paths = [*data.glob("*.json"), *(data / "index_snapshots").glob("*.json"),
                 *(data / "protocols").glob("*.json")]
        quotes = {quotes_path(path) for path in (data / "protocols").glob("*.json")}
        paths.extend(path for path in quotes if path.is_file())
        fingerprint = []
        for path in sorted(paths):
            # Protocols and their records must be regular files. Any other link counts as the file behind it.
            if path.is_symlink() and path not in quotes and (path.parent == data / "protocols" or not path.exists()):
                if path.name.endswith(".verification.json"):
                    raise RegistryError()
                continue
            version = identity(path)
            try:
                digest = _digest(path, version)
            except OSError:
                if not path.name.endswith(".verification.json"):
                    raise
                digest = None
            fingerprint.append((path, version, digest))
        with _loading:  # The first request after a start joins the background load.
            return _registry(data, date.today(), tuple(fingerprint))
    except QuotationError as exc:
        raise RegistryError(str(exc)) from None  # Names the private file in the server log.
    except Exception:
        raise RegistryError() from None


def protocols(data):
    return deepcopy(registry(data)[0])


@lru_cache(maxsize=4)
def _registry(data, day, fingerprint):
    catalog, entries = [], {}
    sources = read_json(data / "sources.json")
    vocabulary = read_json(data / "facts.json")
    topics = read_json(data / "topics.json")
    currency = currency_state(data=data)
    for path, _, digest in fingerprint:
        if path.parent != data / "protocols" or path.name.endswith(".verification.json"):
            continue
        p = load_protocol(path)
        report = validate_protocol(p, sources, topics, vocabulary, protocol_path=path)
        evidence = report["evidence_verification"]
        # The registry reports missing and unreadable files alike. Only a
        # present file that failed validation represents an invalid record.
        if evidence["status"] == "absent" and record_path(path).is_file():
            evidence["status"] = "invalid"
            evidence["warning"] = "Invalid verification record"
        report["protocol_file_digest"] = digest.hex()
        entries[p["id"]] = p, report
        source = index_entry(sources, p["source_id"])
        registry = currency_record(p, sources, currency)
        newer = [item for w in registry["warnings"] if w["code"] == "newer_current_source"
                 and w["detail"]["source_id"] == source["id"] and w["detail"]["topic"] == p["topic"]
                 for item in w["detail"]["newer_sources"]]
        for item in newer:
            document = index_entry(sources, item["id"])
            item.update({k: document[k] for k in ("title", "issuing_body", "document_type")})
        catalog.append(without_fingerprints({
            "supplied_sources": list(supplied_sources(p)),
            **{k: p[k] for k in ("id", "title", "site", "setting", "topic", "encoded_on", "encoder_notes")},
            "source": {k: source[k] for k in ("id", "title", "year", "document_type", "issuing_body", "status", "superseded_by", "corrections")},
            "currency": dict(registry["currency"], newer_current_sources=newer),
            "evidence_verification": evidence,
            "additional_sources": registry["additional_sources"],
            "replacements": {key: index_entry(sources, key)["title"]
                             for doc in [source, *registry["additional_sources"]]
                             for key in doc["superseded_by"]},
            "facts": [dict(key=k, **{field: v.get(field, {"kind": "clinical", "scope": "shared"}.get(field))
                      for field in ("question", "note", "type", "values", "labels", "kind", "scope", "rule_refs", "readings")})
                      for k, v in p["facts"].items()],
            "parameters": [dict(name=k, **v) for k, v in p["parameters"].items()],
            "model_sources": list(model_sources(inputs(p))),
        }))
    return catalog, entries, sources, currency


def retained(job):
    import numpy as np
    import pydicom
    from viewer import contained
    from rtstruct_geometry import acquired_grid
    from target_engine.geometry import Grid

    slices = []
    for path in contained(job, job / "input").glob("*"):
        if not path.is_file():
            continue
        try:
            ds = pydicom.dcmread(contained(job, path), stop_before_pixels=True)
        except pydicom.errors.InvalidDicomError:
            continue
        if "Rows" in ds:
            slices.append(ds)
    if not slices:
        raise ValueError("no_series")
    if len({ds.SeriesInstanceUID for ds in slices}) > 1:
        raise ValueError("multiple_series")
    normal = np.cross(*np.asarray(slices[0].ImageOrientationPatient).reshape(2, 3))
    slices.sort(key=lambda ds: normal @ ds.ImagePositionPatient)
    _, affine, _ = acquired_grid(slices)
    return Grid(slices), affine


def inspect_model(path, grid, affine, requested):
    from target_engine.inputs import ContourReferenceError, SuppliedContours
    requested = set(requested)
    try:
        reader = SuppliedContours(path, grid, affine)
    except ContourReferenceError as exc:
        return exc.reason, set(), {}
    except Exception:
        return "invalid_rtstruct", set(), {}
    invalid = {}
    for name in requested & reader.names.keys():
        try:
            if not reader.load(name).any():
                invalid[name] = "empty_roi"
        except Exception:
            invalid[name] = "invalid_roi"
    return None, set(reader.names), invalid


# Results of reading a series and its contour files, by file identity. No image, contour or patient data.
_checked = OrderedDict()
_checking = Lock()  # Guards the two tables here, never a read.
_readers = WeakValueDictionary()  # One lock per job, gone with its last reader.


class JobBusy(RuntimeError):
    pass


@contextmanager
def _reading(job, wait):
    with _checking:
        lock = _readers.setdefault(str(job), Lock())
    if not lock.acquire(timeout=wait):
        raise JobBusy("The contours of this job are still being read. Try again in a minute.")
    try:
        yield
    finally:
        lock.release()


def _remember(key, value):
    with _checking:
        _checked[key] = value
        _checked.move_to_end(key)
        while len(_checked) > 512:
            _checked.popitem(last=False)


def inventory(job, requests, wait=60):
    """Annotate requested sources and return only eligible task files."""
    from viewer import contained
    requests = list(requests)
    if not requests:
        return {}
    reference, checked, files = None, {}, {}
    # Reading every requested contour takes seconds, so concurrent requests for one job share one pass.
    with _reading(job, wait):
        try:
            series = tuple(sorted(identity(p) for p in contained(job, job / "input").glob("*") if p.is_file()))
            if series not in _checked:
                reference = retained(job)
            _remember(series, True)
            for task in {s["task"] for s in requests}:
                path = contained(job, job / "output" / f"{task}_RTSTRUCT.dcm")
                if not path.is_file():
                    continue
                key = series, identity(path)
                reason, names, problems = _checked.get(key, (None, set(), {}))
                new = {s["roi"] for s in requests if s["task"] == task} - problems.keys()
                if new and not reason:
                    reference = reference or retained(job)
                    reason, names, invalid = inspect_model(path, *reference, new)
                    problems = {**problems, **{roi: invalid.get(roi) for roi in new}}
                if reason != "invalid_rtstruct":  # This can also be a passing read error.
                    _remember(key, (reason, names, problems))
                checked[task] = path, reason, names, problems
        except (OSError, AttributeError, ValueError, TypeError) as exc:
            reason = "multiple_series" if str(exc) == "multiple_series" else "no_series"
            for source in requests:
                source.update(status="not_eligible", reason=reason)
            return {}
    for source in requests:
        if source["task"] not in checked:
            source.update(status="missing", reason="missing_file")
            continue
        path, reason, names, problems = checked[source["task"]]
        if reason or problems[source["roi"]]:
            source.update(status="not_eligible", reason=reason or problems[source["roi"]])
        elif source["roi"] not in names:
            source.update(status="missing", reason="missing_roi")
        else:
            source.update(status="available")
            files[source["task"]] = path
    return files


def required_failure(spec, sources, supplied):
    """A declared absence or any usable alternative resolves an input."""
    for name, entry in spec["inputs"].items():
        if not entry["required"] or name in spec.get("declarations", {}):
            continue
        models = [s for s in sources if s["input"] == name]
        uploads = [s for s in (supplied or {}).get("sources", []) if s["input"] == name]
        if any(s["status"] == "available" for s in models) or any(s["found"] for s in uploads):
            continue
        if models and (not uploads or entry["source"]["kind"] == "model"):
            return dict(kind="model_rtstruct", task=models[0]["task"], reason=models[0]["reason"])
        return dict(kind="supplied_rtstruct", task=name, reason="missing_roi", roi=entry["source"]["roi"])
