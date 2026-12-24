"""Job-owned target resources. The GPU dispatcher never sees these builds."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import logging
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import RLock, Thread, get_ident
import time
import warnings

from guideline_registry import DATA
from platform_support import WINDOWS, group_options, remove_folder, replace_file, stop_group
from target_engine import __version__
from guideline_registry.protocol_schema import read_json
from result_manifest import dumps, utc_iso
from target_package import RT, counts, package, summaries
from target_planning import (JobBusy, inspect_model, inventory, model_sources, plan, protocols,
                             public, registry, required_failure, retained, supplied_sources, use_job_models)


ACTIVE = {"queued", "running"}
BUILDER = Path(__file__).resolve().with_name("build_targets.py")


def write_state(root, state):
    tmp = root / ".state"
    tmp.write_bytes(dumps(state))
    replace_file(tmp, root / "build.json")


def fail(root, state, reason, detail):
    state.update(state="failed", reason=reason, detail=detail)
    write_state(root, state)


def stop(process):
    # The converter inherits the builder's private process group.
    stop_group(process, 0)


def discard(root):
    """Delete a build. recover() removes what an interruption leaves under the hidden name."""
    from fastapi import HTTPException
    try:
        remove_folder(root, root.with_name(".stage-" + secrets.token_hex(4)))
    except PermissionError:
        if not WINDOWS:
            raise
        raise HTTPException(409, "A file of this build is in use. Wait for downloads to finish, then try again.") from None


def bounded_log(stream, log, limit):
    marker = b"\n... truncated ...\n" if limit >= 20 else b"~"
    head = (limit - len(marker)) // 2
    tail = limit - head - len(marker)
    # Write the prefix live, then maintain a sliding suffix in memory.
    suffix = bytearray()
    truncated = False
    with stream, log:
        while chunk := stream.read1(65536):
            if log.tell() + len(chunk) <= limit and not truncated:
                log.write(chunk)
                log.flush()
                continue
            if not truncated:
                truncated = True
                log.seek(0)
                chunk = log.read() + chunk
                log.seek(0)
                log.write(chunk[:head] + marker)
                log.truncate()
                log.flush()
            suffix.extend(chunk)
            del suffix[:max(0, len(suffix) - tail)]
        log.write(suffix)


def setting(key, default, convert=int):
    try:
        value = convert(os.getenv(key, str(default)))
        if math.isfinite(value) and value > 0:
            return value
    except (ValueError, OverflowError):
        pass
    raise ValueError(f"{key} must be finite and positive")


def read_state(root):
    if (not re.fullmatch("[a-f0-9]{32}", root.name) or root.is_symlink() or
            not root.is_dir() or root.parent.is_symlink() or root.parent.parent.is_symlink()
            or any(p.is_symlink() for p in root.iterdir())):
        raise ValueError("Invalid build directory")
    if not (root / "build.json").is_file():
        raise ValueError("Missing build state")
    state = read_json(root / "build.json")
    if (state["id"] != root.name or state["state"] not in ACTIVE | {"complete", "failed"}
            or not all(isinstance(state[k], str) for k in ("protocol_id", "title"))
            or not isinstance(state["counts"], dict) or type(state["created"]) not in (int, float)
            or not math.isfinite(state["created"])
            or not utc_iso(state["created"])):
        raise ValueError("Invalid build state")
    if not {"verification_status", "superseded"} <= state.keys() or "complete" not in state["counts"]:
        plan = read_json(root / "target_plan.json")
        state.update(build_flags(plan))
    if "complete" not in state["counts"]:
        result = read_json(root / "target_result.json") if state["state"] == "complete" else None
        state.update(counts=counts(plan, result))
        state.pop("show_quotes", None)
    if (set(state["counts"]) != {"complete", "partial", "not_constructed", "manual_only"}
            or any(type(v) is not int or v < 0 for v in state["counts"].values())):
        raise ValueError("Invalid counts")
    return state


async def build_body(request):
    from target_http import build_body as parse
    return await parse(request)


def check_upload(job, data, record, spec):
    from fastapi import HTTPException
    requested = [source["roi"] for key, entry in (spec or {}).get("inputs", {}).items()
                 if key not in spec.get("declarations", {})
                 for source in [entry["source"], *entry.get("alternatives", [])]
                 if source["kind"] == "supplied_rtstruct"]
    if not requested:
        raise HTTPException(400, "no_supplied_contours")
    try:
        reference = retained(job)
    except (OSError, AttributeError, ValueError):
        raise HTTPException(400, "no_retained_series") from None
    # DICOM conversion warnings may contain field values. Silence only this reader.
    logger = logging.getLogger("pydicom")
    thread = get_ident()

    def other_reader(entry):
        return entry.thread != thread

    logger.addFilter(other_reader)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from pydicom.filereader import read_preamble, _read_file_meta_info
            from pydicom.uid import ExplicitVRLittleEndian, ImplicitVRLittleEndian
            stream = io.BytesIO(data)
            read_preamble(stream, False)
            syntax = _read_file_meta_info(stream).get("TransferSyntaxUID")
            if syntax not in (ExplicitVRLittleEndian, ImplicitVRLittleEndian):
                raise HTTPException(400, "unsupported_transfer_syntax")
            stream.seek(0)
            reason, names, invalid = inspect_model(stream, *reference, requested)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, "invalid_rtstruct") from None
    finally:
        logger.removeFilter(other_reader)
    for roi in requested:
        if invalid.get(roi) == "empty_roi":
            raise HTTPException(400, dict(reason="empty_roi", roi=roi))
    if reason or invalid:
        raise HTTPException(400, reason or "invalid_roi")
    return dict(sha256=hashlib.sha256(data).hexdigest(),
                sources=[dict(input=s["input"], roi=s["roi"], found=s["roi"] in names)
                         for s in supplied_sources(record)])


def available_inputs(job, sources):
    from fastapi import HTTPException
    try:
        inventory(job, sources)
    except JobBusy as exc:
        raise HTTPException(409, str(exc)) from None


def build_flags(plan):
    return dict(verification_status=plan["evidence_verification"]["status"],
                superseded=any(s["status"] == "superseded"
                               for s in [plan["source"], *plan.get("additional_sources", [])]))


class TargetService:
    def __init__(self, viewer, local_python, data=DATA):
        from fastapi import APIRouter
        from target_http import PrivateRoute, facts_limit, upload_limit
        self.viewer = viewer
        self.data = data
        self.python = os.getenv("TARGET_PYTHON") or local_python
        self.timeout = setting("TARGET_TIMEOUT_SECONDS", 1800, float)
        self.queue_limit = setting("TARGET_MAX_QUEUE", 20)
        self.log_limit = setting("TARGET_MAX_LOG_BYTES", 1048576)
        self.limit = setting("TARGET_MAX_BUILDS_PER_JOB", 20)
        facts_limit()
        upload_limit()
        self.show_quotes = os.getenv("TARGET_SHOW_QUOTES") == "1"
        self.executor = ThreadPoolExecutor(setting("TARGET_WORKERS", 1), thread_name_prefix="targets")
        self.lock = RLock()
        self.pending = {}
        self.running = {}
        self.readers = {}
        self.router = APIRouter(prefix="/api/v1", tags=["automation"], route_class=PrivateRoute)
        self.routes()

    def job(self, jid):
        from fastapi import HTTPException
        job, meta = self.viewer.resource(jid)
        if meta.get("status") != "complete" or meta.get("tool"):
            raise HTTPException(409, "Targets require a completed segmentation job")
        return job, meta

    def state(self, root):
        """A build that waits or runs on disk but not here has lost its last state, for example on a full disk."""
        state = read_state(root)
        if state["state"] in ACTIVE and root not in self.pending and root not in self.running:
            state.update(state="failed", reason="not_saved", detail="The state of the build could not be saved")
        return state

    def entries(self, job):
        targets = job / "targets"
        entries = []
        with self.lock:
            if job.is_symlink() or targets.is_symlink():
                logging.warning("Skipping linked target storage")
                return []
            try:
                roots = list(targets.iterdir())
            except FileNotFoundError:
                return []
            except OSError:
                logging.warning("Skipping unreadable target storage")
                return []
            for root in roots:
                try:
                    entries.append((root, self.state(root)))
                except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
                    logging.warning("Skipping invalid target build")
        return sorted(entries, key=lambda pair: (pair[1]["created"], pair[0].name), reverse=True)

    def states(self, job):
        return [state for _, state in self.entries(job)]

    def locate(self, jid, bid):
        from fastapi import HTTPException
        job, meta = self.job(jid)
        if re.fullmatch("[a-f0-9]{32}", bid):
            root = job / "targets" / bid
            try:
                return root, self.state(root), meta
            except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
                logging.warning("Skipping invalid target build")
        raise HTTPException(404, "Build not found")

    def recover(self, base):
        with self.lock:
            if not base.is_dir():
                return
            for job in base.iterdir():
                if job.is_symlink() or not job.is_dir() or not re.fullmatch("[A-Za-z0-9-]+", job.name):
                    continue
                targets = job / "targets"
                if targets.is_symlink():
                    logging.warning("Skipping linked target storage")
                    continue
                if not targets.is_dir():
                    continue
                for path in targets.glob(".stage-*"):
                    if not path.is_symlink():
                        shutil.rmtree(path, ignore_errors=True)
                for root, state in self.entries(job):
                    if read_state(root)["state"] in ACTIVE:
                        shutil.rmtree(root / ".work", ignore_errors=True)
                        try:
                            fail(root, state, "interrupted", "Portal restarted during build")
                        except OSError:
                            logging.warning("Could not recover target build")

    def warm(self, base):
        """Read the guidelines and the contours of finished jobs, newest first, before somebody opens Targets."""
        try:
            sources = [s for p in protocols(self.data) for s in p["model_sources"]]
            jobs = sorted((p for p in base.iterdir() if (p / "job.json").is_file()), key=lambda p: p.name, reverse=True)
        except Exception:
            logging.warning("Could not read the guidelines in advance")
            return
        for path in jobs:
            try:
                job, wanted = self.job(path.name)[0], [dict(s) for s in sources]
                use_job_models(job, wanted)
                inventory(job, wanted)
            except Exception:
                continue  # Unfinished, deleted or unreadable. A request reports the reason.

    def finish_process(self, root):
        """Reap the group and its log writer once, serialized with deletion."""
        process = self.running.get(root)
        if process is not None:
            stop(process)
            self.running[root] = None
        reader = self.readers.pop(root, None)
        if reader is not None:
            reader.join()

    def cancel(self, job):
        """Caller holds lock until it has removed or detached the parent."""
        for root in list(self.pending):
            if root.parent.parent == job:
                self.pending.pop(root).cancel()
        for root in list(self.running):
            if root.parent.parent == job:
                self.finish_process(root)
                self.running.pop(root)

    def shutdown(self):
        # Retain active state for startup recovery. Do not wait for a full queue on exit.
        with self.lock:
            jobs = {root.parent.parent for root in (*self.pending, *self.running)}
            for job in jobs:
                self.cancel(job)
        self.executor.shutdown(wait=True, cancel_futures=True)

    def enqueue(self, jid, case, spec, record, upload=None, confirmed_by=None, expected=None):
        from fastapi import HTTPException
        from viewer import contained
        job, _ = self.job(jid)
        digest = record.pop("plan_sha256", None)
        if expected is not None and digest != expected:
            raise HTTPException(409, "The plan changed after the preview. Preview it again.")
        selections = record.get("parameter_selections", {})
        if selections:
            import numpy as np
            try:
                grid, affine = retained(job)
            except (OSError, AttributeError, TypeError, ValueError):
                pass  # No usable series. Existing input checks handle missing images.
            else:
                extent = max(np.linalg.norm(affine[:3, :3], axis=0) * grid.shape)
                for key, value in selections.items():
                    unit = record["parameters"][key]["unit"]
                    if unit in ("mm", "cm") and value > extent / (10 if unit == "cm" else 1):
                        raise HTTPException(400, "The selected distance is larger than the image.")
        supplied = check_upload(job, upload, record, spec) if upload is not None else None
        failure = None
        if spec:
            sources = list(model_sources(spec["inputs"]))
            available_inputs(job, sources)
            failure = required_failure(spec, sources, supplied)
        with self.lock:
            job, meta = self.job(jid)
            if failure:
                raise HTTPException(409, failure)
            if spec and len(self.pending) >= self.queue_limit:
                raise HTTPException(429, "Target queue full")
            targets = contained(job, job / "targets")
            if not targets.exists():
                before = job.stat()
                targets.mkdir(mode=0o700)
                if "created" not in meta:
                    os.utime(job, ns=(before.st_atime_ns, before.st_mtime_ns))
            states = self.entries(job)
            victims = [path for path, state in reversed(states) if state["state"] not in ACTIVE]
            remove = max(0, len(states) + 1 - self.limit)
            if remove > len(victims):
                raise HTTPException(409, "All build slots are active")
            root = targets / secrets.token_hex(16)
            state = dict(id=root.name, plan_sha256=digest, expected_plan_sha256=expected,
                         created=time.time(), protocol_id=record["protocol_id"],
                         title=record["title"], state="queued" if spec else "complete", counts=counts(record),
                         **build_flags(record))
            if confirmed_by is not None:
                state["confirmed_by"] = confirmed_by
            with TemporaryDirectory(dir=targets, prefix=".stage-") as tmp:
                stage = Path(tmp)
                if supplied:
                    state["supplied_rtstruct"] = supplied
                    (stage / "supplied.dcm").write_bytes(upload)
                (stage / "clinical_facts.json").write_bytes(dumps(case))
                (stage / "target_plan.json").write_bytes(dumps(record))
                (stage / "build.log").touch()
                if spec:
                    (stage / "target_spec.json").write_bytes(dumps(spec))
                else:
                    (stage / "target_result.json").write_bytes(dumps(dict(
                        schema="rtsegmentator.target-result", schema_version="1.0", engine_version=__version__,
                        spec_sha256=None, structures=[], inputs={})))
                    package(stage, state, meta, self.show_quotes)
                write_state(stage, state)
                for victim in victims[:remove]:
                    discard(victim)
                replace_file(stage, root)
            if spec:
                self.pending[root] = self.executor.submit(self.run, root)
            return dict(id=root.name, state=state["state"])

    def run(self, root):
        from fastapi import HTTPException
        job = root.parent.parent
        work = root / ".work"
        with self.lock:
            if self.pending.pop(root, None) is None:
                return
            state = read_state(root)
            state["state"] = "running"
            write_state(root, state)
            self.running[root] = None
        try:
            _, meta = self.job(job.name)
            expiry = float(meta.get("created", job.stat().st_mtime)) + self.viewer.portal["RETENTION_HOURS"] * 3600
            spec = read_json(root / "target_spec.json")
            sources = list(model_sources(spec["inputs"]))
            files = inventory(job, sources, self.timeout)
            failure = required_failure(spec, sources, state.get("supplied_rtstruct"))
            if failure:
                state.update(state="failed", reason="input_failed", detail="Input unavailable",
                             input_kind=failure["kind"], task=failure["task"])
                return
            args = [self.python, BUILDER, "--spec", root / "target_spec.json", "--dicom", job / "input",
                    "--output-dir", work, "--report-input-failure"]
            if "supplied_rtstruct" in state:
                args.extend(["--rtstruct", root / "supplied.dcm"])
            for task, path in files.items():
                args.extend(["--model-rtstruct", f"{task}={path}"])
            try:
                with self.lock:
                    if root not in self.running:
                        return
                    self.job(job.name)
                    work.mkdir(mode=0o700)
                    output = subprocess.DEVNULL if "supplied_rtstruct" in state else subprocess.PIPE
                    process = subprocess.Popen(args, stdout=output, stderr=subprocess.STDOUT, **group_options(),
                                               env=self.viewer.portal["model_environment"]())
                    self.running[root] = process
                    if process.stdout:
                        log = (work / "build.log").open("w+b")
                        reader = Thread(target=bounded_log, args=(process.stdout, log, self.log_limit))
                        reader.start()
                        self.readers[root] = reader
                code = process.wait(timeout=min(self.timeout, max(0, expiry - time.time())))
            finally:
                with self.lock:
                    self.finish_process(root)
            if code and (work / "input_failure.json").is_file():
                kind, task = read_json(work / "input_failure.json")
                if (kind == "model_rtstruct" and task in files) or (kind, task) == ("supplied_rtstruct", "supplied"):
                    state.update(state="failed", reason="input_failed", detail="Input unreadable",
                                 input_kind=kind, task=task)
                    return
            if code:
                raise ValueError("Builder failed")
            with self.lock:
                if root not in self.running:
                    return
                for name in ("target_result.json", RT, RT + ".orientation.json"):
                    if (work / name).exists():
                        replace_file(work / name, root / name)
                package(root, state, meta, self.show_quotes)
                state["state"] = "complete"
        except (subprocess.TimeoutExpired, JobBusy):
            state.update(state="failed", reason="timeout", detail="Build exceeded time or retention limit")
        except HTTPException:
            state.update(state="failed", reason="ineligible", detail="Job no longer available")
        except Exception:
            # Never echo subprocess output, exception text or case data into HTTP or application logs.
            state.update(state="failed", reason="builder_failed", detail="Target construction or export failed")
        finally:
            with self.lock:
                if root in self.running:
                    self.running.pop(root)
                    if (work / "build.log").exists():
                        replace_file(work / "build.log", root / "build.log")
                    shutil.rmtree(work, ignore_errors=True)
                    write_state(root, state)

    def routes(self):
        from fastapi import Depends, HTTPException
        from fastapi.responses import StreamingResponse
        from starlette.background import BackgroundTask
        from target_http import build_body, clinical_facts
        base = "/jobs/{jid}/targets"

        @self.router.get("/guidelines/status")
        def status():
            return registry(self.data)[3]

        @self.router.get("/guidelines/protocols")
        def catalog():
            return public(list(protocols(self.data)), self.show_quotes)

        @self.router.get(base + "/protocols")
        def available(jid: str):
            job, _ = self.job(jid)
            items = catalog()
            sources = [s for p in items for s in p["model_sources"]]
            use_job_models(job, sources)
            available_inputs(job, sources)
            return items

        def resolve_case(jid, case, include_steps=False):
            job, meta = self.job(jid)
            try:
                return case, *plan(self.data, case, include_steps=include_steps, job=job, job_meta=meta)
            except (KeyError, ValueError, TypeError, RecursionError, OSError, OverflowError):
                raise HTTPException(400, "Invalid protocol or clinical facts") from None

        @self.router.post(base + "/plan")
        def preview(jid: str, case=Depends(clinical_facts), steps: bool = False):
            result = resolve_case(jid, case, steps)[2]
            return public(result, self.show_quotes)

        @self.router.post(base, status_code=202)
        def create(jid: str, body=Depends(build_body)):
            case, upload = body
            expected = None
            if isinstance(case, dict) and "expected_plan_sha256" in case:
                expected = case.pop("expected_plan_sha256")
                if not isinstance(expected, str):
                    raise HTTPException(409, "The plan changed after the preview. Preview it again.")
            name = None
            if isinstance(case, dict) and "confirmed_by" in case:
                name = case.pop("confirmed_by")
                if (not isinstance(name, str) or not name.strip() or len(name) > 200
                        or not name.isprintable()):
                    raise HTTPException(400, "Invalid confirmed_by")
            return self.enqueue(jid, *resolve_case(jid, case), upload=upload, confirmed_by=name, expected=expected)

        @self.router.get(base)
        def builds(jid: str):
            job, _ = self.job(jid)
            keys = ("id", "created", "protocol_id", "title", "state", "counts", "verification_status", "superseded")
            return [{k: s[k] for k in keys} for s in self.states(job)]

        @self.router.get(base + "/{bid}")
        def detail(jid: str, bid: str):
            with self.lock:
                root, state, _ = self.locate(jid, bid)
                state.pop("show_quotes", None)
                state.pop("rois", None)
                state.update(queue_position=list(self.pending).index(root) + 1 if root in self.pending else None,
                             facts=read_json(root / "clinical_facts.json"), plan=read_json(root / "target_plan.json"))
                if state.get("plan_sha256"):
                    state["plan"]["plan_sha256"] = state["plan_sha256"]
                if state["state"] == "complete":
                    state["structures"] = list(summaries(read_json(root / "target_result.json")))
                return public(state, self.show_quotes)

        @self.router.get(base + "/{bid}/download")
        def download(jid: str, bid: str):
            with self.lock:
                root, state, meta = self.locate(jid, bid)
                if state["state"] != "complete":
                    raise HTTPException(409, "Build is not complete")
                if state.get("show_quotes") != self.show_quotes:
                    state.pop("show_quotes", None)
                    write_state(root, state)
                    package(root, state, meta, self.show_quotes)
                    write_state(root, state)
                handle = (root / "targets.zip").open("rb")
            return StreamingResponse(iter(lambda: handle.read(1024 * 1024), b""), media_type="application/zip",
                                     headers={"Content-Disposition": 'attachment; filename="targets.zip"',
                                              "Cache-Control": "private, no-store"},
                                     background=BackgroundTask(handle.close))

        @self.router.delete(base + "/{bid}")
        def remove(jid: str, bid: str):
            with self.lock:
                root, state, _ = self.locate(jid, bid)
                if state["state"] in ACTIVE:
                    raise HTTPException(409, "Build is queued or running")
                discard(root)
                return {"deleted": bid}

    def overlays(self, job):
        with self.lock:
            for root, state in self.entries(job):
                path = root / RT
                if state["state"] == "complete" and path.is_file():
                    label = state["title"] + " " + utc_iso(state["created"])
                    status = state["verification_status"]
                    if status != "verified":
                        label += f" · Protocol not verified ({status})"
                    if state["superseded"]:
                        label += " · Source superseded"
                    yield path, (state["id"], label, state.get("rois", {}))
