"""Where the desktop app runs its models: on this computer, on the user's own compute server or on Google Colab.

The server modes do not use this module. local_runtime, compute_client and colab_backend are imported on first use.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from platform_support import read_text
from portal_llm import config_dir, write_private

logger = logging.getLogger(__name__)

DEFAULTS = {"backend": "auto", "gpu": "T4", "colab_consent": None}
GPUS = ("T4", "L4", "A100")
PLACES = {"local": "this computer", "server": "your compute server", "colab": "Google Colab"}  # in the automatic order
PAGE = "/#compute"
SERVER_GUIDE = "https://kstawiski.github.io/rtsegmentator/compute-server/"
# TotalSegmentator 2.18 tasks whose weights need a licence key. The installed runtime replaces this list.
LICENSED_TASKS = frozenset({
    "heartchambers_highres", "appendicular_bones", "appendicular_bones_mr", "tissue_types", "tissue_types_mr",
    "tissue_4_types", "face", "face_mr", "brain_structures", "thigh_shoulder_muscles", "thigh_shoulder_muscles_mr",
    "coronary_arteries", "coronary_arteries_LEGACY", "aortic_sinuses", "renal_arteries", "aorta_annulus",
    "aortic_dissection", "pulmonary_artery_landmarks"})
# Tasks of the same version without a key that the older built-in list of the server does not name.
NEW_TASKS = ("abdominal_muscles", "craniofacial_structures", "teeth")
# A new version asks every user again.
CONSENT = {
    "version": 1,
    "points": [
        "The images of every job that runs on Google Colab are uploaded to Google. The app first removes the DICOM "
        "attributes that identify the patient, such as name, patient number and birth date. It puts them back into "
        "the finished contours on this computer.",
        "The pictures themselves are not changed. Text that is burned into an image and the face in a head scan "
        "are uploaded and can still identify a person. So can an overlay that an older scanner stored inside the "
        "pixel data. The app sends it too and does not show it.",
        "Google processes the images in your own Google account and under the terms you have with Google.",
        "Google Colab can cost money. A session uses compute units from your account until it ends. The app ends "
        "its session when the job ends.",
        "You need the right to send these images to Google. Ask your institution if you are not sure.",
    ],
}
MEMORY_MARKERS = ("mps backend out of memory", "defaultcpuallocator: can't allocate memory",
                  "defaultcpuallocator: not enough memory", "numpy.core._exceptions._arraymemoryerror",
                  "numpy._core._exceptions._arraymemoryerror", "\nmemoryerror")
# Fields of job.json that belong to the job lifecycle. Progress reports from other places never change them.
PROTECTED = frozenset({"id", "created", "models", "completed_models", "empty_models", "task_backends", "input_manifest",
                       "series", "error", "execution_backend", "cancel_requested", "queue_sequence", "task_timings"})


class NoBackend(RuntimeError):
    """No place can run these models. The message says what the user can do."""


class ComputeRefused(HTTPException):
    def __init__(self, message):
        super().__init__(409, str(message))


class Choice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    backend: Literal["auto", "local", "server", "colab"] | None = None
    gpu: str | None = Field(None, max_length=20)


class Install(BaseModel):
    model_config = ConfigDict(extra="forbid")
    device: Literal["gpu", "mps", "cpu"] | None = None


class Code(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str = Field(min_length=1, max_length=2000)


class Consent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    accepted: bool
    version: int | None = None


class Address(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str = ""  # An error of the validation would quote the key, so connect() checks both.
    key: str = ""


def same_site(request: Request):
    """A web page open in the browser must not install, sign in or accept anything for the user."""
    origin = request.headers.get("origin")
    if (request.headers.get("sec-fetch-site", "none") not in {"same-origin", "none"}
            or origin and urlsplit(origin).netloc != request.headers.get("host")):
        raise HTTPException(403, "This request came from another web site.")


async def refused(request, exc):
    return JSONResponse({"detail": exc.detail, "code": "compute", "link": PAGE}, status_code=exc.status_code)


def joined(names, word="and"):
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + f" {word} " + names[-1]


def capital(text):
    return text[0].upper() + text[1:]


class ComputeService:
    """The live app namespace supplies the job helpers, as it does for the viewer."""

    def __init__(self, portal, data):
        self.portal = portal
        self.root = config_dir(data)
        self.path = self.root / "compute.json"
        self.app_root = Path(os.environ.get("RTSEG_APP_ROOT", Path(__file__).resolve().parent))
        self.guard = threading.RLock()
        self.stale_lock = threading.Lock()
        self.stale_checked = False
        self.active = {}  # the backend in use now, mapped to its job
        self.removing = False
        self.generation = 0
        self._runtime = self._account = self._server = None
        self.router = APIRouter(prefix="/api/v1/compute", tags=["compute"], dependencies=[Depends(same_site)])
        self.routes()

    @property
    def runtime(self):
        with self.guard:
            if self._runtime is None:
                from local_runtime import LocalRuntime
                self._runtime = LocalRuntime(self.root / "runtime", self.app_root)
            return self._runtime

    @property
    def account(self):
        with self.guard:
            if self._account is None:
                from colab_backend import ColabAccount
                self._account = ColabAccount(self.root / "colab")
            return self._account

    @property
    def server(self):
        with self.guard:
            if self._server is None:
                from compute_client import ComputeServer
                self._server = ComputeServer(self.root / "compute-server.json")
            return self._server

    # Settings -----------------------------------------------------------------------------
    def settings(self):
        try:
            stored = json.loads(read_text(self.path))
        except (OSError, ValueError):
            stored = {}
        settings = {**DEFAULTS, **{key: stored[key] for key in DEFAULTS if isinstance(stored, dict) and key in stored}}
        if settings["backend"] not in {"auto", *PLACES}:
            settings["backend"] = "auto"
        if settings["gpu"] not in GPUS:
            settings["gpu"] = DEFAULTS["gpu"]
        return settings

    def save(self, **changes):
        with self.guard:
            try:
                write_private(self.path, {**self.settings(), **changes})
            except OSError as exc:
                raise HTTPException(500, f"The app could not save its settings ({exc.strerror}).") from None

    def consented(self):
        consent = self.settings()["colab_consent"]
        return isinstance(consent, dict) and consent.get("version") == CONSENT["version"]

    # Choice -------------------------------------------------------------------------------
    def totalsegmentator(self, task):
        return task not in self.portal["EXTERNAL_TASKS"] and task not in self.portal["INFORMATIONAL_MODELS"]

    def colab_supports(self, task):
        from colab_backend import supported_tasks
        supported = supported_tasks()
        return bool(supported(task)) if callable(supported) else task in supported

    def supports(self, backend, task):
        if backend == "local":
            return self.totalsegmentator(task)
        if backend == "server" and (offered := self.server.status()["tasks"]):
            return task in offered
        return self.colab_supports(task)  # A server that has not answered yet should run the same models.

    def unsupported(self, backend, tasks):
        missing = [task for task in tasks if not self.supports(backend, task)]
        return f"{joined(missing)} cannot run on {PLACES[backend]}." if missing else None

    def local_problem(self, tasks=(), *, insist=False):
        """Why the local models cannot take a job, or None. insist: the user chose this computer."""
        if self.removing:
            return "The local models are being removed."
        state = self.runtime.status()["state"]
        hardware = self.runtime.hardware()
        if state == "ready" and (insist or hardware["capable"]):
            return self.unsupported("local", tasks)
        if state == "installing":
            return "The local models are still being set up."
        if not hardware["capable"]:
            return hardware["reason"]
        return {"failed": "The setup of the local models failed.",
                "outdated": "The local models need an update."}.get(state, "The local models are not set up.")

    def colab_problem(self, tasks=()):
        connected = self.account.status()["connected"]
        if not connected or not self.consented():
            return ("Google Colab is not connected." if not connected
                    else "You have not accepted the conditions for Google Colab.")
        return self.unsupported("colab", tasks)

    def server_problem(self, tasks=(), *, fresh=False):
        """fresh: ask the server now. Otherwise the last answer counts, so that no page waits for it."""
        state = self.server.status(fresh=fresh)
        if not state["connected"]:
            return "No compute server is connected."
        return state["problem"] or self.unsupported("server", tasks)

    def problem(self, place, tasks=(), *, fresh=False):
        """Why this place cannot take a job, or None."""
        if place == "local":
            return self.local_problem(tasks, insist=self.settings()["backend"] == "local")
        return self.server_problem(tasks, fresh=fresh) if place == "server" else self.colab_problem(tasks)

    def places(self):
        """The places that the user allows, in the order in which the app tries them."""
        setting = self.settings()["backend"]
        return list(PLACES) if setting == "auto" else [setting]

    def choose(self, tasks=(), where=" on the Compute page", fresh=False):
        """(place, sentence) for the next job, or NoBackend with what to do."""
        problems = {}
        for place in self.places():
            problems[place] = self.problem(place, tasks, fresh=fresh)
            if problems[place] is None:
                return place, self.announce(place, tasks, problems)
            if place == "server" and self.server.status()["checking"]:
                break  # Its answer decides, and it comes in a moment.
        raise NoBackend(self.advise(problems, where))

    def announce(self, place, tasks, problems):
        """Where the next job runs, why not in an earlier place, and where it can go instead."""
        text = [f"The next job runs on {PLACES[place]}"]
        if place == "local":
            hardware = self.runtime.hardware()
            device = self.runtime.status().get("device") or hardware["device"]
            name = (hardware.get("gpu") or {}).get("name") if device != "cpu" else None
            slow = " It uses the processor, which is slow." if device == "cpu" else ""
            return f"{text[0]}{f' with {name}' if name else ''}.{slow}"
        local = problems.get("local")
        if place == "server":
            name = (self.server.status()["gpu"] or {}).get("name")
            text[0] += f" with {name}." if name else "."
            # "No NVIDIA graphics card was found" would sound as if it were about the server.
            text.append(local if not local or self.runtime.hardware()["capable"] else "This computer cannot run the models.")
            if "colab" in self.places() and self.colab_problem(tasks) is None:
                text.append("If the server does not answer, the job runs on Google Colab.")
        else:
            gpu = self.settings()["gpu"]
            text[0] += f" with {'a' if gpu == 'T4' else 'an'} {gpu} GPU."
            text += [local, problems.get("server") if self.server.status()["connected"] else None]
        return " ".join(filter(None, text))

    def advise(self, problems, where):
        """What is missing and what the user can do."""
        setting, server, connected = self.settings()["backend"], self.server.status(), self.account.status()["connected"]
        if server["checking"] and "server" in problems:
            return problems["server"]
        if setting == "server":
            step = "connect it again with its new key" if "access key" in (server["problem"] or "") else "try again later"
            steps = [step if server["problem"] else None if server["connected"] else "connect a server", "choose another place"]
        elif setting != "auto":
            steps = ["finish the setup", "choose another place"]
        else:
            capable = self.runtime.hardware()["capable"]
            missing = [name for name, there in (("a compute server", server["connected"]), ("Google Colab", connected)) if not there]
            steps = ["set up the local models" if capable else None, f"connect {joined(missing, 'or')}" if missing else None,
                     "accept the conditions for Google Colab" if connected and not self.consented() else None,
                     "choose this computer to try it anyway" if not capable and self.runtime.status()["state"] == "ready" else None]
            if not server["connected"]:
                del problems["server"]
        steps = ", or ".join(filter(None, steps))
        return " ".join([*dict.fromkeys(problems.values()), f"{capital(steps)}{where}." if steps else "Try again later."])

    def require(self, tasks):
        """Refuse a job that could not run, before any of its files are moved."""
        try:
            return self.choose(tasks, fresh=True)[0]
        except NoBackend as exc:
            raise ComputeRefused(exc) from None

    def effective(self):
        try:
            backend, text = self.choose(where="")
            return {"backend": backend, "text": text}
        except NoBackend as exc:
            return {"backend": None, "text": str(exc)}

    def health(self):
        """(a job can run now, header text)."""
        backend = self.effective()["backend"]
        if backend is None:
            checking = "server" in self.places() and self.server.status()["checking"]
            return False, "Checking your compute server…" if checking else "Models cannot run yet. Open Compute."
        name = self.settings()["gpu"] if backend == "colab" else (
            (self.runtime.hardware() if backend == "local" else self.server.status()).get("gpu") or {}).get("name")
        return True, f"Next job: {PLACES[backend]}{f' ({name})' if name else ''}"

    # Catalogue ----------------------------------------------------------------------------
    def catalog_key(self):
        """Changes whenever another set of models becomes available."""
        try:
            server = self.server.status()
            return (self.generation, self.settings()["backend"], self.runtime.status()["state"],
                    self.account.status()["connected"], self.consented(), server["connected"], server["problem"] is None,
                    tuple(server["tasks"]))
        except Exception:
            logger.exception("Could not read the compute state")
            return None

    def run_python(self, code):
        """Ask the installed runtime. Raises when there is none, and the built-in task list is used."""
        python = self.runtime.python()
        if python is None:
            raise RuntimeError("The local models are not set up")
        return subprocess.run([str(python), "-c", code], capture_output=True, text=True, timeout=60, check=True,
                              env={**self.portal["model_environment"](), **self.runtime.environment()},
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def gate(self, catalog):
        """Keep every model visible and say why one cannot be selected."""
        allowed = self.places()
        usable = [place for place in allowed if self.problem(place) is None]
        for item in catalog:
            blocked = item.pop("blocked_status", None)
            item.pop("requires_preflight", None)
            if blocked or not item.get("enabled"):
                item.update(enabled=False, status=blocked or item.get("status", "unavailable"))
                continue
            name, anatomy = item["name"], self.totalsegmentator(item["name"])
            # Before any setup these tasks stay selectable. Starting a job then says what is missing.
            if not item.get("licensed") and any(self.supports(place, name) for place in usable or (allowed if anatomy else [])):
                continue
            if item.get("licensed"):
                status, note = "license_key_required", "Needs a TotalSegmentator licence key. The desktop app cannot use one."
            elif able := [place for place in PLACES if self.supports(place, name)]:
                status = "local_models_required" if anatomy else "google_colab_required"
                note = f"Runs on {joined((PLACES[place] for place in able), 'or')} only. Set it up on the Compute page."
            else:
                status, note = "server_installation_required", "Needs an RTsegmentator server. The desktop app does not include it."
            item.update(enabled=False, status=status, status_note=note)

    # Jobs ---------------------------------------------------------------------------------
    @contextmanager
    def using(self, backend, job):
        """Hold a backend for one job, so that it is not removed or signed out meanwhile."""
        with self.guard:
            if backend == "local" and self.removing:
                raise NoBackend("The local models are being removed. Open the Compute page to set them up again.")
            self.active[backend] = job
        try:
            yield
        finally:
            with self.guard:
                self.active.pop(backend, None)

    def settled(self, job, data):
        """Tasks with a verified result, or with a recorded empty prediction."""
        empty = data.get("empty_models", [])
        return [task for task in data.get("completed_models", [])
                if task in empty or self.portal["task_result"](job, task).is_file()]

    def record(self, job, task, backend, *, empty=False):
        data = self.portal["metadata"](job)
        add = lambda key: list(dict.fromkeys([*data.get(key, []), task]))
        self.portal["save_metadata"](
            job, completed_models=add("completed_models"), **({"empty_models": add("empty_models")} if empty else {}),
            task_backends={**data.get("task_backends", {}), task: backend})

    def reset_for_retry(self, job, data):
        """Keep finished models. Local time and Colab units are the user's own."""
        self.portal["clear_staging"](job)
        settled = self.settled(job, data)
        for task in data["models"]:
            if task not in settled:
                self.portal["reset_task_output"](job, task)
        return settled

    def run_job(self, job, tasks):
        """Run what is missing. Returns the tasks that found no structures."""
        p = self.portal
        data = p["metadata"](job)
        settled = self.settled(job, data)
        remaining = [task for task in tasks if task not in settled]
        place, note = None, ""
        if remaining and data.get("fallback_reason") == "gpu_oom":
            # After a restart the rest of this job goes elsewhere without running out of memory here again.
            before = data.get("execution_backend")
            place, _ = self.elsewhere(remaining, before)
            note = data.get("compute_note", "") if place else ""
            if place and place != before:
                note += f" {joined(remaining)} moved to {PLACES[place]}."
        elif data.get("fallback_reason") == "gpu_oom":
            note = data.get("compute_note", "")
        p["save_metadata"](job, postprocess_notes=[note] if note else [], compute_note=note)
        if remaining:
            place = place or self.choose(remaining, fresh=True)[0]
            if place == "local":
                remaining, place = self.run_local(job, tasks, remaining)
            if remaining:
                self.run_remote(place, job, remaining)
        data = p["metadata"](job)
        empty = [task for task in tasks if task in data.get("empty_models", [])]
        source = p["crop_model"](tasks)
        if "prostate_sbrt_crop" in data.get("postprocess", []) and source:
            if source in empty:
                p["note_prostate_not_cropped"](job, f"{source} found no structures; no prostate ROI with contours")
            else:
                p["postprocess_prostate_crop"](job)
        return empty

    def local_command(self, job, task):
        python = self.runtime.python()
        if python is None:
            raise NoBackend("The local models are no longer available. Open the Compute page to set them up again.")
        environment = {"RTSEG_APP_ROOT": str(self.app_root), **self.runtime.environment()}
        return [str(python), str(self.app_root / "run_task.py"), str(job), task], environment

    def elsewhere(self, tasks, first=None):
        """(place, None) for tasks that do not fit into the memory of this computer, or (None, why not)."""
        problems = []
        for place in sorted(self.places(), key=lambda place: place != first):
            if place == "local":
                continue
            problem = self.problem(place, tasks, fresh=True)
            if problem is None:
                return place, None
            problems.append(problem)
        return None, " ".join(problems) or "The Compute page is set to this computer only."

    def run_local(self, job, tasks, remaining):
        """Run on this computer. After an out-of-memory error, returns the tasks that are left and their new place."""
        p = self.portal
        with self.using("local", job):
            p["save_metadata"](job, status="processing", detail="Starting on this computer", progress=None,
                               execution_backend="local")
            for position, task in enumerate(remaining):
                p["check_stop"](job)
                p["reset_task_output"](job, task)
                try:
                    p["run_local_task"](job, task, tasks.index(task) + 1, len(tasks))
                except Exception as exc:
                    p["check_stop"](job)
                    if p["is_empty_prediction"](exc):
                        self.record(job, task, "local", empty=True)
                        continue
                    if not self.out_of_memory(exc):
                        raise
                    left = remaining[position:]
                    place, problem = self.elsewhere(left)
                    if problem:
                        raise RuntimeError(f"This computer ran out of memory during {task}. {problem} Close other programs "
                                           "and retry, or choose another place on the Compute page.\n\n" + str(exc)) from exc
                    note = (f"This computer ran out of memory during {task}. "
                            f"{joined(left)} moved to {PLACES[place]}.")
                    p["save_metadata"](job, fallback_reason="gpu_oom", execution_backend=place, compute_note=note,
                                       postprocess_notes=[note])
                    return left, place
                self.record(job, task, "local")
        return [], None

    def out_of_memory(self, exc):
        return self.portal["is_gpu_oom"](exc) or any(marker in str(exc).lower() for marker in MEMORY_MARKERS)

    def run_remote(self, place, job, tasks):
        """Run all tasks in one Colab session or as one job of the compute server."""
        import colab_backend
        p, name = self.portal, PLACES[place]
        stop = p["job_stop"](job)
        if place == "colab":
            self.release_stale()
        with self.using(place, job):
            # withdraw() reads self.active, so a consent withdrawn after this check stops the job.
            problem = self.problem(place, tasks, fresh=True)
            if problem:
                raise NoBackend(f"{problem} Open the Compute page, then retry the job.")
            p["check_stop"](job)
            for task in tasks:
                p["reset_task_output"](job, task)
            p["save_metadata"](job, status="transferring", detail="Starting a Google Colab session" if place == "colab" else
                               f"Connecting to {name}", progress=None,
                               execution_backend=place, current_task=None, task_remote=True, stage=None,
                               stage_key=None, stage_done=None, stage_total=None, stall_warning=False,
                               total_bytes=None, transferred_bytes=None, last_activity=time.time())
            reported, failures = set(), {}

            def report(detail, progress=None, **fields):
                changes = {key: value for key, value in fields.items() if key not in PROTECTED}
                if changes.get("status", "processing") not in p["ACTIVE_JOB_STATUSES"]:
                    del changes["status"]
                task = changes.get("current_task")
                timings = p["metadata"](job).get("task_timings", {})
                if task in tasks and timings.get(task, {}).get("status") != "running":
                    changes["task_timings"] = {**timings, task: {"started": time.time(), "attempts": 1, "status": "running"}}
                p["save_metadata"](job, **{"status": "processing", "last_activity": time.time(), **changes,
                                           "detail": detail, "progress": progress})

            def on_result(task, outcome, message=""):
                if task not in tasks:
                    return
                if outcome == "done" and not p["task_result"](job, task).is_file():
                    outcome, message = "failed", "No result file came back."
                reported.add(task)
                timing = p["metadata"](job).get("task_timings", {}).get(task, {})
                if timing.get("status") == "running":
                    p["finish_task_timing"](job, task, "failed" if outcome == "failed" else "done")
                if outcome == "failed":
                    failures[task] = message or "The model failed."
                    p["reset_task_output"](job, task)
                else:
                    failures.pop(task, None)
                    self.record(job, task, place, empty=outcome == "empty")

            try:
                if place == "colab":
                    colab_backend.run_tasks(job, list(tasks), account=self.account, app_root=self.app_root,
                                            gpu=self.settings()["gpu"], report=report, on_result=on_result, stop=stop)
                else:
                    import compute_client
                    compute_client.run_tasks(job, list(tasks), server=self.server, report=report, on_result=on_result, stop=stop)
            except colab_backend.ColabError as exc:
                p["check_stop"](job)
                advice = " Open the Compute page, then retry the job." if exc.code in {"not_signed_in", "consent"} else ""
                named = place == "server" and name in str(exc).lower()
                raise RuntimeError(f"{'' if named else capital(name) + ': '}{exc}{advice}") from exc
            missing = [task for task in tasks if task not in reported]
            if missing:
                p["check_stop"](job)
                failures.update(dict.fromkeys(missing, f"{capital(name)} returned no result."))
            if failures:
                full = f"{capital(name)} ran out of memory. " + (
                    "Close other programs there, or choose" if place == "server" else "Choose a larger GPU or") + " another place on the Compute page."
                raise RuntimeError("\n".join(f"{task} failed on {name}. " + (f"{full}\n\n" if self.out_of_memory(message) else "")
                                             + message for task, message in failures.items()))

    def release_stale(self):
        """End sessions that an earlier run of the app left behind. They use compute units until they end."""
        with self.stale_lock:
            if self.stale_checked or "colab" in self.active:
                return
            try:
                if not self.account.status()["connected"]:
                    return
                from colab_backend import release_stale
                release_stale(self.account)
                self.stale_checked = True
            except Exception:
                logger.warning("Could not check for earlier Google Colab sessions. The next job tries again.", exc_info=True)

    def startup(self):
        threading.Thread(target=self.release_stale, name="colab-release", daemon=True).start()
        self.server.refresh()  # It also deletes jobs that an earlier run left there.

    # Page ---------------------------------------------------------------------------------
    def snapshot(self):
        settings = self.settings()
        consent = settings["colab_consent"] if self.consented() else None
        with self.guard:
            active = {backend: job.name for backend, job in self.active.items()}
        return {"hardware": self.runtime.hardware(), "runtime": self.runtime.status(), "account": self.account.status(),
                "server": {"guide": SERVER_GUIDE, **{key: value for key, value in self.server.status().items() if key != "tasks"}},
                "settings": {"backend": settings["backend"], "gpu": settings["gpu"]}, "gpus": list(GPUS),
                "consent": {**CONSENT, "accepted": consent is not None, "accepted_at": (consent or {}).get("accepted_at")},
                "effective": self.effective(), "active": active}

    def idle(self, backend, action):
        if backend in self.active:
            raise HTTPException(409, f"A job is running on {PLACES[backend]}. Wait for it to finish or cancel it, then {action}.")

    def routes(self):
        r = self.router

        def busy(function, *args):
            from local_runtime import RuntimeBusy
            try:
                function(*args)
            except RuntimeBusy as exc:
                raise HTTPException(409, str(exc) or "The local models are being set up.") from None

        def answered(function, *args):
            from colab_backend import ColabError
            try:
                return function(*args)
            except ColabError as exc:
                raise HTTPException({"network": 502, "busy": 409}.get(exc.code, 400), str(exc)) from None

        @r.get("")
        def compute():
            return self.snapshot()

        @r.put("")
        def choose(body: Choice):
            if body.gpu is not None and body.gpu not in GPUS:
                raise HTTPException(400, f"Choose one of these GPU types: {', '.join(GPUS)}.")
            self.save(**body.model_dump(exclude_none=True))
            return self.snapshot()

        @r.post("/runtime", status_code=202)
        def install(body: Install | None = None):
            with self.guard:
                self.idle("local", "set up the local models")
                self.generation += 1
                busy(self.runtime.install, body.device if body else None)
            return self.snapshot()

        @r.delete("/runtime")
        def remove():
            with self.guard:
                self.idle("local", "remove the local models")
                self.removing = True
                self.generation += 1
            try:  # Deleting several gigabytes takes a while, so the lock is free meanwhile.
                busy(self.runtime.remove)
            finally:
                self.removing = False
            return self.snapshot()

        @r.post("/runtime/cancel")
        def cancel():
            self.runtime.cancel()
            return self.snapshot()

        @r.put("/server")
        def connect_server(body: Address):
            with self.guard:
                self.idle("server", "connect another server")
            answered(self.server.connect, body.url, body.key)
            return self.snapshot()

        @r.delete("/server")
        def disconnect_server():
            with self.guard:
                self.idle("server", "disconnect it")
                self.server.disconnect()
            return self.snapshot()

        @r.post("/colab/sign-in")
        def sign_in():
            return {"url": answered(self.account.begin_sign_in)["url"]}

        @r.post("/colab/sign-in/complete")
        def complete(body: Code):
            answered(self.account.finish_sign_in, body.code.strip())
            self.startup()
            return self.snapshot()

        @r.post("/colab/sign-out")
        def sign_out():
            with self.guard:
                self.idle("colab", "disconnect the account")
                answered(self.account.sign_out)
            return self.snapshot()

        @r.post("/colab/consent")
        def consent(body: Consent):
            if not body.accepted:
                self.withdraw()
            elif body.version not in (None, CONSENT["version"]):
                raise HTTPException(409, "The conditions have changed. Read them again.")
            else:
                self.save(colab_consent={"version": CONSENT["version"],
                                         "accepted_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")})
            return self.snapshot()

        @r.get("/colab/usage")
        def usage():
            if not self.account.status()["connected"]:
                raise HTTPException(409, "Google Colab is not connected.")
            return {"usage": answered(self.account.usage)}

    def withdraw(self):
        """End the consent and the upload or session it allowed."""
        with self.guard:
            self.save(colab_consent=None)
            job = self.active.get("colab")
        if job is not None:
            self.portal["request_stop"](job, "You withdrew the consent to use Google Colab.")
