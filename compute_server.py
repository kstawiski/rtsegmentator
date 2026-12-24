"""Run TotalSegmentator for the RTsegmentator desktop app on a computer with a GPU. See docs/compute-server.md.

The app removes the identity from the images, sends them in parts, asks for the state and collects the results, as it
does with Google Colab. compute_job.py does the work, one job at a time. Jobs live only as long as this program.
"""
from __future__ import annotations

import errno
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import APIRouter, Depends, FastAPI, Request, Response
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from colab_backend import TASKS
from colab_vm_worker import PART_BYTES, read_json, status, write_json
from compute_job import APP_ROOT, DISK_FULL, MAX_BYTES, RESERVE_BYTES, check_machine
from platform_support import process_identity
from rtseg_version import __version__

logger = logging.getLogger("rtsegmentator.compute")
ABANDONED_SECONDS = 2 * 3600
CHECK_SECONDS = 60
MAX_JSON_BYTES = 1024 ** 2
KEY_LENGTH = 20
UNKNOWN_JOB = "Your compute server no longer has this job, for example because it was restarted. Retry the job."


class Refused(Exception):
    def __init__(self, status, code, detail):
        super().__init__(detail)
        self.status, self.code = status, code


def access_key(data):
    """The key of the administrator, or a random one that the first start stores."""
    key = os.environ.pop("RTSEG_COMPUTE_KEY", "")  # The programs that the server starts do not get it.
    if key:
        if not re.fullmatch(r"[!-~]{%d,}" % KEY_LENGTH, key):
            sys.exit(f"RTSEG_COMPUTE_KEY needs at least {KEY_LENGTH} characters: letters, digits and signs without spaces.")
        return key
    path = data / "access-key"
    key = path.read_text().strip() if path.is_file() else ""
    if len(key) < KEY_LENGTH:
        key = secrets.token_urlsafe(32)
        write_private_text(path, key + "\n")
    return key


def write_private_text(path, text):
    """The file is never readable by others and never half written."""
    incoming = path.with_name(f".{path.name}")
    incoming.unlink(missing_ok=True)
    with os.fdopen(os.open(incoming, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
        file.write(text)
    incoming.replace(path)


def checked_manifest(content):
    try:
        manifest = json.loads(content)
        parts, tasks = manifest["parts"], manifest["tasks"]
        valid = (type(parts) is type(tasks) is list and parts and 0 < len(tasks) == len(set(tasks)) and all(
            set(part) == {"name", "size", "sha256"} and part["name"] == f"part-{index:05d}" and type(part["size"]) is int
            and 0 < part["size"] <= PART_BYTES for index, part in enumerate(parts))
            and all(re.fullmatch(r"[0-9a-f]{64}", value) for value in [manifest["sha256"], *(part["sha256"] for part in parts)])
            and all(re.fullmatch(r"[A-Za-z0-9_]{1,64}", task) for task in tasks))
    except (ValueError, KeyError, TypeError, RecursionError):
        valid = False
    if not valid:
        raise Refused(400, "input", "The description of the job is not valid.")
    unknown = sorted(set(tasks) - TASKS)
    if unknown:
        raise Refused(400, "input", f"The compute server does not know these models: {', '.join(unknown)}. "
                                    "Its administrator has to update it.")
    if sum(part["size"] for part in parts) > MAX_BYTES:
        raise Refused(413, "too_large", f"The images are too large. The compute server accepts {MAX_BYTES // 1024 ** 3} GB for one job.")
    return {"parts": parts, "sha256": manifest["sha256"], "tasks": tasks}


def processes(marker):
    """Processes with this text in their environment. The children of a job inherit it, also when their parent has ended."""
    found = set()
    for name in filter(str.isdigit, os.listdir("/proc")):
        try:
            if marker.encode() in Path(f"/proc/{name}/environ").read_bytes():
                found.add(int(name))
        except OSError:
            pass
    return found


class Job:
    def __init__(self, root, manifest):
        self.root, self.manifest = root, manifest
        self.parts = {part["name"]: part for part in manifest["parts"]}
        self.size = sum(part["size"] for part in manifest["parts"])
        self.contact, self.started, self.process = time.monotonic(), False, None

    def __str__(self):
        return f"Job {self.root.name[:8]}"

    def launch(self):
        with open(self.root / "worker.log", "ab") as log:
            self.process = subprocess.Popen([sys.executable, "-u", str(APP_ROOT / "compute_job.py"), str(self.root)],
                                            env={**os.environ, "RTSEG_COMPUTE_JOB": str(self.root)},
                                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                            start_new_session=True)
        logger.info("%s started: %s", self, ", ".join(self.manifest["tasks"]))

    def running(self):
        return self.process is not None and self.process.poll() is None

    def summary(self):
        state = read_json(self.root / "state.json") or {}
        tasks = [f"{task} {record['status']}" for task, record in state.get("tasks", {}).items()]
        return ", ".join([state.get("phase", "not started"), *tasks, *filter(None, [state.get("error")])])

    def kill(self):
        """End every process of the job. A process gives its GPU memory back before it disappears or is a zombie."""
        ended, deadline = set(), time.monotonic() + 60
        while time.monotonic() < deadline:
            found = processes(f"RTSEG_COMPUTE_JOB={self.root}")
            for pid in found:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            ended |= found
            if self.process is not None:
                self.process.poll()
            if not found and all((process_identity(pid) or "Z")[0] == "Z" for pid in ended):
                return
            time.sleep(0.05)
        logger.warning("%s left a process that does not end", self)


class Server:
    """The jobs. Requests hold the lock for short file work only, so none of them meets a job that is being deleted."""

    def __init__(self, data):
        self.folder = data / "jobs"
        self.jobs, self.waiting, self.current = {}, [], None
        self.lock, self.stopping = threading.Lock(), threading.Event()
        self.gpu, self.problem, self.checked = None, "The compute server is still starting. Try again in a minute.", None
        shutil.rmtree(self.folder, ignore_errors=True)
        self.folder.mkdir(exist_ok=True)
        self.thread = threading.Thread(target=self.work, name="compute-jobs", daemon=True)

    # Work, in a thread of its own ----------------------------------------------------------
    def work(self):
        while not self.stopping.wait(0.2):
            try:
                if self.checked is None or self.problem and time.monotonic() - self.checked > CHECK_SECONDS:
                    self.check()
                self.advance()
                for name in [name for name, job in list(self.jobs.items())
                             if time.monotonic() - job.contact > ABANDONED_SECONDS]:
                    logger.info("%s was not asked for any more", self.jobs.get(name))
                    self.delete(name)
            except Exception:
                logger.exception("The jobs could not be managed")
                self.stopping.wait(5)

    def check(self):
        before = self.problem
        self.gpu, self.problem = check_machine()
        self.checked = time.monotonic()
        if self.problem != before:
            logger.info(self.problem or f"Ready. GPU: {self.gpu['name'] if self.gpu else 'none, the models use the processor'}")

    def advance(self):
        job = self.current
        if job and job.running():
            return
        if job:
            job.kill()  # Its models can outlive a job process that crashed.
            if job.process and job.process.returncode and self.jobs.get(job.root.name) is job:
                logger.warning("%s crashed with code %s", job, job.process.returncode)
            if (read_json(job.root / "state.json") or {}).get("code") == "no_gpu":
                self.check()
        with self.lock:
            self.current = self.waiting.pop(0) if self.waiting else None
            if self.current:
                self.current.launch()

    def close(self):
        self.stopping.set()
        for name in list(self.jobs):
            self.delete(name)

    # Requests ------------------------------------------------------------------------------
    def describe(self):
        with self.lock:
            queue = {"running": int(bool(self.current and self.current.running())), "waiting": len(self.waiting)}
        return {"service": "rtsegmentator-compute", "protocol": 1, "version": __version__, "ready": not self.problem,
                "problem": self.problem, "gpu": self.gpu, "tasks": sorted(TASKS), "queue": queue}

    def job(self, name):
        job = self.jobs.get(name)
        if job is None:
            raise Refused(404, "unknown_job", UNKNOWN_JOB)
        job.contact = time.monotonic()
        return job

    def create(self, name, content):
        """True when the job is new."""
        if not re.fullmatch(r"[0-9a-f]{32}", name):
            raise Refused(400, "input", "The number of the job is not valid.")
        manifest = checked_manifest(content)
        with self.lock:
            if name in self.jobs:
                if self.job(name).manifest != manifest:
                    raise Refused(409, "conflict", "The compute server already has another job with this number.")
                return False
            job = Job(self.folder / name, manifest)
            # The parts, the archive made of them and the unpacked images are on the disk at the same time. The jobs that
            # still wait or arrive need their space too.
            size = job.size + sum(other.size for other in self.jobs.values() if other.process is None)
            if shutil.disk_usage(self.folder).free < 4 * size + RESERVE_BYTES:
                raise Refused(507, "disk_full", DISK_FULL)
            job.root.mkdir(exist_ok=True)  # An attempt that found the disk full leaves it.
            write_json(job.root / "manifest.json", manifest)
            self.jobs[name] = job
            return True

    def part(self, name, part):
        with self.lock:
            job = self.job(name)
            if part not in job.parts:
                raise Refused(400, "input", "This part does not belong to the job.")
            return job.parts[part]

    def store(self, name, part, content):
        expected = self.part(name, part)
        if len(content) != expected["size"] or hashlib.sha256(content).hexdigest() != expected["sha256"]:
            raise Refused(422, "damaged", "A part of the images arrived damaged.")
        with self.lock:
            job = self.job(name)
            if job.started:
                raise Refused(409, "conflict", "The job has already started.")
            incoming = job.root / "incoming"
            incoming.write_bytes(content)
            incoming.replace(job.root / part)

    def start(self, name):
        with self.lock:
            job = self.job(name)
            if not job.started:
                bad = [part for part in job.parts if not (job.root / part).is_file()]
                if bad:
                    return {"bad": bad}
                job.started = True
                self.waiting.append(job)
            return {"started": True}

    def status(self, name, content):
        try:
            offsets = json.loads(content)["offsets"]
            valid = all(type(offset) is int and offset >= 0 for offset in offsets.values())
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            valid = False
        if not valid:
            raise Refused(400, "input", "The question for the state of the job is not valid.")
        with self.lock:
            job = self.job(name)
            if job in self.waiting:
                state = {"phase": "queued", "position": self.waiting.index(job) + 1, "error": None, "code": None,
                         "seconds": {}, "tasks": {task: {"status": "waiting"} for task in job.manifest["tasks"]}}
                return {"state": state, "alive": True, "logs": {}, "now": time.time()}
            # In this order: a job that ends between the two would otherwise look as if it had crashed.
            running = job.running()
            reply = {**status(job.root, offsets), "alive": running}
            if running:
                reply.pop("tail", None)
            return reply

    def result(self, name, part):
        with self.lock:
            job = self.job(name)
            if not re.fullmatch(r"[A-Za-z0-9_]+-[0-9]-[0-9]{5}", part) or not (job.root / "out" / part).is_file():
                raise Refused(404, "input", "The job has no such result.")
            return (job.root / "out" / part).read_bytes()

    def delete(self, name):
        with self.lock:
            job = self.jobs.pop(name, None)
            if job in self.waiting:
                self.waiting.remove(job)
        if job:
            job.kill()
            logger.info("%s deleted: %s", job, job.summary())
            shutil.rmtree(job.root, ignore_errors=True)


async def read_body(request, limit):
    """At most limit bytes, or None for a longer body."""
    content = bytearray()
    async for chunk in request.stream():
        content += chunk
        if len(content) > limit:
            return None
    return bytes(content)


def create_app(data, key):
    server, expected = Server(data), f"Bearer {key}".encode()

    @asynccontextmanager
    async def lifespan(app):
        server.thread.start()
        yield
        await run_in_threadpool(server.close)

    def authorized(request: Request):
        if not hmac.compare_digest(request.headers.get("authorization", "").encode("latin-1"), expected):
            raise Refused(401, "unauthorized", "The compute server does not accept the access key.")

    app = FastAPI(lifespan=lifespan, openapi_url=None, docs_url=None, redoc_url=None, redirect_slashes=False)
    app.state.server = server
    api = APIRouter(prefix="/compute/v1", dependencies=[Depends(authorized)], redirect_slashes=False)

    def failure(status, code, detail):
        return JSONResponse({"detail": detail, "code": code}, status)

    @app.exception_handler(Refused)
    async def refused(request, exc):
        return failure(exc.status, exc.code, str(exc))

    @app.exception_handler(HTTPException)
    async def unknown_address(request, exc):
        return failure(exc.status_code, "input", "The compute server does not know this request.")

    @app.exception_handler(OSError)
    async def full(request, exc):
        if exc.errno not in (errno.ENOSPC, errno.EDQUOT):
            raise exc
        return failure(507, "disk_full", DISK_FULL)

    @app.exception_handler(Exception)
    async def broken(request, exc):
        return failure(500, "internal", "The compute server has an internal error. Its administrator finds it in the log.")

    @app.get("/healthz")
    async def health():
        return {"status": "ok"}

    @api.get("")
    def describe():
        return server.describe()

    @api.put("/jobs/{name}")
    async def create(name: str, request: Request):
        content = await read_body(request, MAX_JSON_BYTES)
        if content is None:
            raise Refused(413, "too_large", "The description of the job is too long.")
        return Response(status_code=201 if await run_in_threadpool(server.create, name, content) else 200)

    @api.put("/jobs/{name}/parts/{part}")
    async def store(name: str, part: str, request: Request):
        expected = await run_in_threadpool(server.part, name, part)
        content = await read_body(request, expected["size"])
        await run_in_threadpool(server.store, name, part, content or b"")
        return Response(status_code=204)

    @api.post("/jobs/{name}/start")
    def start(name: str):
        return server.start(name)

    @api.post("/jobs/{name}/status")
    async def state(name: str, request: Request):
        return await run_in_threadpool(server.status, name, await read_body(request, MAX_JSON_BYTES) or b"")

    @api.get("/jobs/{name}/out/{part}")
    def result(name: str, part: str):
        return Response(server.result(name, part), media_type="application/octet-stream")

    @api.delete("/jobs/{name}")
    def delete(name: str):
        server.delete(name)
        return Response(status_code=204)

    app.include_router(api)
    return app


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    data = Path(os.environ.get("PORTAL_DATA", "/data"))
    key = access_key(data)
    logger.info("RTsegmentator compute server %s. The command rtseg-compute-key prints the access key.", __version__)
    # Proxies keep unused connections for up to two minutes. The server must not close one that the proxy is about to use.
    uvicorn.run(create_app(data, key), host="0.0.0.0", port=int(os.environ.get("PORT") or 8090), access_log=False,
                log_level="warning", ws="none", timeout_keep_alive=150, timeout_graceful_shutdown=5)


if __name__ == "__main__":
    main()
