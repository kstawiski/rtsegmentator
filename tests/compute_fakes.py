"""A compute server that follows docs/compute-server.md over real HTTP. It plays the models without a GPU."""
import gzip
import hashlib
import io
import json
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from colab_backend import TASKS

KEY = "synthetic-access-key-0123456789"
PART = 4096


def digest(content):
    return hashlib.sha256(content).hexdigest()


class FakeServer:
    """outcomes: done, empty, broken or slow for each task. faults: answers that come before the normal one."""

    def __init__(self, folder, tls=None):
        self.folder, self.jobs, self.deleted, self.requests, self.archives = Path(folder), {}, [], [], []
        self.about = {"service": "rtsegmentator-compute", "protocol": 1, "version": "1.2.0", "ready": True, "problem": None,
                      "gpu": {"name": "Synthetic A6000", "memory_mb": 49152}, "tasks": sorted(TASKS),
                      "queue": {"running": 0, "waiting": 0}}
        self.outcomes, self.faults, self.ahead = {}, [], 0  # ahead: jobs of others in the queue
        self.wire = b""
        self.gate = threading.Event()  # A closed gate holds every answer back.
        self.gate.set()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def answer(self):
                size = int(self.headers.get("Content-Length") or 0)
                content = self.rfile.read(size)
                fake.wire += f"{self.requestline}\n{self.headers}".replace(KEY, "").encode() + content
                fake.gate.wait(30)
                name = self.path.split("/compute/v1", 1)[-1]
                fake.requests.append((self.command, name))
                for fault in fake.faults:
                    if fault[0] == self.command and fault[1] in name:
                        fake.faults.remove(fault)
                        if fault[2] == "drop":
                            self.close_connection = True
                            return self.connection.close()
                        return self.reply(*fault[2:])
                if not self.path.startswith(f"{fake.prefix}/compute/v1"):
                    return self.reply(404, {"detail": "Not Found"})
                if self.headers.get("Authorization") != f"Bearer {KEY}":
                    return self.reply(401, {"detail": "The access key is wrong.", "code": "unauthorized"})
                return self.reply(*fake.serve(self.command, name.strip("/").split("/"), content))

            do_GET = do_PUT = do_POST = do_DELETE = answer

            def reply(self, code, value=None, headers=()):
                content = value if isinstance(value, bytes) else b"" if value is None else json.dumps(value).encode()
                self.send_response(code)
                for name, text in headers:
                    self.send_header(name, text)
                if code != 204:
                    self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                if code != 204:
                    self.wfile.write(content)

            def log_message(self, *args):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        if tls:
            self.http.socket = tls.wrap_socket(self.http.socket, server_side=True)
        self.prefix = ""
        self.address = f"{'https' if tls else 'http'}://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, args=(0.05,), daemon=True).start()

    def stop(self):
        self.gate.set()
        self.http.shutdown()
        self.http.server_close()

    def restart(self):
        self.jobs.clear()

    def serve(self, method, path, content):
        if path == [""]:
            return 200, self.about
        assert path[0] == "jobs" and len(path[1]) == 32 and int(path[1], 16) >= 0
        name, action = path[1], path[2] if len(path) > 2 else None
        if method == "DELETE":
            self.deleted.append(name)
            job = self.jobs.pop(name, None)
            if job: job["stopped"].set()
            return 204, None
        if method == "PUT" and action is None:
            manifest = json.loads(content)
            assert set(manifest) == {"parts", "sha256", "tasks"}
            known = self.jobs.setdefault(name, {"manifest": manifest, "parts": {}, "stopped": threading.Event(), "out": {},
                                                "state": None, "logs": {}})
            return (201, {}) if known["manifest"] is manifest else (200, {}) if known["manifest"] == manifest else (
                409, {"detail": "Another manifest.", "code": "conflict"})
        job = self.jobs.get(name)
        if job is None:
            return 404, {"detail": "This job is not here.", "code": "unknown_job"}
        parts = {part["name"]: part for part in job["manifest"]["parts"]}
        if action == "parts":
            part = parts[path[3]]
            if (len(content), digest(content)) != (part["size"], part["sha256"]):
                return 422, {"detail": "The part is damaged.", "code": "damaged"}
            job["parts"][path[3]] = content
            return 204, None
        if action == "start":
            bad = [name for name in parts if name not in job["parts"]]
            if not bad and job["state"] is None:
                job["state"] = {"phase": "queued", "position": self.ahead + 1, "error": None, "code": None, "seconds": {},
                                "tasks": {task: {"status": "waiting"} for task in job["manifest"]["tasks"]}}
                threading.Thread(target=self.work, args=(job,), daemon=True).start()
            return 200, {"bad": bad} if bad else {"started": True}
        if action == "status":
            offsets, logs, state = json.loads(content)["offsets"], {}, job["state"]
            if state["phase"] == "queued":  # Each question moves the queue on by one place.
                state["position"] = max(1, self.ahead)
                state, self.ahead = dict(state), max(0, self.ahead - 1)
            for task, text in job["logs"].items():
                if len(text) > offsets.get(task, 0):
                    logs[task] = {"text": text[offsets.get(task, 0):], "offset": len(text)}
            return 200, {"state": state, "alive": state["phase"] != "finished", "logs": logs, "now": time.time() - 3600}
        assert action == "out" and method == "GET"
        return 200, job["out"][path[3]]

    def work(self, job):
        state = job["state"]
        while self.ahead and not job["stopped"].wait(.02):
            pass
        archive = b"".join(job["parts"][part["name"]] for part in job["manifest"]["parts"])
        self.archives.append(archive)
        assert digest(archive) == job["manifest"]["sha256"]
        state["phase"] = "unpacking"
        images = self.folder / digest(archive)[:8]
        with zipfile.ZipFile(io.BytesIO(archive)) as contents:
            contents.extractall(images)
        state["phase"] = "running"
        for task in job["manifest"]["tasks"]:
            record, outcome = state["tasks"][task], self.outcomes.get(task, "done")
            record["progress"] = {"stage": "running model inference", "stage_key": "inference", "stage_started": time.time() - 3600,
                                  "stage_done": None, "stage_total": None, "last_activity": time.time() - 3600}
            job["logs"][task] = "Predicting...\n"
            record["status"] = "running"
            if outcome == "slow": job["stopped"].wait(60)
            if job["stopped"].wait(.1): return
            if outcome == "done":
                record["files"] = [self.publish(job, task, 0, "", self.structures(images / "job/input", task)),
                                   self.publish(job, task, 1, ".orientation.json", b'{"valid": true}')]
                record["status"] = "done"
            else:
                record["error"] = {"empty": "empty prediction: no RTSTRUCT created", "broken": "ValueError: synthetic defect"}[outcome]
                record["status"] = "failed"
        state["phase"] = "finished"

    def structures(self, images, task):
        from rt_utils import RTStructBuilder
        builder = RTStructBuilder.create_new(dicom_series_path=str(images))
        first = builder.series_data[0]
        mask = np.zeros((first.Rows, first.Columns, len(builder.series_data)), bool)
        mask[8:20, 6:18, 3:9] = True
        builder.add_roi(mask=mask, name=f"{task} organ")
        target = self.folder / f"{task}.dcm"
        builder.save(str(target))
        return target.read_bytes()

    def publish(self, job, task, index, suffix, content):
        packed = gzip.compress(content)
        chunks = [packed[start:start + PART] for start in range(0, len(packed), PART)]
        job["out"].update({f"{task}-{index}-{number:05d}": chunk for number, chunk in enumerate(chunks)})
        return {"name": f"{task}_RTSTRUCT.dcm{suffix}", "size": len(content), "sha256": digest(content),
                "parts": [{"size": len(chunk), "sha256": digest(chunk)} for chunk in chunks]}
