"""Run TotalSegmentator tasks on the user's own compute server, over the protocol of docs/compute-server.md.

The transfer is the one of colab_backend.py: images without identity go there in parts, checked results come back.
Nothing in this module logs a request, and no error text contains the address or the access key.
"""
from __future__ import annotations

import ipaddress
import logging
import re
import socket
import ssl
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection
from urllib3.connectionpool import HTTPConnectionPool

from colab_backend import TASKS, ColabError, Remote, body, follow, packed, read_json, release, upload, write_private
from rtseg_version import __version__

logger = logging.getLogger(__name__)

PROTOCOL = 1
SERVICE = "rtsegmentator-compute"
PLACE = "your compute server"
# Without encryption the app talks only to this computer, private networks and private overlay networks (100.64.0.0/10).
PRIVATE = [ipaddress.ip_network(value) for value in (
    "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "100.64.0.0/10",
    "::1/128", "fc00::/7", "fe80::/10")]
REFRESH_SECONDS = 10
FRESH_SECONDS = 3
CHECK_TIMEOUT = (5, 10)
DELETE_PAUSES = (2, 4)
REFUSALS = {"conflict", "input", "too_large", "disk_full"}
NEEDS_HTTPS = ("This address is not in a private network. Use https:// so that nobody can read the images and the "
               "access key on their way.")


# Address ----------------------------------------------------------------------------------
def private(address):
    value = ipaddress.ip_address(address.partition("%")[0])
    value = getattr(value, "ipv4_mapped", None) or value
    return any(value in network for network in PRIVATE if network.version == value.version)


def require_private(host, port):
    try:
        found = {entry[4][0] for entry in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)}
    except (OSError, UnicodeError):
        return  # The connection fails for the same reason.
    if not all(map(private, found)):
        raise ColabError("input", NEEDS_HTTPS)


def normalise(url):
    """The address without a trailing slash. ColabError says what is wrong with it."""
    url = url.strip().rstrip("/")
    try:
        parts = urlsplit(url)
        host, _ = parts.hostname, parts.port
    except ValueError:
        parts = host = None
    if not host or parts.scheme not in ("http", "https") or re.search(r"[\s\\\x00-\x1f\x7f]", url):
        raise ColabError("input", "Enter the full address of the server, for example https://gpu.example.org or "
                                  "http://192.168.1.20:8090.")
    if "@" in parts.netloc or "?" in url or "#" in url:
        raise ColabError("input", "Enter the address without a user name, a question mark or a number sign. The access "
                                  "key has its own field.")
    return f"{parts.scheme}://{parts.netloc.lower()}{parts.path}"


class PrivateConnection(HTTPConnection):
    """The name can change its address at any time, so every connection is checked before anything is sent."""

    def connect(self):
        require_private(self.host, self.port)
        super().connect()
        if not private(self.sock.getpeername()[0]):
            self.close()
            raise ColabError("input", NEEDS_HTTPS)


class PrivatePool(HTTPConnectionPool):
    ConnectionCls = PrivateConnection


class PrivateAdapter(HTTPAdapter):
    def init_poolmanager(self, *args, **options):
        super().init_poolmanager(*args, **options)
        self.poolmanager.pool_classes_by_scheme = {"http": PrivatePool}


def certificates():
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return ssl.create_default_context()


class SystemAdapter(HTTPAdapter):
    """Also trusts the certificates of the system, which include those that an IT department added."""

    def init_poolmanager(self, *args, **options):
        super().init_poolmanager(*args, ssl_context=certificates(), **options)

    def proxy_manager_for(self, *args, **options):
        return super().proxy_manager_for(*args, ssl_context=certificates(), **options)


def session(url):
    http = requests.Session()
    if url.startswith("https://"):
        http.mount("https://", SystemAdapter())
    else:
        http.trust_env = False  # A proxy would read everything and hide the real address.
        http.mount("http://", PrivateAdapter())
    return http


# Requests ---------------------------------------------------------------------------------
class Server(Remote):
    """Every request here can be repeated without harm."""
    place = PLACE

    def __init__(self, url, key, stop=None, offline=lambda: None):
        super().__init__(stop, offline)
        self.url, self.key, self.http = url, key, session(url)

    def authorize(self, request):
        request.headers["Authorization"] = f"Bearer {self.key}"
        return request

    def send(self, method, path, *, timeout=(15, 120), **options):
        try:
            return self.http.request(method, f"{self.url}/compute/v1{path}", auth=self.authorize, timeout=timeout,
                                     allow_redirects=False, **options)
        except requests.exceptions.SSLError as exc:
            if re.search("certificate|CertVerif", str(exc)):
                raise ColabError("input", "The certificate of your compute server is not valid for this address, or this "
                                          "computer does not trust it.") from None
            raise ColabError("network", "The encrypted connection to your compute server failed. Check that the server "
                                        "uses https.") from None
        except (requests.RequestException, OSError, ValueError) as exc:
            logger.info("The compute server did not answer (%s)", type(exc).__name__)
            raise ColabError("network", "Your compute server does not answer. Check that it is running and that this "
                                        "computer can reach it.") from None

    def request(self, method, path, **options):
        return self.accepted(self.send(method, path, **options))

    @staticmethod
    def accepted(response):
        """The response, or the refusal in words."""
        code = response.status_code
        if 200 <= code < 300:
            return response
        answer = body(response)
        if code == 401:
            raise ColabError("not_signed_in", "Your compute server does not accept the access key.")
        if 300 <= code < 400:
            raise ColabError("input", "This address leads to another one. Enter the final address of the server.")
        if code == 404 and answer.get("code") == "unknown_job":
            raise ColabError("session_lost", "Your compute server no longer has this job. It was restarted, or it did not "
                                             "hear from the app for a long time. Retry the job to run the remaining models.")
        if answer.get("code") in REFUSALS:
            raise ColabError("worker", f"Your compute server refused the job. {str(answer.get('detail', ''))[:500]}")
        if code == 413:
            raise ColabError("worker", "A web server in front of your compute server refuses parts of 4 MiB. Raise its "
                                       "limit for the size of a request.")
        raise ColabError("network", f"Your compute server answered with an error (HTTP {code}).", answered=True)

    def describe(self):
        """What the server says about itself, in the form that the page shows."""
        response = self.send("GET", "", timeout=CHECK_TIMEOUT)
        nothing = response.status_code in (400, 403, 404, 405)
        answer = {} if nothing else body(self.accepted(response))
        if answer.get("service") != SERVICE:
            raise ColabError("input", "There is no RTsegmentator compute server at this address.")
        if answer.get("protocol") != PROTOCOL:
            raise ColabError("input", f"The compute server has version {short(answer.get('version'))} with protocol "
                                      f"{short(answer.get('protocol'))}. This app has version {__version__} with protocol "
                                      f"{PROTOCOL}. Update the older one.")
        gpu, queue = answer.get("gpu"), answer.get("queue")
        gpu, queue = gpu if isinstance(gpu, dict) else {}, queue if isinstance(queue, dict) else {}
        tasks = answer["tasks"] if isinstance(answer.get("tasks"), list) else []
        return {"version": short(answer.get("version")),
                "gpu": {"name": short(gpu.get("name")), "memory_mb": number(gpu.get("memory_mb"))} if gpu else None,
                "queue": {name: number(queue.get(name)) or 0 for name in ("running", "waiting")},
                "tasks": sorted(task for task in TASKS if task in tasks),
                "problem": None if answer.get("ready") is True else " ".join(filter(None, (
                    "Your compute server cannot run models now.", short(answer.get("problem") or "", 300))))}

    # What upload(), follow() and fetch_results() call.
    def announce(self, folder, manifest):
        self.persistent(lambda: self.request("PUT", f"/jobs/{folder}", json=manifest))

    def put(self, path, content):
        folder, name = path.split("/")
        self.persistent(lambda: self.request("PUT", f"/jobs/{folder}/parts/{name}", data=content))

    def call(self, folder, function, *offsets):
        answer = body(self.request("POST", f"/jobs/{folder}/{function}", json={"offsets": offsets[0]} if offsets else {},
                                   timeout=(15, 30)))  # Short, so that a dead connection is soon replaced.
        if not answer:
            raise ColabError("network", "Your compute server did not return a complete answer.", answered=True)
        return answer

    def download(self, path):
        return self.request("GET", f"/jobs/{path}").content

    def delete(self, folder):
        self.request("DELETE", f"/jobs/{folder}", timeout=(10, 60))

    def waiting(self, state):
        if state["phase"] == "queued":
            position = number(state.get("position")) or 1
            return f"Waiting on {PLACE}. " + ("This job is next." if position == 1 else f"Position {position} in the queue.")
        return f"Preparing the job on {PLACE}" if state["phase"] in ("unpacking", "installing") else None


def short(value, length=80):
    return str(value).replace("\n", " ")[:length]


def number(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


# The server of this user ------------------------------------------------------------------
class ComputeServer:
    """Address, access key and the jobs that are still to be deleted there, in one private file."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock, self.asking = threading.RLock(), threading.Lock()
        self.running = set()
        self.known, self.at, self.refreshing = None, 0.0, False

    def saved(self):
        saved = read_json(self.path)
        return saved if isinstance(saved.get("url"), str) and isinstance(saved.get("key"), str) else {}

    def server(self, **options):
        saved = self.saved()
        if not saved:
            raise ColabError("not_signed_in", "No compute server is connected.")
        return Server(saved["url"], saved["key"], **options)

    def connect(self, url, key):
        """Save the server only after it answered."""
        url, key = normalise(url), key.strip()
        if not re.fullmatch(r"[\x21-\x7e]{1,1000}", key):
            raise ColabError("input", "Enter the access key of the server. It has no spaces and no special letters.")
        known = Server(url, key).describe()
        with self.lock:
            jobs = self.saved().get("jobs", []) if self.saved().get("url") == url else []
            write_private(self.path, {"url": url, "key": key, "jobs": jobs})
            self.known, self.at = known, time.monotonic()

    def disconnect(self):
        with self.lock:
            leftover = self.server() if self.saved() else None
            jobs = self.saved().get("jobs", [])
            self.path.unlink(missing_ok=True)
            self.known = None
        for job in jobs:  # The server deletes them itself after some hours if this fails.
            threading.Thread(target=attempt, args=(leftover, job), name="server-release", daemon=True).start()

    # State --------------------------------------------------------------------------------
    def ask(self, max_age=0):
        """Ask the server now, unless an answer is young enough. Two callers share one question."""
        with self.asking:
            if self.known is not None and time.monotonic() - self.at <= max_age:
                return
            saved = self.saved()
            if not saved:
                return
            try:
                known = Server(saved["url"], saved["key"]).describe()
            except ColabError as exc:
                known = {**(self.known or {}), "problem": str(exc)}
            with self.lock:
                now = self.saved()
                if (now.get("url"), now.get("key")) == (saved["url"], saved["key"]):
                    self.known, self.at = known, time.monotonic()

    def refresh(self):
        """Ask in the background. Jobs that could not be deleted go now, if the server is back."""
        def run():
            try:
                self.ask()
                self.release_stale()
            finally:
                self.refreshing = False
        with self.lock:
            if self.refreshing or not self.saved():
                return
            self.refreshing = True
        threading.Thread(target=run, name="server-status", daemon=True).start()

    def status(self, fresh=False):
        """What the page shows, without the key. It waits for the server only with fresh."""
        saved = self.saved()
        if not saved:
            return {"connected": False, "checking": False, "url": None, "encrypted": None, "version": None, "gpu": None,
                    "queue": None, "tasks": [], "problem": None}
        if fresh:
            self.ask(FRESH_SECONDS)
        elif self.known is None or time.monotonic() - self.at > REFRESH_SECONDS:
            self.refresh()
        with self.lock:
            known = self.known
        return {"connected": True, "checking": known is None, "url": saved["url"],
                "encrypted": saved["url"].startswith("https://"), "version": None, "gpu": None, "queue": None, "tasks": [],
                "problem": "The app is checking your compute server." if known is None else None, **(known or {})}

    # Jobs on the server -------------------------------------------------------------------
    def note(self, job, present):
        with self.lock:
            saved = self.saved()
            if saved:
                others = [name for name in saved.get("jobs", []) if name != job]
                write_private(self.path, {**saved, "jobs": [*others, job] if present else others})

    @contextmanager
    def job(self, name):
        """The server hears of the job only while this lasts. A deletion that fails is repeated by release_stale()."""
        server = self.server()
        self.running.add(name)
        self.note(name, True)

        def close():
            if attempt(server, name, 3):
                self.note(name, False)
            self.running.discard(name)
        try:
            yield
        finally:
            release(close)

    def release_stale(self):
        """Delete jobs that an earlier run of the app or a lost network left there."""
        for name in self.saved().get("jobs", []):
            if name not in self.running:
                if not attempt(self.server(), name):
                    break
                self.note(name, False)


def attempt(server, job, times=1):
    """Delete one job. True when the server confirmed it."""
    for pause in [*DELETE_PAUSES[:times - 1], None]:
        try:
            server.delete(job)
            return True
        except ColabError as exc:
            if exc.code != "network" or pause is None:
                break
            time.sleep(pause)
    logger.warning("A job is still on the compute server. The app deletes it later.")
    return False


def run_tasks(job, tasks, *, server, report, on_result, stop):
    """Run tasks of one job on the server and put the verified results into job/output. See colab_backend.run_tasks."""
    job, tasks = Path(job), list(dict.fromkeys(tasks))
    unsupported = [task for task in tasks if task not in TASKS]
    if unsupported or not tasks:
        raise ColabError("input", f"These models cannot run on {PLACE}: {', '.join(unsupported) or 'none selected'}.")
    with packed(job, tasks, None, report, stop) as (workspace, archive, identity):
        report(f"Connecting to {PLACE}", None, status="transferring", total_bytes=archive.stat().st_size, transferred_bytes=0)
        machine = server.server(stop=stop, offline=lambda: report(
            "Your compute server does not answer. The app keeps trying to reconnect", None))
        folder = uuid.uuid4().hex
        with server.job(folder):
            upload(machine, folder, archive, tasks, report)
            archive.unlink()
            follow(machine, folder, job, tasks, identity, workspace, report, on_result)
