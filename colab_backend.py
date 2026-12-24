"""Run TotalSegmentator tasks on the user's own Google Colab GPU, without a terminal and without the colab command.

The sign-in and the session requests follow google-colab-cli, whose OAuth client is used. Its command line needs a
terminal, keeps the token in the system keyring and writes request data to a log, so none of its modules runs here.
Nothing in this module logs a request, and no error text contains an address, a header or a token.
"""
from __future__ import annotations

import base64
import concurrent.futures
import gzip
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

from dicom_deidentify import DeidentificationError, deidentify_series

logger = logging.getLogger(__name__)

COLAB_HOST = "colab.research.google.com"
COLAB = f"https://{COLAB_HOST}"
CLIENT = {"X-Colab-Client-Agent": "colab-cli"}
REDIRECT = "https://sdk.cloud.google.com/applicationdefaultauthcode.html"
REVOKE = "https://oauth2.googleapis.com/revoke"
COLAB_SCOPE = "https://www.googleapis.com/auth/colaboratory"
SCOPES = ("openid", "https://www.googleapis.com/auth/userinfo.email", COLAB_SCOPE)
GPUS = ("T4", "L4", "G4", "A100", "H100")
# TotalSegmentator 2.18.0 tasks without a licence key and without internal and auxiliary tasks.
TASKS = frozenset({
    "abdominal_muscles", "body", "body_mr", "brain_aneurysm", "breasts", "cerebral_bleed", "craniofacial_structures",
    "head_glands_cavities", "head_muscles", "headneck_bones_vessels", "headneck_muscles", "hip_implant",
    "kidney_cysts", "liver_lesions", "liver_lesions_mr", "liver_segments", "liver_segments_mr", "liver_vessels",
    "lung_nodules", "lung_vessels", "lung_vessels_LEGACY", "oculomotor_muscles", "pleural_pericard_effusion", "teeth",
    "total", "total_mr", "total_v3", "trunk_cavities", "ventricle_parts", "vertebrae_body", "vertebrae_mr",
})

REMOTE = "/content"
WORKER = "colab_vm_worker.py"
PART_BYTES = 4 * 1024 ** 2
UPLOADS = 4
# Failures of one request that Google answers, before it counts as failed. With the pauses this takes about 4 minutes.
ATTEMPTS = 12
ASSIGN_WAITS = (10, 20, 40)
POLL_SECONDS = 3
KEEP_ALIVE_SECONDS = 60
# Time without any answer while this computer is awake. Sleep does not count.
OFFLINE_SECONDS = 30 * 60
MAX_RESULT_BYTES = 4 * 1024 ** 3
RESULT_SUFFIXES = ("_RTSTRUCT.dcm", "_RTSTRUCT.dcm.orientation.json")

active_sessions = set()


class ColabError(RuntimeError):
    """code: not_signed_in, consent, terms, quota, no_gpu, network, session_lost, worker, input, busy, cancelled"""

    def __init__(self, code, message, *, answered=False):
        super().__init__(message)
        self.code, self.answered = code, answered
        self.handed_over = False


def supported_tasks():
    return TASKS


def private_folder(path):
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    make_private(path)
    return path


try:
    from platform_support import make_private, read_text, replace_file
except ImportError:
    replace_file = os.replace

    def read_text(path):
        return Path(path).read_text(encoding="utf-8")

    def make_private(path):
        os.chmod(path, 0o700 if Path(path).is_dir() else 0o600)


def write_private(path, value):
    """The file is never readable by others, not even while it is written."""
    descriptor, incoming = tempfile.mkstemp(prefix=".incoming-", dir=private_folder(path.parent))
    try:
        with os.fdopen(descriptor, "w") as output:
            json.dump(value, output)
        make_private(incoming)
        replace_file(incoming, path)
    except BaseException:
        Path(incoming).unlink(missing_ok=True)
        raise


def read_json(path):
    try:
        value = json.loads(read_text(path))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def http_session():
    import requests
    return requests.Session()


def client_config():
    """Google ships this public client with google-colab-cli. The code page in REDIRECT belongs to it."""
    from importlib.resources import files
    return json.loads(files("colab_cli").joinpath("oauth_config.json").read_text())["installed"]


def request(http, method, url, *, timeout=(15, 60), **options):
    """One request. A connection error can quote the address and its headers, so only its kind is passed on."""
    import requests
    try:
        return http.request(method, url, timeout=timeout, **options)
    except requests.RequestException as exc:
        raise ColabError("network", f"Google Colab could not be reached ({type(exc).__name__}). "
                                    "Check the internet connection and try again.") from None


def body(response):
    try:
        value = json.loads(response.text.removeprefix(")]}'\n") or "{}")
    except ValueError:
        value = {}
    return value if isinstance(value, dict) else {}


class ColabAccount:
    """Google sign-in. The refresh token stays in a private file under root, the access token in memory."""

    def __init__(self, root):
        self.root = Path(root)
        self.token_file = self.root / "token.json"
        self.lock = threading.RLock()
        self.pending = None
        self.access = (None, 0.0)

    def status(self):
        saved = read_json(self.token_file)
        if saved.get("refresh_token"):
            return {"connected": True, "email": saved.get("email"), "detail": "Signed in to Google Colab."}
        return {"connected": False, "email": saved.get("email"),
                "detail": saved.get("problem") or "Not signed in to Google Colab."}

    def begin_sign_in(self):
        verifier = secrets.token_urlsafe(64)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        self.pending = {"verifier": verifier, "state": secrets.token_urlsafe(16)}
        config = client_config()
        return {"url": config["auth_uri"] + "?" + urlencode({
            "client_id": config["client_id"], "redirect_uri": REDIRECT, "response_type": "code",
            "scope": " ".join(SCOPES), "state": self.pending["state"], "code_challenge": challenge,
            "code_challenge_method": "S256", "access_type": "offline", "prompt": "consent", "token_usage": "remote"})}

    def finish_sign_in(self, code):
        pending = self.pending
        if not pending:
            raise ColabError("not_signed_in", "Start the sign-in again, then paste the new code.")
        code = code.strip()
        if "code=" in code:  # The address of Google's page instead of the code on it.
            code = parse_qs(urlsplit(code).query or code).get("code", [""])[0]
        code = code.replace("%2F", "/")
        if not re.fullmatch(r"[\w./~+=-]{10,512}", code):
            raise ColabError("not_signed_in", "This is not a Google sign-in code. Copy the whole code from Google's page.")
        answer = self.token_request(grant_type="authorization_code", code=code, redirect_uri=REDIRECT,
                                    code_verifier=pending["verifier"])
        if "access_token" not in answer or not answer.get("refresh_token"):
            raise ColabError("not_signed_in", "Google did not accept the code. A code works once and for a few minutes. "
                                              "Start the sign-in again, then paste the new code.")
        self.pending = None
        if COLAB_SCOPE not in str(answer.get("scope", "")).split():
            self.revoke(answer["refresh_token"])
            raise ColabError("consent", "Access to Google Colab was not granted. Sign in again and select the "
                                        "Colab permission on Google's page.")
        with self.lock:
            write_private(self.token_file, {"refresh_token": answer["refresh_token"],
                                            "email": id_token_email(answer.get("id_token"))})
            self.remember(answer)
        return self.status()

    def sign_out(self):
        """Forget the sign-in here and at Google. Sessions of this app end first, because that needs the sign-in."""
        if active_sessions:
            raise ColabError("busy", "A job is running on Google Colab. Cancel it or wait, then sign out.")
        try:
            release_stale(self)
        except ColabError:
            logger.warning("A Google Colab session could not be ended before the sign-out")
        with self.lock:
            token = read_json(self.token_file).get("refresh_token")
            self.token_file.unlink(missing_ok=True)
            self.access, self.pending = (None, 0.0), None
        if token:
            self.revoke(token)

    def usage(self):
        """Compute units left, units used per hour, and the GPU types that Colab offers this account."""
        try:
            answer = body(self.call("GET", "/tun/m/ccu-info", timeout=(5, 10)))
        except ColabError:
            return None
        if "currentBalance" not in answer:
            return None
        return {"balance": answer["currentBalance"], "rate_per_hour": answer.get("consumptionRateHourly"),
                "sessions": answer.get("assignmentsCount"), "gpus": answer.get("eligibleGpus") or []}

    def revoke(self, token):
        try:
            request(http_session(), "POST", REVOKE, data={"token": token}, timeout=(5, 10))
        except ColabError:
            logger.warning("Google could not be reached to revoke the sign-in")

    def token_request(self, **fields):
        config = client_config()
        response = request(http_session(), "POST", config["token_uri"], timeout=(10, 30), data={
            "client_id": config["client_id"], "client_secret": config["client_secret"], **fields})
        if response.status_code >= 500 or response.status_code == 429:
            raise ColabError("network", "Google's sign-in service does not answer now. Try again in a few minutes.")
        return body(response)

    def remember(self, answer):
        self.access = (answer["access_token"], time.time() + int(answer.get("expires_in", 0)))

    def token(self):
        with self.lock:
            token, expires = self.access
            if token and time.time() < expires - 120:
                return token
            saved = read_json(self.token_file)
            if not saved.get("refresh_token"):
                raise ColabError("not_signed_in", "Sign in to Google Colab first.")
            answer = self.token_request(grant_type="refresh_token", refresh_token=saved["refresh_token"])
            if "access_token" not in answer:
                if answer.get("error") == "invalid_grant":
                    problem = "Google ended this sign-in. Sign in to Google Colab again."
                    write_private(self.token_file, {"email": saved.get("email"), "problem": problem})
                    raise ColabError("not_signed_in", problem)
                raise ColabError("network", "Google did not renew the sign-in. Try again in a few minutes.")
            if "scope" in answer and COLAB_SCOPE not in answer["scope"].split():
                raise ColabError("consent", "This sign-in has no access to Google Colab. Sign out and sign in again.")
            self.remember(answer)
            return self.access[0]

    def call(self, method, path, *, params=None, headers=None, timeout=(15, 60)):
        """A request to Colab's session service. A rejected access token is renewed once."""
        for _ in range(2):
            response = request(http_session(), method, COLAB + path, timeout=timeout,
                               params={"authuser": "0", **(params or {})}, data=b"{}" if method == "POST" else None,
                               headers={"Accept": "application/json", **CLIENT, **(headers or {}),
                                        "Authorization": f"Bearer {self.token()}"})
            if response.status_code != 401:
                return response
            with self.lock:
                self.access = (None, 0.0)
        raise ColabError("not_signed_in", "Google Colab did not accept the sign-in. Sign out and sign in again.")

    def assignments(self):
        response = self.call("GET", "/tun/m/assignments")
        answer = body(response)
        if response.status_code != 200 or not isinstance(answer.get("assignments"), list):
            raise ColabError("network", f"Google Colab did not list its sessions (HTTP {response.status_code}).", answered=True)
        return {item.get("endpoint"): item for item in answer["assignments"]}


def id_token_email(token):
    """Shown to the user only. The token came straight from Google over TLS, so its signature adds nothing."""
    try:
        payload = token.split(".")[1]
        email = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))).get("email")
        return email if isinstance(email, str) else None
    except (AttributeError, IndexError, ValueError):
        return None


def interruptible(stop, function, *args, abandoned=None):
    """Run a blocking call beside this thread, so that cancelling does not wait for the network.

    abandoned() follows a call that ends after the cancellation. The raised error then has handed_over set.
    """
    future, guard, given_up = concurrent.futures.Future(), threading.Lock(), [False]

    def run():
        try:
            outcome, deliver = function(*args), future.set_result
        except BaseException as exc:
            outcome, deliver = exc, future.set_exception
        with guard:
            deliver(outcome)
        if given_up[0] and abandoned:
            abandoned()
    threading.Thread(target=run, name="colab-request", daemon=True).start()
    while not future.done():
        concurrent.futures.wait([future], timeout=0.2)
        if stop.is_set():
            with guard:
                if not future.done():
                    given_up[0] = True
                    error = cancelled()
                    error.handed_over = abandoned is not None
                    raise error
    return future.result()


def cancelled():
    return ColabError("cancelled", "The job was cancelled.")


def pause(stop, seconds):
    if stop.wait(seconds):
        raise cancelled()


class Session:
    """One virtual machine of this app. Its record is on disk before Google is asked for the machine."""

    def __init__(self, account, record):
        self.account, self.record = account, record
        self.file = account.root / "sessions" / f"{record['id']}.json"

    @classmethod
    def create(cls, account, gpu):
        session = cls(account, {"id": str(uuid.uuid4()), "gpu": gpu, "endpoint": None, "created": time.time()})
        active_sessions.add(session.record["id"])
        write_private(session.file, session.record)
        return session

    @property
    def request_id(self):
        # The form that Colab's own notebooks use.
        return {"nbh": self.record["id"].replace("-", "_") + "." * 8, "variant": "GPU", "accelerator": self.record["gpu"]}

    def assign(self, stop):
        """Ask for a machine. Google names the refusals differently, so each gets its own explanation."""
        gpu, waits = self.record["gpu"], list(ASSIGN_WAITS)
        usage = self.account.usage() or {}
        offered = usage.get("gpus")
        if offered and gpu not in offered:
            raise ColabError("no_gpu", f"Google Colab does not offer a {gpu} GPU to this account. "
                                       f"Choose one of: {', '.join(offered)}.")
        while True:
            try:
                answer = body(self.account.call("GET", "/tun/m/assign", params=self.request_id))
                if "endpoint" not in answer:
                    response = self.account.call("POST", "/tun/m/assign", params=self.request_id, timeout=(15, 180),
                                                 headers={"X-Goog-Colab-Token": str(answer.get("token", ""))})
                    code, answer = response.status_code, body(response)
                else:
                    code = 200
            except ColabError as exc:
                if exc.code != "network":
                    raise
                code, answer = None, {}
            if answer.get("endpoint"):
                self.record["endpoint"] = answer["endpoint"]
                write_private(self.file, self.record)
                if answer.get("accelerator") not in (None, gpu):
                    raise ColabError("no_gpu", f"Google Colab has no free {gpu} GPU now. Try again later or choose another GPU.")
                return answer
            outcome = answer.get("outcome")
            if outcome in (1, 2) or code == 412:
                raise ColabError("quota", "Google Colab refused another GPU session. The account has reached its usage limit "
                                          "or has too many open sessions. Close other Colab notebooks, wait, or add compute units.")
            if outcome == 5:
                raise ColabError("quota", "Google has blocked this account from Google Colab. Sign in with another account.")
            if code == 400:
                raise ColabError("no_gpu", f"Google Colab does not offer a {gpu} GPU to this account. Choose T4.")
            if code == 403 or (code == 200 and not usage):
                raise ColabError("terms", TERMS)
            if not waits or stop.is_set():
                break
            pause(stop, waits.pop(0))
        if code is None:
            raise ColabError("network", "Google Colab did not answer. Check the internet connection and try again.")
        if not usage:
            raise ColabError("terms", TERMS)
        raise ColabError("no_gpu", f"Google Colab has no free {gpu} GPU now. Try again later or choose another GPU. "
                                   f"If this account has never used Colab, open {COLAB} once and accept the terms.")

    def release(self):
        """End the machine and forget it. True when there was one. The record stays until Google confirms."""
        endpoint = self.record["endpoint"]
        if not endpoint:  # The app ended while Google was still answering.
            answer = body(self.account.call("GET", "/tun/m/assign", params=self.request_id))
            endpoint = answer.get("endpoint")
            if not endpoint and "token" not in answer:
                raise ColabError("network", "Google Colab did not say whether a session is still open.")
        released = False
        if endpoint and endpoint in self.account.assignments():
            path = f"/tun/m/unassign/{endpoint}"
            token = str(body(self.account.call("GET", path)).get("token", ""))
            self.account.call("POST", path, headers={"X-Goog-Colab-Token": token})
            if endpoint in self.account.assignments():
                raise ColabError("network", "Google Colab did not end the session.")
            released = True
        self.file.unlink(missing_ok=True)
        return released

    def close(self):
        """Release the machine. Without a network the record stays and release_stale() tries again."""
        try:
            for attempt in range(3):
                try:
                    return self.release()
                except ColabError as exc:
                    if attempt == 2 or exc.code == "not_signed_in":
                        logger.warning("A Google Colab session is still open (%s); the app tries again later", exc.code)
                        return False
                    time.sleep(2 * (attempt + 1))
        finally:
            active_sessions.discard(self.record["id"])


TERMS = (f"Google Colab does not give this account a session. Open {COLAB} in a browser with the same account, "
         "accept the terms and open one notebook. Then try again.")


def release_stale(account):
    """End sessions that an earlier run left open. Only sessions with a record of this app are touched."""
    released, problem = 0, None
    for path in sorted((account.root / "sessions").glob("*.json")):
        record = read_json(path)
        if path.stem in active_sessions:
            continue
        if record.get("id") != path.stem or record.get("gpu") not in GPUS or "endpoint" not in record:
            path.unlink(missing_ok=True)
            continue
        try:
            released += Session(account, record).release()
        except ColabError as exc:
            problem = exc
    if problem:
        raise problem
    return released


class Remote:
    """The computer that upload(), follow() and fetch_results() work with. compute_client.py has the other one."""
    place = ""  # its name in the texts for the user

    def __init__(self, stop, offline=lambda: None):
        self.stop, self.offline = stop, offline

    def refresh(self, failures):
        """Prepare the next attempt of a request."""

    def keep_alive(self):
        pass

    def persistent(self, function, *args):
        """Repeat until it works. The computer may sleep or lose its network."""
        failures = answered = 0
        unreachable = 0.0
        while True:
            started = time.monotonic()
            try:
                self.refresh(failures)
                return function(*args)
            except ColabError as exc:
                if exc.code != "network":
                    raise
                failures, answered = failures + 1, answered + exc.answered
                wait = min(30, 2 ** failures)
                if not exc.answered:
                    # A longer attempt was interrupted by sleep, which does not count.
                    unreachable += min(120, time.monotonic() - started) + wait
                if answered >= ATTEMPTS or unreachable > OFFLINE_SECONDS:
                    raise
                if failures == 2:
                    self.offline()
                pause(self.stop, wait)

    def get(self, path, size, sha256):
        def fetch():
            content = self.download(path)
            if len(content) != size or hashlib.sha256(content).hexdigest() != sha256:
                raise ColabError("network", f"A file from {self.place} arrived damaged.", answered=True)
            return content
        return self.persistent(fetch)


class Machine(Remote):
    """Files and kernel of the assigned machine. Every call here can be repeated without harm."""
    place = "Google Colab"

    def __init__(self, session, stop, offline=lambda: None):
        super().__init__(stop, offline)
        self.session = session
        self.http, self.lock = http_session(), threading.Lock()
        self.kernel = self.socket = self.identity = None
        self.last_ping = 0.0

    def connect(self, proxy):
        try:
            url, self.token = str(proxy["url"]).rstrip("/"), str(proxy["token"])
            self.expires = time.time() + int(proxy.get("tokenExpiresInSeconds", 0))
        except (KeyError, TypeError, ValueError):
            url = ""
        if urlsplit(url).scheme != "https":
            raise ColabError("network", "Google Colab returned no address for the session.", answered=True)
        self.url = url

    def renew(self):
        """Address and token of a machine expire. A machine that is no longer listed is gone."""
        for wait in (5, 0):
            item = self.session.account.assignments().get(self.session.record["endpoint"])
            if item is not None:
                return self.connect(item.get("runtimeProxyInfo"))
            pause(self.stop, wait)
        raise ColabError("session_lost", "Google ended the Colab session. Retry the job to run the remaining models.")

    def keep_alive(self):
        if time.time() - self.last_ping >= KEEP_ALIVE_SECONDS:
            self.last_ping = time.time()
            try:
                self.session.account.call("GET", f"/tun/m/{self.session.record['endpoint']}/keep-alive/",
                                          headers={"X-Colab-Tunnel": "Google"}, timeout=(5, 10))
            except ColabError:
                pass  # The next call notices a real loss.

    def refresh(self, failures):
        if failures or time.time() > self.expires - 300:
            with self.lock:
                self.renew()

    def headers(self):
        return {"X-Colab-Runtime-Proxy-Token": self.token, **CLIENT}

    def files(self, method, path, **options):
        kind = "api/contents" if method == "PUT" else "files"
        response = request(self.http, method, f"{self.url}/{kind}/{path.strip('/')}", headers=self.headers(),
                           timeout=(15, 120), **options)
        if response.status_code not in (200, 201):
            raise ColabError("network", f"Google Colab did not accept a file request (HTTP {response.status_code}).", answered=True)
        return response.content

    def announce(self, folder, manifest):
        self.put(f"{folder}/manifest.json", json.dumps(manifest).encode())

    def waiting(self, state):
        return "Installing TotalSegmentator on the Colab machine" if state["phase"] in ("unpacking", "installing") else None

    def make_folder(self, path):
        self.persistent(lambda: self.files("PUT", path, json={"type": "directory"}))

    def put(self, path, content):
        payload = {"type": "file", "format": "base64", "content": base64.b64encode(content).decode()}
        self.persistent(lambda: self.files("PUT", path, json=payload))

    def download(self, path):
        return self.files("GET", path)

    def disconnect(self):
        socket, self.socket = self.socket, None
        if socket is not None:
            try:
                socket.close()
            except Exception:
                pass

    def call(self, folder, function, *args):
        """Call a function of the worker module in the notebook kernel. Its reply is one line of JSON."""
        code = (f"import json, sys\nif {folder!r} not in sys.path: sys.path.insert(0, {folder!r})\nimport worker\n"
                f"print('RTSEG ' + json.dumps(worker.{function}(*json.loads({json.dumps([folder, *args])!r}))))")
        for line in self.execute(code).splitlines():
            if line.startswith("RTSEG "):
                try:
                    return json.loads(line[6:])
                except ValueError:
                    break
        raise ColabError("network", "Google Colab did not return a complete answer.", answered=True)

    def execute(self, code, timeout=90):
        import websocket
        try:
            if self.socket is None:
                self.open_kernel(websocket)
            return self.exchange(websocket, code, timeout)
        except (websocket.WebSocketException, OSError, ValueError, KeyError) as exc:
            self.disconnect()
            raise ColabError("network", f"The connection to Google Colab was lost ({type(exc).__name__}).",
                             answered=not isinstance(exc, OSError)) from None
        except ColabError:
            self.disconnect()
            raise

    def open_kernel(self, websocket):
        import requests
        response = request(self.http, "GET", f"{self.url}/api/kernels", headers=self.headers())
        kernels = json.loads(response.text) if response.status_code == 200 else None
        if not isinstance(kernels, list):
            raise ColabError("network", f"Google Colab did not list its kernels (HTTP {response.status_code}).", answered=True)
        if self.kernel not in [item["id"] for item in kernels]:
            response = request(self.http, "POST", f"{self.url}/api/kernels", headers=self.headers(), json={"name": "python3"})
            if response.status_code != 201:
                raise ColabError("network", f"Google Colab did not start a kernel (HTTP {response.status_code}).", answered=True)
            self.kernel = json.loads(response.text)["id"]
        # Colab drops a connection whose messages name another session than its address.
        self.identity = uuid.uuid4().hex
        self.socket = websocket.create_connection(
            f"wss{self.url.removeprefix('https')}/api/kernels/{self.kernel}/channels?session_id={self.identity}",
            header=[f"{name}: {value}" for name, value in self.headers().items()], timeout=30,
            sslopt={"ca_certs": os.environ.get("REQUESTS_CA_BUNDLE") or requests.certs.where()})
        self.socket.settimeout(1)

    def exchange(self, websocket, code, timeout):
        message = uuid.uuid4().hex
        self.socket.send(json.dumps({
            "channel": "shell", "parent_header": {}, "metadata": {}, "buffers": [],
            "header": {"msg_id": message, "msg_type": "execute_request", "username": "", "session": self.identity, "version": "5.3"},
            "content": {"code": code, "silent": False, "store_history": False, "user_expressions": {},
                        "allow_stdin": False, "stop_on_error": True}}))
        output, waiting, deadline = [], {"idle", "reply"}, time.monotonic() + timeout
        while waiting:
            if self.stop.is_set():
                raise cancelled()
            if time.monotonic() > deadline:
                raise ColabError("network", "Google Colab did not answer in time.")
            try:
                answer = json.loads(self.socket.recv())
            except websocket.WebSocketTimeoutException:
                continue
            kind, content = answer.get("msg_type") or answer["header"]["msg_type"], answer["content"]
            if kind == "status" and content.get("execution_state") in ("dead", "restarting"):
                raise ColabError("network", "The Colab kernel restarted.", answered=True)
            if answer.get("parent_header", {}).get("msg_id") != message:
                continue
            if kind == "stream" and content.get("name") == "stdout":
                output.append(content["text"])
            elif kind == "status" and content.get("execution_state") == "idle":
                waiting.discard("idle")
            elif kind == "execute_reply":
                waiting.discard("reply")
        return "".join(output)


def pack_job(job, tasks, app_root, target, stop):
    """Write the archive: the images without identity and, with app_root, the program files. Nothing else of the job."""
    def add(archive, name, content):
        # ZipInfo keeps no user name, no path and no time of this computer.
        archive.writestr(zipfile.ZipInfo(name), content, zipfile.ZIP_DEFLATED, 6)
    with zipfile.ZipFile(target, "w", allowZip64=True) as archive:
        if app_root is not None:
            for pattern in ("*.py", "requirements*.txt", "catalog/*.json", "labels/*.json"):
                for path in sorted(Path(app_root).glob(pattern)):
                    add(archive, f"app/{path.relative_to(app_root).as_posix()}", path.read_bytes())
            add(archive, "job/job.json", json.dumps({"models": tasks}))
        identity = deidentify_series(job / "input", lambda name, content: add(archive, f"job/input/{name}", content),
                                     cancelled=stop.is_set)
    if stop.is_set():
        raise cancelled()
    return identity


@contextmanager
def packed(job, tasks, app_root, report, stop):
    """(workspace, archive, identity) for one upload. The workspace disappears with everything in it."""
    for left in job.glob(".colab-*"):  # An earlier run of the app was killed.
        shutil.rmtree(left, ignore_errors=True)
    workspace = Path(tempfile.mkdtemp(prefix=".colab-", dir=job))
    try:
        report("Removing the patient identity from the images", None, status="transferring")
        archive = workspace / "upload.zip"
        try:
            identity = pack_job(job, tasks, app_root, archive, stop)
        except DeidentificationError as exc:
            raise ColabError("input", f"{exc} No image was sent.") from None
        yield workspace, archive, identity
    finally:
        shutil.rmtree(workspace, ignore_errors=True)


def capital(text):
    return text[0].upper() + text[1:]


def upload(machine, folder, archive, tasks, report):
    """Send the archive in parts and repeat the parts that did not arrive intact."""
    size, whole = archive.stat().st_size, hashlib.sha256()
    parts, arrived = [], set()

    def read(index):
        with archive.open("rb") as source:
            source.seek(index * PART_BYTES)
            return source.read(PART_BYTES)
    for index in range(-(-size // PART_BYTES)):
        content = read(index)
        whole.update(content)
        parts.append({"name": f"part-{index:05d}", "size": len(content), "sha256": hashlib.sha256(content).hexdigest()})

    def send(index):
        machine.put(f"{folder}/{parts[index]['name']}", read(index))
        arrived.add(index)

    def progress():
        done = sum(parts[index]["size"] for index in list(arrived))
        report(f"Uploading the images without patient identity to {machine.place}", int(100 * done / size),
               status="transferring", transferred_bytes=done, total_bytes=size)

    interruptible(machine.stop, machine.announce, folder, {"parts": parts, "sha256": whole.hexdigest(), "tasks": tasks})
    for _ in range(ATTEMPTS):
        pool = concurrent.futures.ThreadPoolExecutor(UPLOADS)
        try:
            pending = {pool.submit(send, index) for index in range(len(parts)) if index not in arrived}
            while pending:
                done, pending = concurrent.futures.wait(pending, timeout=0.5, return_when="FIRST_COMPLETED")
                for future in done:
                    future.result()
                if machine.stop.is_set():
                    raise cancelled()
                machine.keep_alive()
                if done:
                    progress()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        report("Checking the upload", None, status="transferring")
        bad = interruptible(machine.stop, machine.persistent, machine.call, folder, "start").get("bad")
        if not bad:
            return
        arrived.difference_update(index for index, part in enumerate(parts) if part["name"] in bad)
    raise ColabError("network", f"The images did not arrive intact on {machine.place}. Try again.")


def fetch_results(machine, folder, job, task, files, identity, workspace):
    """Download, verify and restore the files of one task, then put them into the output folder."""
    allowed = [f"{task}{suffix}" for suffix in RESULT_SUFFIXES]
    names = [entry["name"] for entry in files]
    if len(set(names)) != len(names) or not set(names) <= set(allowed) or allowed[0] not in names:
        raise ColabError("worker", f"{capital(machine.place)} returned unexpected files for {task}.")
    ready = []
    for index, entry in enumerate(files):
        size = int(entry["size"])
        if not 0 < size <= MAX_RESULT_BYTES:
            raise ColabError("worker", f"{capital(machine.place)} returned a result of an impossible size for {task}.")
        packed, raw = workspace / "result.gz", workspace / "result"
        with packed.open("wb") as target:
            for number, part in enumerate(entry["parts"]):
                target.write(interruptible(machine.stop, machine.get, f"{folder}/out/{task}-{index}-{number:05d}",
                                           int(part["size"]), part["sha256"]))
                machine.keep_alive()
        whole, length = hashlib.sha256(), 0
        try:
            with gzip.open(packed) as source, raw.open("wb") as target:
                while chunk := source.read(1024 ** 2):
                    length += len(chunk)
                    if length > size:
                        break
                    whole.update(chunk)
                    target.write(chunk)
        except (OSError, EOFError):
            length = -1
        if length != size or whole.hexdigest() != entry["sha256"]:
            raise ColabError("worker", f"The result of {task} is damaged.")
        restored = workspace / entry["name"]
        if entry["name"].endswith(".dcm"):
            identity.restore_rtstruct(raw, restored)
        else:
            text = identity.restore_text(raw.read_text())
            json.loads(text)
            restored.write_text(text)
        ready.append(restored)
    output = job / "output"
    output.mkdir(exist_ok=True)
    # The structure set comes last: its presence means that the task is complete.
    for path in sorted(ready, key=lambda path: path.suffix == ".dcm"):
        replace_file(path, output / path.name)


def empty_prediction(message):
    from app import is_empty_prediction
    return is_empty_prediction(RuntimeError(message))


def follow(machine, folder, job, tasks, identity, workspace, report, on_result):
    """Watch the worker, copy its logs and collect each task as soon as it ends."""
    from job_progress import task_detail
    offsets, settled, total = {}, set(), len(tasks)
    for task in tasks:
        (job / f"{task}.log").unlink(missing_ok=True)
    while True:
        machine.keep_alive()
        answer = interruptible(machine.stop, machine.persistent, machine.call, folder, "status", offsets)
        state, logs = answer.get("state") or {"phase": "unpacking", "tasks": {}}, answer.get("logs", {})
        for task in tasks:
            if task in logs:
                offsets[task] = logs[task]["offset"]
                with (job / f"{task}.log").open("a", encoding="utf-8") as log:
                    log.write(identity.restore_text(logs[task]["text"]))
        for index, task in enumerate(tasks, 1):
            record = state["tasks"].get(task, {})
            # A model shows as running only when the results before it are here, because cancelling keeps just those.
            if record.get("status") == "running" and settled.issuperset(tasks[:index - 1]):
                fields = {name: value for name, value in record["progress"].items() if name.startswith("stage")}
                fields["stage_started"] += time.time() - answer["now"]  # That computer has its own clock.
                report(task_detail(task, index, total, fields), None, status="processing", current_task=task,
                       model_index=index, model_total=total, **fields)
            # The log explains a result, so it is complete before the result is announced.
            if task in settled or record.get("status") not in ("done", "failed") or task in logs:
                continue
            settled.add(task)
            if record["status"] == "failed":
                message = identity.restore_text(str(record.get("error") or "The model failed without a message."))
                on_result(task, "empty" if empty_prediction(message) else "failed", message)
                continue
            report(f"{task} ({index}/{total}): retrieving the result", None, status="retrieving", current_task=task,
                   model_index=index, model_total=total)
            try:
                fetch_results(machine, folder, job, task, record.get("files") or [], identity, workspace)
            except (ColabError, DeidentificationError, KeyError, TypeError, ValueError) as exc:
                if isinstance(exc, ColabError) and exc.code != "worker":
                    raise
                on_result(task, "failed", f"The result could not be used. {exc}")
            else:
                on_result(task, "done", "")
        if len(settled) == total:
            return
        if state["phase"] == "failed":
            message = state.get("error") or f"The program on {machine.place} stopped."
            raise ColabError("no_gpu" if state.get("code") == "no_gpu" else "worker", identity.restore_text(message))
        if not answer.get("alive") and state["phase"] != "finished":
            raise ColabError("worker", f"The program on {machine.place} stopped unexpectedly. "
                             + identity.restore_text(str(answer.get("tail", ""))))
        waiting = machine.waiting(state)
        if waiting:
            report(waiting, None, status="processing")
        if not any(state["tasks"].get(task, {}).get("status") in ("done", "failed") for task in logs):
            pause(machine.stop, POLL_SECONDS)


def run_tasks(job, tasks, *, account, app_root, gpu="T4", report, on_result, stop):
    """Run tasks of one job on a Colab GPU and put the verified results into job/output.

    report(detail, progress=None, **fields) describes the work; the fields are those of job.json, including status.
    on_result(task, "done" | "empty" | "failed", message) follows each task. ColabError means that the session failed;
    results announced before stay valid. The machine is released in every case.
    """
    job, tasks = Path(job), list(dict.fromkeys(tasks))
    unsupported = [task for task in tasks if task not in TASKS]
    if unsupported or not tasks:
        raise ColabError("input", f"These models cannot run on Google Colab: {', '.join(unsupported) or 'none selected'}.")
    if gpu not in GPUS:
        raise ColabError("no_gpu", f"Choose one of these GPU types: {', '.join(GPUS)}.")
    with packed(job, tasks, app_root, report, stop) as (workspace, archive, identity):
        report(f"Starting a {gpu} GPU on Google Colab", None, status="transferring", total_bytes=archive.stat().st_size,
               transferred_bytes=0)
        session = Session.create(account, gpu)
        try:
            try:
                answer = interruptible(stop, session.assign, stop, abandoned=session.close)
            except ColabError as exc:
                if exc.handed_over:  # Google is still answering. The abandoned request releases the machine.
                    session = None
                raise
            machine = Machine(session, stop, offline=lambda: report(
                "Google Colab does not answer. The work continues there and the app keeps trying to reconnect", None))
            machine.connect(answer["runtimeProxyInfo"])
            folder = f"{REMOTE}/rtseg-{uuid.uuid4().hex[:12]}"
            try:
                interruptible(stop, machine.make_folder, folder)
                interruptible(stop, machine.put, f"{folder}/worker.py", (Path(app_root) / WORKER).read_bytes())
                upload(machine, folder, archive, tasks, report)
                archive.unlink()
                follow(machine, folder, job, tasks, identity, workspace, report, on_result)
            finally:
                machine.disconnect()
        finally:
            if session is not None:
                release(session.close)


def release(close):
    """Give the machine or the job back. The app does not wait longer than 20 seconds for it."""
    closing = threading.Thread(target=close, name="release", daemon=True)
    closing.start()
    closing.join(20)
