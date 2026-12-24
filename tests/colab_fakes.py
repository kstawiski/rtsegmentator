"""Google's sign-in, session service and virtual machine, played by this computer. Nothing here uses the network."""
import base64
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit

import requests
import websocket

import colab_backend

ACCESS, REFRESH, SECRET = "ya29.ACCESS-TOKEN", "1//REFRESH-TOKEN", "CLIENT-SECRET"
PROXY = "PROXY-TOKEN"
KEYS = (ACCESS, REFRESH, SECRET, PROXY)
CONFIG = {"client_id": "client", "client_secret": SECRET, "auth_uri": "https://accounts.google.com/auth",
          "token_uri": "https://oauth2.googleapis.com/token"}


def id_token(email):
    return "h." + base64.urlsafe_b64encode(json.dumps({"email": email}).encode()).decode().rstrip("=") + ".s"


def reply(code=200, value=None, content=b""):
    text = value if isinstance(value, str) else "" if value is None else json.dumps(value)
    return SimpleNamespace(status_code=code, text=text, content=content or text.encode())


def local(path):
    """The file behind a path of the machine. On Windows the path starts with a drive."""
    return Path(path.lstrip("/") if os.name == "nt" else path)


class Google:
    """answers[(method, path)] holds replies or exceptions that come before the normal behaviour."""

    def __init__(self, folder):
        self.folder, self.answers, self.requests = folder, {}, []
        self.machines, self.uploaded = {}, []
        self.scope = " ".join(colab_backend.SCOPES)
        self.gpus, self.kernels = ["T4", "L4"], []
        self.environment = dict(os.environ)
        self.socket_faults = []

    def fail(self, method, path, *answers):
        self.answers.setdefault((method, path), []).extend(answers)

    def request(self, method, url, headers=None, params=None, json=None, data=None, timeout=None):
        assert timeout, "every request has a time limit"
        address = urlsplit(url)
        assert address.scheme == "https" and not any(key in url for key in KEYS), "no secret in an address"
        self.requests.append((method, address.path))
        name = "/tun/m/unassign" if "/unassign/" in address.path else address.path
        for key in ((method, name), (method, "*")):
            if self.answers.get(key):
                answer = self.answers[key].pop(0)
                if isinstance(answer, Exception):
                    raise answer
                if callable(answer):
                    answer = answer()
                if answer is not None:
                    return answer
        if address.hostname == "oauth2.googleapis.com":
            return self.sign_in(address.path, data)
        if address.hostname == "colab.research.google.com":
            assert headers["Authorization"] == f"Bearer {ACCESS}"
            return self.sessions(method, address.path, params, headers)
        assert headers["X-Colab-Runtime-Proxy-Token"] == PROXY
        return self.machine(method, unquote(address.path), json)

    def sign_in(self, path, data):
        if path == "/revoke":
            return reply()
        assert data["client_secret"] == SECRET
        value = {"access_token": ACCESS, "expires_in": 3599, "scope": self.scope, "id_token": id_token("me@example.org")}
        if data["grant_type"] == "authorization_code":
            if data["code"] != "4/0Good-Code_x":
                return reply(400, {"error": "invalid_grant", "error_description": f"Malformed {data['code']}"})
            value["refresh_token"] = REFRESH
        return reply(200, value)

    def listed(self, endpoint):
        return {"endpoint": endpoint, "accelerator": "T4",
                "runtimeProxyInfo": {"token": PROXY, "tokenExpiresInSeconds": 3600, "url": "https://8080-vm.colab.dev"}}

    def sessions(self, method, path, params, headers):
        if path == "/tun/m/ccu-info":
            return reply(200, {"currentBalance": 12.5, "consumptionRateHourly": 0, "assignmentsCount": len(self.machines),
                               "eligibleGpus": self.gpus})
        if path == "/tun/m/assignments":
            return reply(200, {"assignments": [self.listed(name) for name in self.machines]})
        if path == "/tun/m/assign":
            owned = [name for name, request_id in self.machines.items() if request_id == params["nbh"]]
            if owned:
                return reply(200, ")]}'\n" + json.dumps(self.listed(owned[0])))
            if method == "GET":
                return reply(200, ")]}'\n" + json.dumps({"token": "xsrf"}))
            assert headers["X-Goog-Colab-Token"] == "xsrf"
            self.machines[f"m-{len(self.requests)}"] = params["nbh"]
            return self.sessions("GET", path, params, headers)
        if "/unassign/" in path:
            if method == "GET":
                return reply(200, {"token": "xsrf"})
            self.machines.pop(path.rsplit("/", 1)[1], None)
            self.stop_machine()
            return reply()
        assert path.endswith("/keep-alive/"), path
        return reply()

    def machine(self, method, path, value):
        if path == "/api/kernels":
            if method == "POST":
                self.kernels.append({"id": f"kernel-{len(self.kernels)}"})
                return reply(201, self.kernels[-1])
            return reply(200, self.kernels)
        if method == "PUT":
            target = local(path.removeprefix("/api/contents"))
            assert self.folder in target.parents
            if value["type"] == "directory":
                target.mkdir(parents=True)
            else:
                content = base64.b64decode(value["content"])
                self.uploaded.append((target.name, content))
                target.write_bytes(content)
            return reply(201, {})
        target = local(path.removeprefix("/files"))
        assert self.folder in target.parents
        return reply(200, content=target.read_bytes()) if target.is_file() else reply(404)

    def connect(self, url, header, **options):
        assert not any(key in url for key in KEYS)
        assert f"X-Colab-Runtime-Proxy-Token: {PROXY}" in header
        return Socket(self, url.rpartition("session_id=")[2])

    def stop_machine(self):
        for path in self.folder.glob("rtseg-*/pid.json"):
            try:
                os.killpg(json.loads(path.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


class Socket:
    def __init__(self, google, identity):
        self.google, self.identity, self.answers = google, identity, []

    def settimeout(self, seconds):
        pass

    def close(self):
        pass

    def send(self, text):
        message = json.loads(text)
        assert message["header"]["session"] == self.identity, "Colab closes the connection otherwise"
        if self.google.socket_faults:
            fault = self.google.socket_faults.pop(0)
            if fault is not None:
                raise fault
        done = subprocess.run([sys.executable, "-c", message["content"]["code"]], capture_output=True, text=True,
                              env=self.google.environment, cwd=self.google.folder)
        assert not done.returncode, done.stderr
        parent = {"msg_id": message["header"]["msg_id"]}
        middle = len(done.stdout) // 2

        def answer(kind, **content):
            return json.dumps({"msg_type": kind, "parent_header": parent, "content": content})
        self.answers = [
            json.dumps({"msg_type": "stream", "parent_header": {"msg_id": "other"}, "content": {"name": "stdout", "text": "RTSEG {}\n"}}),
            answer("status", execution_state="busy"),
            answer("stream", name="stderr", text="RTSEG noise"),
            answer("stream", name="stdout", text=done.stdout[:middle]), answer("stream", name="stdout", text=done.stdout[middle:]),
            answer("execute_reply", status="ok"), answer("status", execution_state="idle")]

    def recv(self):
        if not self.answers:
            raise websocket.WebSocketTimeoutException("quiet")
        return self.answers.pop(0)


def offline(kind=requests.ConnectionError):
    return kind(f"https://host/?token={PROXY} Authorization: Bearer {ACCESS}")
