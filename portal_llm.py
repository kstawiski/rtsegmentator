"""Administrator settings for the language-model endpoint, and note reading on the targets page.

The settings live in llm.json (mode 0600) in PORTAL_CONFIG_DIR, by default <PORTAL_DATA>/.config.
The API key is write-only: no route returns it. An administrator password, stored as an scrypt
hash in admin.json beside it, protects every settings route. Set the first one on the server:

    python portal_llm.py set-admin-password --data PORTAL_DATA

The desktop app needs no password, because only its own window reaches the service.

Clinicians can ask the configured model to propose answers from a clinical note. The portal
neither stores nor logs the note. Without the administrator's patient-data approval, the
portal sends only notes the user marks as invented (synthetic).
"""
import argparse
import getpass
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from clinical_llm import facts as llm_facts
from clinical_llm.transport import Client, endpoint
from clinical_llm.transport import post as transport_post
from platform_support import WINDOWS, make_private, read_text, replace_file
from target_http import PrivateRoute

COOKIE = "rtseg_admin"
SESSION_SECONDS = 8 * 3600
MIN_PASSWORD = 12
# Wrong passwords in LOCK_WINDOW seconds: from one address, and from all of them.
LOCK_FAILURES, LOCK_TOTAL, LOCK_WINDOW = 10, 200, 600
SCRYPT = dict(n=2 ** 14, r=8, p=1)
TEST_NOTE = "Synthetic test note. This text describes no patient and answers no clinical question."
DEFAULTS = dict(base_url="", model="", timeout_seconds=120, max_output_tokens=None,
                max_input_chars=20000, patient_data_approved=False)
PRINTABLE = re.compile(r"[\x20-\x7e]*")
READABLE = "Other accounts on the server could read {}. "
UNPROTECTED = READABLE + ("The portal cannot close it. Set PORTAL_CONFIG_DIR to a folder on a local disk "
                          "that belongs to the account running the portal.")


def config_dir(data, override=None):
    return Path(override or os.environ.get("PORTAL_CONFIG_DIR") or Path(data) / ".config")


def origin(base):
    """Scheme, host and port: the address an API key belongs to."""
    try:
        parts = urlsplit(base)
        return parts.scheme, parts.hostname, parts.port or {"http": 80, "https": 443}.get(parts.scheme)
    except ValueError:
        return None


def hash_password(password, salt=None):
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, dklen=32, **SCRYPT)
    return dict(scheme="scrypt", salt=salt.hex(), hash=digest.hex(), **SCRYPT)


def check_password(password, record):
    try:
        if record.get("scheme") != "scrypt":
            return False
        params = {k: int(record[k]) for k in ("n", "r", "p")}
        digest = hashlib.scrypt(password.encode(), salt=bytes.fromhex(record["salt"]), dklen=32, **params)
        return hmac.compare_digest(digest.hex(), record["hash"])
    except (KeyError, TypeError, ValueError):
        return False


def write_private(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    make_private(path.parent)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(4)}")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=1)
            handle.write("\n")
        replace_file(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class Login(BaseModel):
    model_config = ConfigDict(extra="forbid")
    password: str = Field(max_length=1024)


class PasswordChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    current_password: str = Field(max_length=1024)
    new_password: str = Field(max_length=1024)


class ModelList(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_url: str = Field(max_length=500)
    api_key: str | None = Field(None, max_length=4096)


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    base_url: str = Field("", max_length=500)
    model: str = Field("", max_length=200)
    api_key: str | None = Field(None, max_length=4096)
    clear_api_key: bool = False
    timeout_seconds: int = Field(120, ge=1, le=3600)
    max_output_tokens: int | None = Field(None, ge=1, le=1_000_000)
    max_input_chars: int = Field(20000, ge=1, le=1_000_000)
    patient_data_approved: bool = False
    # Repeats an existing approval for the endpoint and model named in this request.
    patient_data_confirmed: bool = False


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(max_length=1_000_000)
    synthetic: bool = False


class LLMService:
    def __init__(self, data, transport=transport_post, *, password=True):
        """password=False: only the user of this computer reaches the service, as in the desktop app."""
        self.password = password
        self.own = {} if password else {"own_settings": True}  # The page then speaks to that user.
        self.root = config_dir(data)
        self.settings_path = self.root / "llm.json"
        self.admin_path = self.root / "admin.json"
        self.transport = transport
        self.sessions, self.failures, self.warnings = {}, [], {}
        self.lock = threading.Lock()
        self.protect()
        self.router = APIRouter(prefix="/api/v1", tags=["automation"], route_class=PrivateRoute)
        if password:
            self.password_routes()
        self.routes()

    # Stored state -------------------------------------------------------------------------
    def read(self, path):
        try:
            return json.loads(read_text(path))
        except (OSError, ValueError):
            return None

    def save(self, path, data):
        try:
            write_private(path, data)
        except OSError as exc:
            raise HTTPException(500, f"The portal could not write {path.name} ({exc.strerror}).") from None

    def protect(self):
        """Close settings files that other accounts can read. The warning stays until the file is saved again."""
        for path, advice in ((self.settings_path, "Replace the API key"), (self.admin_path, "Change the password")):
            try:
                info = path.stat()
            except OSError:
                continue
            if info.st_mode & 0o077 and not WINDOWS:  # Windows has no such mode; make_private closes the folder.
                closed = False
                if info.st_uid == os.geteuid():
                    try:
                        os.chmod(path, 0o600)
                        # Some network shares accept the change and ignore it.
                        closed = not path.stat().st_mode & 0o077
                    except OSError:
                        pass
                self.warnings[path] = info.st_mtime_ns, (
                    READABLE + f"The portal has now closed it. {advice} if other people use that server."
                    if closed else UNPROTECTED).format(path.name)
            elif path in self.warnings and self.warnings[path][0] != info.st_mtime_ns:
                del self.warnings[path]
        return [text for _, text in self.warnings.values()]

    def settings(self):
        stored = self.read(self.settings_path)
        return {**DEFAULTS, **(stored if isinstance(stored, dict) else {})}

    def public(self):
        s = self.settings()
        key = s.get("api_key") or ""
        return dict(base_url=s["base_url"], model=s["model"], timeout_seconds=s["timeout_seconds"],
                    max_output_tokens=s["max_output_tokens"], max_input_chars=s["max_input_chars"],
                    patient_data_approved=s["patient_data_approved"], api_key_set=bool(key),
                    api_key_hint=("…" + key[-4:]) if len(key) >= 12 else ("set" if key else None),
                    updated=s.get("updated"), source="portal" if self.settings_path.is_file() else
                    ("environment" if self.environment()[0] else None))

    def key_for(self, base, typed):
        """The typed key, or the saved one if it was saved for this address."""
        if typed is not None:
            if not typed.strip() or not PRINTABLE.fullmatch(typed.strip()):
                raise HTTPException(400, "The API key must be printable text without line breaks.")
            return typed.strip()
        saved = self.settings()
        return (saved.get("api_key") or "") if origin(base) == origin(saved["base_url"]) else ""

    def environment(self, synthetic=False):
        """The client that the server environment describes, or the reason why it cannot be used."""
        try:
            return Client.configured(self.transport, synthetic=synthetic), None
        except ValueError as exc:
            return None, f"The portal cannot use the RTSEG_LLM settings of the server environment. {exc}"

    def client(self, synthetic):
        """The configured client, from the portal settings or else the environment."""
        if self.settings_path.is_file():
            s = self.settings()
            if not s["base_url"] or not s["model"]:
                return None
            return Client(s["base_url"].rstrip("/"), s["model"], s.get("api_key") or "", s["timeout_seconds"],
                          s["max_input_chars"], self.transport, synthetic, s["max_output_tokens"],
                          approved=s["patient_data_approved"] is True)
        return self.environment(synthetic)[0]

    def require_client(self, synthetic, only):
        client = self.client(synthetic=synthetic)
        if client is None:
            raise HTTPException(409, "No language model is configured. " +
                                ("Ask the administrator." if self.password else "Set one on the Admin page."))
        if not synthetic and not self.approved():
            raise HTTPException(403, ("The administrator has" if self.password else "You have") +
                                f" not approved this model for patient data. Use only {only}.")
        return client

    def approved(self):
        if self.settings_path.is_file():
            return self.settings()["patient_data_approved"] is True
        return os.environ.get("RTSEG_LLM_PATIENT_DATA_APPROVED") == "1"

    # Administrator sessions ---------------------------------------------------------------
    def admin_record(self):
        record = self.read(self.admin_path)
        if isinstance(record, dict):
            return record
        if self.admin_path.is_file():
            raise HTTPException(409, "The portal cannot read its password file. Set the password again "
                                     "on the server with the account that runs the portal.")
        raise HTTPException(409, "No administrator password is set on the server.")

    def signed_in(self, request):
        """A session belongs to the password it was opened with, so a new password ends it."""
        if not self.password:
            return True
        record = self.read(self.admin_path)
        current = record.get("hash") if isinstance(record, dict) else None
        with self.lock:
            now = time.time()
            self.sessions = {t: s for t, s in self.sessions.items() if s[0] > now and s[1] == current}
            return request.cookies.get(COOKIE) in self.sessions

    def check_login(self, request, password, refusal):
        """Return the password record. Count each attempt first, so parallel guesses cannot pass the limit."""
        record = self.admin_record()
        address = request.client.host if request.client else ""
        with self.lock:
            now = time.time()
            self.failures = [f for f in self.failures if f[0] > now - LOCK_WINDOW]
            if (len(self.failures) >= LOCK_TOTAL
                    or sum(a == address for _, a in self.failures) >= LOCK_FAILURES):
                raise HTTPException(429, "Too many failed attempts. Try again in 10 minutes.")
            self.failures.append((now, address))
        if not check_password(password, record):
            time.sleep(1)
            raise HTTPException(refusal, "Wrong password.")
        with self.lock:
            self.failures = [f for f in self.failures if f[1] != address]
        return record

    def open_session(self, request, response, record):
        token = secrets.token_urlsafe(32)
        with self.lock:
            self.sessions[token] = time.time() + SESSION_SECONDS, record["hash"]
        response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True, samesite="strict",
                            path="/api/v1", secure=request.url.scheme == "https")
        return dict(signed_in=True)

    def require_admin(self, request):
        if self.password:
            self.admin_record()
        if not self.signed_in(request):
            raise HTTPException(401, "Sign in as administrator.")
        # Cross-site forms cannot send JSON; require it for every change.
        if request.method != "GET" and request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
            raise HTTPException(415, "Send JSON.")

    def password_routes(self):
        r = self.router

        @r.post("/admin/login")
        def login(body: Login, request: Request, response: Response):
            return self.open_session(request, response, self.check_login(request, body.password, 401))

        @r.put("/admin/password")
        def change_password(body: PasswordChange, request: Request, response: Response):
            self.require_admin(request)
            if len(body.new_password) < MIN_PASSWORD or not body.new_password.strip():
                raise HTTPException(400, f"The new password needs at least {MIN_PASSWORD} characters, not only spaces.")
            self.check_login(request, body.current_password, 400)
            record = hash_password(body.new_password)
            self.save(self.admin_path, record)
            return self.open_session(request, response, record)

        @r.post("/admin/logout")
        def logout(request: Request, response: Response):
            self.require_admin(request)
            with self.lock:
                self.sessions.pop(request.cookies.get(COOKIE, ""), None)
            response.delete_cookie(COOKIE, path="/api/v1")
            return dict(signed_in=False)

    def routes(self):
        r = self.router

        @r.get("/admin/session")
        def session(request: Request):
            return dict(password_set=self.admin_path.is_file(), signed_in=self.signed_in(request), **self.own)

        @r.get("/admin/llm")
        def get_settings(request: Request):
            self.require_admin(request)
            unusable = None if self.settings_path.is_file() else self.environment()[1]
            return dict(self.public(), warnings=self.protect() + ([unusable] if unusable else []))

        @r.put("/admin/llm")
        def put_settings(body: Settings, request: Request):
            self.require_admin(request)
            base = body.base_url.strip().rstrip("/")
            model = body.model.strip()
            if not PRINTABLE.fullmatch(model) or not PRINTABLE.fullmatch(base):
                raise HTTPException(400, "Use printable characters only.")
            key = self.key_for(base, body.api_key)
            if bool(base) != bool(model):
                raise HTTPException(400, "Give both the endpoint address and the model, or neither.")
            if base:
                try:
                    endpoint(base)
                except ValueError as exc:
                    raise HTTPException(400, str(exc)) from None
            current = self.settings()
            notices = []
            if body.clear_api_key:
                key = ""
            elif base and current.get("api_key") and not key:
                notices.append("The endpoint address changed, so the saved API key was removed. "
                               "Enter the key for the new address.")
            approved = bool(base) and body.patient_data_approved
            if (approved and current["patient_data_approved"] and not body.patient_data_confirmed
                    and (base, model) != (current["base_url"], current["model"])):
                approved = False
                notices.append("The endpoint or the model changed, so the approval for patient data was withdrawn. "
                               "Tick it again only if it covers the new one.")
            stored = dict(base_url=base, model=model, api_key=key, timeout_seconds=body.timeout_seconds,
                          max_output_tokens=body.max_output_tokens, max_input_chars=body.max_input_chars,
                          patient_data_approved=approved,
                          updated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            self.save(self.settings_path, stored)
            return dict(self.public(), warnings=self.protect(), notices=notices)

        @r.post("/admin/llm/models")
        def list_models(body: ModelList, request: Request):
            self.require_admin(request)
            base = body.base_url.strip().rstrip("/")
            try:
                endpoint(base)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from None
            saved = self.settings()
            client = Client(base, "", self.key_for(base, body.api_key), saved["timeout_seconds"],
                            saved["max_input_chars"], self.transport)
            try:
                return dict(ok=True, models=client.models())
            except ValueError as exc:
                return dict(ok=False, message=str(exc), models=[])

        @r.post("/admin/llm/test")
        def test(request: Request):
            self.require_admin(request)
            client = self.client(synthetic=True)
            if client is None:
                raise HTTPException(409, "Save an endpoint address and model first.")
            identifier = next((p.stem for p in sorted((llm_facts.DATA / "protocols").glob("*.json"))
                               if not p.name.endswith(".verification.json")), None)
            started = time.time()
            try:
                proposal = llm_facts.propose(client, identifier, TEST_NOTE)
            except ValueError as exc:
                return dict(ok=False, message=str(exc), seconds=round(time.time() - started, 1))
            counts = {}
            for row in proposal["facts"].values():
                counts[row["status"]] = counts.get(row["status"], 0) + 1
            return dict(ok=True, model=proposal["model"], seconds=round(time.time() - started, 1),
                        protocol_id=identifier, statuses=counts)

        @r.get("/llm/status")
        def status():
            s = self.public()
            return dict(configured=self.client(synthetic=True) is not None,
                        model=s["model"] or None if s["source"] == "portal" else
                        (os.environ.get("RTSEG_LLM_MODEL") or None),
                        patient_data_approved=self.approved(), **self.own)

        @r.post("/guidelines/protocols/{pid}/propose-facts")
        def propose(pid: str, body: Proposal):
            if not re.fullmatch("[a-z0-9-]+", pid) or not (llm_facts.DATA / "protocols" / f"{pid}.json").is_file():
                raise HTTPException(404, "Unknown guideline.")
            if not body.text.strip():
                raise HTTPException(400, "Paste the clinical note first.")
            client = self.require_client(body.synthetic, "an invented note and tick “The note is invented”")
            try:
                return llm_facts.propose(client, pid, body.text)
            except ValueError as exc:
                raise HTTPException(502, str(exc)) from None


def read_password():
    if not sys.stdin.isatty():
        return sys.stdin.readline().rstrip("\r\n")
    password = getpass.getpass("New administrator password: ")
    if getpass.getpass("Repeat it: ") != password:
        sys.exit("The two passwords differ.")
    return password


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    setter = sub.add_parser("set-admin-password", help="Ask for the new password, or read it from standard input.")
    setter.add_argument("--data", default=os.environ.get("PORTAL_DATA") or str(Path(__file__).parent / "data"),
                        help="the portal's data folder (default: PORTAL_DATA)")
    setter.add_argument("--config-dir", help="the portal's settings folder, if it runs with PORTAL_CONFIG_DIR "
                                             "(default: PORTAL_CONFIG_DIR, else .config in the data folder)")
    args = parser.parse_args(argv)
    path = config_dir(args.data, args.config_dir) / "admin.json"
    if path.parent == Path(args.data) / ".config" and not Path(args.data).is_dir():
        parser.exit(2, f"{args.data} is not a folder. Give the portal's data folder with --data.\n")
    password = read_password()
    if len(password) < MIN_PASSWORD or not password.strip():
        parser.exit(2, f"The password needs at least {MIN_PASSWORD} characters, not only spaces.\n")
    write_private(path, hash_password(password))
    print(f"Administrator password set in {path}. Earlier sessions have ended.")
    if path.stat().st_mode & 0o077 and not WINDOWS:
        print("Warning: " + UNPROTECTED.format(path.name))


if __name__ == "__main__":
    main()
