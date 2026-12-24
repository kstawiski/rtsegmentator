"""Administrator settings and note proposals. All model answers originate in this process."""
import io
import json
import os
import stat

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

import portal_llm
from clinical_llm.transport import Client
from system_helpers import is_private

GTV = "rectum-gtv-estro-2026"
BOOST = "nodal_boost_planned"
NOTE = "No nodal boost is planned."
PASSWORD = "correct horse battery"
KEY = "fake-key-0123456789abcdef"


class Fake:
    """Answers every question it is offered with False, citing the whole note."""
    def __init__(self, status=200, body=None):
        self.requests, self.status, self.body = [], status, body

    def __call__(self, url, headers, body, timeout):
        if body is None:
            self.requests.append((url, headers, None, timeout))
            return self.status, self.body
        payload = json.loads(body)
        self.requests.append((url, headers, payload, timeout))
        if self.status != 200:
            return self.status, self.body
        data = json.loads(payload["messages"][1]["content"])
        answers = [dict(id=k, value=False if k == BOOST else None, excerpts=[data["text"]] if k == BOOST else [])
                   for k in data["questions"]]
        return 200, json.dumps(dict(model="scripted", choices=[dict(message=dict(
            content=json.dumps(dict(answers=answers))))])).encode()


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    for name in ("BASE_URL", "MODEL", "API_KEY", "PATIENT_DATA_APPROVED", "ALLOW_PLAIN_HTTP",
                 "TIMEOUT_SECONDS", "MAX_INPUT_CHARS", "MAX_OUTPUT_TOKENS"):
        monkeypatch.delenv("RTSEG_LLM_" + name, raising=False)
    monkeypatch.delenv("PORTAL_CONFIG_DIR", raising=False)
    monkeypatch.setattr(portal_llm.time, "sleep", lambda _: None)


@pytest.fixture
def service(tmp_path):
    fake = Fake()
    llm = portal_llm.LLMService(tmp_path, fake)
    app = FastAPI()
    app.include_router(llm.router)
    llm.fake, llm.app = fake, app
    llm.http = TestClient(app)
    return llm


def set_password(tmp_path, monkeypatch, password=PASSWORD):
    monkeypatch.setattr("sys.stdin", io.StringIO(password + "\n"))
    portal_llm.main(["set-admin-password", "--data", str(tmp_path)])


def sign_in(service):
    response = service.http.post("/api/v1/admin/login", json=dict(password=PASSWORD))
    assert response.status_code == 200, response.text
    return response


SETTINGS = dict(base_url="https://api.example.test/v1/", model="example-model", api_key=KEY,
                timeout_seconds=30, max_output_tokens=None, max_input_chars=5000, patient_data_approved=False)


def test_password_cli(tmp_path, monkeypatch, capsys):
    for refused in ("short", " " * 12):
        with pytest.raises(SystemExit) as stop:
            set_password(tmp_path, monkeypatch, refused)
        assert stop.value.code == 2 and not (tmp_path / ".config/admin.json").exists()
    set_password(tmp_path, monkeypatch)
    record = tmp_path / ".config/admin.json"
    assert is_private(record) and is_private(record.parent)
    assert PASSWORD not in record.read_text() and PASSWORD not in capsys.readouterr().out
    assert portal_llm.check_password(PASSWORD, json.loads(record.read_text()))
    assert not portal_llm.check_password(PASSWORD + "x", json.loads(record.read_text()))
    assert not portal_llm.check_password(PASSWORD, {"scheme": "plain", "hash": PASSWORD})


@pytest.mark.skipif(os.name == "nt", reason="Windows has no file modes")
def test_password_cli_warns_about_a_readable_file(service, tmp_path, monkeypatch, capsys):
    set_password(tmp_path, monkeypatch)
    assert "Warning" not in capsys.readouterr().out
    replace = os.replace
    monkeypatch.setattr(portal_llm.os, "replace", lambda a, b: (a.chmod(0o644), replace(a, b)))
    set_password(tmp_path, monkeypatch)
    monkeypatch.setattr(portal_llm.os, "chmod", lambda *_: None)
    [warning] = service.protect()
    assert "admin.json" in warning and f"Warning: {warning}\n" in capsys.readouterr().out


def test_admin_routes_need_password_and_session(service, tmp_path, monkeypatch):
    http = service.http
    assert http.get("/api/v1/admin/session").json() == dict(password_set=False, signed_in=False)
    assert http.get("/api/v1/admin/llm").status_code == 409
    assert http.post("/api/v1/admin/login", json=dict(password=PASSWORD)).status_code == 409
    set_password(tmp_path, monkeypatch)
    assert http.get("/api/v1/admin/llm").status_code == 401
    assert http.put("/api/v1/admin/llm", json=SETTINGS).status_code == 401
    assert http.post("/api/v1/admin/llm/test").status_code == 401
    assert http.post("/api/v1/admin/login", json=dict(password="wrong password")).status_code == 401
    response = sign_in(service)
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie and "path=/api/v1" in cookie
    assert response.headers["cache-control"] == "private, no-store"
    assert http.get("/api/v1/admin/session").json()["signed_in"] is True
    # A cross-site form cannot send JSON; the settings routes refuse anything else.
    assert http.put("/api/v1/admin/llm", content=json.dumps(SETTINGS),
                    headers={"Content-Type": "text/plain"}).status_code in (415, 422)
    assert http.post("/api/v1/admin/llm/test", content=b"", headers={"Content-Type": "text/plain"}).status_code == 415
    # Another site on the same host can send the cookie, but not JSON. Without a session nothing happens.
    assert http.post("/api/v1/admin/logout", content="x=y", headers={"Content-Type": "text/plain"}).status_code == 415
    assert TestClient(service.app).post("/api/v1/admin/logout", json={}).status_code == 401
    assert http.get("/api/v1/admin/llm").status_code == 200
    assert http.post("/api/v1/admin/logout", json={}).json() == dict(signed_in=False)
    assert http.get("/api/v1/admin/llm").status_code == 401


def test_lockout(service, tmp_path, monkeypatch):
    set_password(tmp_path, monkeypatch)
    for _ in range(portal_llm.LOCK_FAILURES):
        assert service.http.post("/api/v1/admin/login", json=dict(password="wrong password")).status_code == 401
    assert service.http.post("/api/v1/admin/login", json=dict(password=PASSWORD)).status_code == 429


def test_key_is_write_only(service, tmp_path, monkeypatch):
    set_password(tmp_path, monkeypatch)
    sign_in(service)
    http = service.http
    saved = http.put("/api/v1/admin/llm", json=SETTINGS)
    assert saved.status_code == 200, saved.text
    path = tmp_path / ".config/llm.json"
    assert is_private(path)
    for body in (saved.text, http.get("/api/v1/admin/llm").text, http.get("/api/v1/llm/status").text):
        assert KEY not in body and KEY[:-4] not in body
    shown = http.get("/api/v1/admin/llm").json()
    assert shown["api_key_set"] and shown["api_key_hint"] == "…" + KEY[-4:] and shown["source"] == "portal"
    assert shown["base_url"] == "https://api.example.test/v1"
    # Saving without a key keeps the stored one; clearing removes it.
    assert http.put("/api/v1/admin/llm", json={**SETTINGS, "api_key": None, "model": "other"}).json()["api_key_set"]
    assert json.loads(path.read_text())["api_key"] == KEY
    assert not http.put("/api/v1/admin/llm", json={**SETTINGS, "api_key": None, "clear_api_key": True}).json()["api_key_set"]
    assert json.loads(path.read_text())["api_key"] == ""


@pytest.mark.parametrize("change,detail", [
    (dict(model=""), "both"), (dict(base_url="", model="x"), "both"),
    (dict(base_url="ftp://example.test"), "Invalid endpoint"),
    (dict(base_url="http://example.test/v1"), "Plain HTTP"),
    (dict(api_key="two\nlines"), "printable"), (dict(api_key="   "), "printable"),
    (dict(model="bad\u0000model"), "printable")])
def test_settings_validation(service, tmp_path, monkeypatch, change, detail):
    set_password(tmp_path, monkeypatch)
    sign_in(service)
    response = service.http.put("/api/v1/admin/llm", json={**SETTINGS, **change})
    assert response.status_code == 400 and detail in response.json()["detail"]
    assert not (tmp_path / ".config/llm.json").exists()
    assert service.http.put("/api/v1/admin/llm", json={**SETTINGS, "unknown": 1}).status_code == 422
    assert service.http.put("/api/v1/admin/llm", json={**SETTINGS, "timeout_seconds": 0}).status_code == 422


def test_loopback_http_allowed(service, tmp_path, monkeypatch):
    set_password(tmp_path, monkeypatch)
    sign_in(service)
    local = {**SETTINGS, "base_url": "http://127.0.0.1:8000/v1", "api_key": None}
    assert service.http.put("/api/v1/admin/llm", json=local).status_code == 200


def configure(service, tmp_path, monkeypatch, **change):
    set_password(tmp_path, monkeypatch)
    sign_in(service)
    assert service.http.put("/api/v1/admin/llm", json={**SETTINGS, **change}).status_code == 200


def test_proposal_needs_approval_for_real_notes(service, tmp_path, monkeypatch):
    http, path = service.http, f"/api/v1/guidelines/protocols/{GTV}/propose-facts"
    assert http.get("/api/v1/llm/status").json() == dict(configured=False, model=None, patient_data_approved=False)
    assert http.post(path, json=dict(text=NOTE, synthetic=True)).status_code == 409
    configure(service, tmp_path, monkeypatch)
    http.post("/api/v1/admin/logout", json={})
    assert http.get("/api/v1/llm/status").json() == dict(configured=True, model="example-model",
                                                         patient_data_approved=False)
    refused = http.post(path, json=dict(text=NOTE))
    assert refused.status_code == 403 and "invented" in refused.json()["detail"]
    assert not service.fake.requests
    # The environment cannot override the administrator's refusal.
    monkeypatch.setenv("RTSEG_LLM_PATIENT_DATA_APPROVED", "1")
    assert http.post(path, json=dict(text=NOTE)).status_code == 403
    assert not service.fake.requests
    with pytest.raises(ValueError, match="undeclared"):
        Client("https://x.test", "m", "", 1, 1, approved=False).authorize()


def test_proposal_without_signing_in(service, tmp_path, monkeypatch):
    configure(service, tmp_path, monkeypatch)
    service.http.post("/api/v1/admin/logout", json={})
    response = service.http.post(f"/api/v1/guidelines/protocols/{GTV}/propose-facts",
                                 json=dict(text=NOTE, synthetic=True))
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["facts"][BOOST]["status"] == "proposed" and result["facts"][BOOST]["value"] is False
    assert result["facts"][BOOST]["excerpts"][0]["text"] == NOTE
    url, headers, payload, timeout = service.fake.requests[0]
    assert url == "https://api.example.test/v1/chat/completions" and timeout == 30
    assert headers["Authorization"] == "Bearer " + KEY and payload["model"] == "example-model"
    assert KEY not in response.text
    assert response.headers["cache-control"] == "private, no-store"
    # The note is not stored.
    stored = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert all(NOTE not in p.read_text(errors="ignore") for p in stored)


def test_approved_endpoint_reads_real_notes(service, tmp_path, monkeypatch):
    configure(service, tmp_path, monkeypatch, patient_data_approved=True)
    response = service.http.post(f"/api/v1/guidelines/protocols/{GTV}/propose-facts", json=dict(text=NOTE))
    assert response.status_code == 200, response.text
    assert service.http.get("/api/v1/llm/status").json()["patient_data_approved"] is True


@pytest.mark.parametrize("pid,body,status", [
    ("unknown-guideline", dict(text=NOTE, synthetic=True), 404), ("../etc", dict(text=NOTE, synthetic=True), 404),
    (GTV, dict(text="  ", synthetic=True), 400), (GTV, dict(text=NOTE, synthetic=True, extra=1), 422)])
def test_proposal_requests(service, tmp_path, monkeypatch, pid, body, status):
    configure(service, tmp_path, monkeypatch)
    assert service.http.post(f"/api/v1/guidelines/protocols/{pid}/propose-facts", json=body).status_code == status


def test_endpoint_failure_and_limit(service, tmp_path, monkeypatch):
    configure(service, tmp_path, monkeypatch, max_input_chars=10)
    path = f"/api/v1/guidelines/protocols/{GTV}/propose-facts"
    long = service.http.post(path, json=dict(text=NOTE, synthetic=True))
    assert long.status_code == 502 and "limit is 10" in long.json()["detail"]
    sign_in(service)
    service.http.put("/api/v1/admin/llm", json=SETTINGS)
    service.fake.status, service.fake.body = 401, b'{"error":"invalid key"}'
    failed = service.http.post(path, json=dict(text=NOTE, synthetic=True))
    assert failed.status_code == 502 and failed.json()["detail"] == "Endpoint returned HTTP 401"
    test = service.http.post("/api/v1/admin/llm/test", json={}).json()
    assert test["ok"] is False and "401" in test["message"]


def test_connection_test(service, tmp_path, monkeypatch):
    set_password(tmp_path, monkeypatch)
    sign_in(service)
    assert service.http.post("/api/v1/admin/llm/test", json={}).status_code == 409
    service.http.put("/api/v1/admin/llm", json=SETTINGS)
    result = service.http.post("/api/v1/admin/llm/test", json={}).json()
    assert result["ok"] is True and result["model"] == "scripted"
    assert sum(result["statuses"].values()) >= 1
    sent = json.loads(service.fake.requests[0][2]["messages"][1]["content"])["text"]
    assert sent == portal_llm.TEST_NOTE


def test_environment_fallback(service, monkeypatch):
    monkeypatch.setenv("RTSEG_LLM_BASE_URL", "https://env.example.test/v1")
    monkeypatch.setenv("RTSEG_LLM_MODEL", "env-model")
    assert service.http.get("/api/v1/llm/status").json() == dict(configured=True, model="env-model",
                                                                 patient_data_approved=False)
    assert service.http.post(f"/api/v1/guidelines/protocols/{GTV}/propose-facts",
                             json=dict(text=NOTE)).status_code == 403
    monkeypatch.setenv("RTSEG_LLM_PATIENT_DATA_APPROVED", "1")
    assert service.http.post(f"/api/v1/guidelines/protocols/{GTV}/propose-facts",
                             json=dict(text=NOTE)).status_code == 200


@pytest.mark.parametrize("change, reason", [
    (dict(BASE_URL="http://model.example.test/v1"), "Plain HTTP requires a loopback address or explicit permission."),
    (dict(TIMEOUT_SECONDS="soon"), "Timeout and input limit must be positive integers")])
def test_unusable_environment_is_reported_and_can_be_replaced(service, tmp_path, monkeypatch, change, reason):
    for key, value in {"BASE_URL": SETTINGS["base_url"], "MODEL": "m", **change}.items():
        monkeypatch.setenv("RTSEG_LLM_" + key, value)
    set_password(tmp_path, monkeypatch)
    sign_in(service)
    http = service.http
    assert http.get("/api/v1/llm/status").json()["configured"] is False
    body = http.get("/api/v1/admin/llm").json()
    assert body["source"] is None
    assert body["warnings"] == [f"The portal cannot use the RTSEG_LLM settings of the server environment. {reason}"]
    saved = http.put("/api/v1/admin/llm", json=SETTINGS)
    assert saved.status_code == 200 and not saved.json()["warnings"]
    assert http.get("/api/v1/llm/status").json()["configured"] is True


def test_portal_mounts_the_routes(portal):
    http = TestClient(portal.app)
    assert http.get("/api/v1/admin/session").json() == dict(password_set=False, signed_in=False)
    assert http.get("/api/v1/llm/status").json()["configured"] is False
    # Settings live in a dot folder, which retention cleanup and job listings skip.
    assert portal.llm.root == portal.BASE / ".config"


NEW = "another long passphrase"


def put_password(http, current=PASSWORD, new=NEW):
    return http.put("/api/v1/admin/password", json=dict(current_password=current, new_password=new))


def test_password_change_on_the_page(service, tmp_path, monkeypatch):
    http, other = service.http, TestClient(service.app)
    assert put_password(http).status_code == 409
    set_password(tmp_path, monkeypatch)
    assert put_password(http).status_code == 401
    sign_in(service)
    other.post("/api/v1/admin/login", json=dict(password=PASSWORD))
    assert other.get("/api/v1/admin/llm").status_code == 200
    wrong = put_password(http, current="not the password")
    assert wrong.status_code == 400 and wrong.json()["detail"] == "Wrong password."
    for new in ("short", " " * 12):
        refused = put_password(http, new=new)
        assert refused.status_code == 400 and "12 characters" in refused.json()["detail"]
    assert other.get("/api/v1/admin/llm").status_code == 200
    changed = put_password(http)
    assert changed.status_code == 200 and NEW not in changed.text
    assert http.get("/api/v1/admin/llm").status_code == 200
    assert other.get("/api/v1/admin/llm").status_code == 401
    assert other.post("/api/v1/admin/login", json=dict(password=PASSWORD)).status_code == 401
    assert other.post("/api/v1/admin/login", json=dict(password=NEW)).status_code == 200


def test_password_set_on_the_server_ends_every_session(service, tmp_path, monkeypatch):
    set_password(tmp_path, monkeypatch)
    sign_in(service)
    assert service.http.get("/api/v1/admin/llm").status_code == 200
    # The same password again counts too: the administrator set it to end the sessions.
    set_password(tmp_path, monkeypatch)
    assert service.http.get("/api/v1/admin/session").json() == dict(password_set=True, signed_in=False)
    assert service.http.get("/api/v1/admin/llm").status_code == 401


def test_config_folder(tmp_path, monkeypatch, capsys):
    data, config = tmp_path / "data", tmp_path / "config"
    data.mkdir()
    monkeypatch.setenv("PORTAL_CONFIG_DIR", str(config))
    set_password(data, monkeypatch)
    assert str(config / "admin.json") in capsys.readouterr().out
    assert is_private(config / "admin.json") and not (data / ".config").exists()
    app = FastAPI()
    app.include_router(portal_llm.LLMService(data, Fake()).router)
    http = TestClient(app)
    assert http.post("/api/v1/admin/login", json=dict(password=PASSWORD)).status_code == 200
    assert http.put("/api/v1/admin/llm", json=SETTINGS).status_code == 200
    assert (config / "llm.json").is_file() and not list(data.iterdir())


def test_config_folder_option(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO(PASSWORD + "\n"))
    portal_llm.main(["set-admin-password", "--config-dir", str(tmp_path / "chosen")])
    assert (tmp_path / "chosen/admin.json").is_file()
    # A mistyped data folder would otherwise get a password no portal reads.
    with pytest.raises(SystemExit) as stop:
        portal_llm.main(["set-admin-password", "--data", str(tmp_path / "typo")])
    assert stop.value.code == 2 and "--data" in capsys.readouterr().err
    assert not (tmp_path / "typo").exists()


@pytest.mark.skipif(os.name == "nt", reason="Windows has no file modes")
def test_open_settings_file_is_closed_and_reported(service, tmp_path, monkeypatch):
    configure(service, tmp_path, monkeypatch)
    http, path = service.http, tmp_path / ".config/llm.json"
    assert http.get("/api/v1/admin/llm").json()["warnings"] == []
    path.chmod(0o644)
    warnings = http.get("/api/v1/admin/llm").json()["warnings"]
    assert len(warnings) == 1 and "llm.json" in warnings[0] and "Replace the API key" in warnings[0]
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    # It stays until the file is saved again: the key may have been read meanwhile.
    assert http.get("/api/v1/admin/llm").json()["warnings"] == warnings
    os.utime(path, ns=(1, 1))
    assert http.put("/api/v1/admin/llm", json=SETTINGS).json()["warnings"] == []


@pytest.mark.skipif(os.name == "nt", reason="Windows has no file modes")
@pytest.mark.parametrize("name", ["chmod", "geteuid"])
def test_settings_file_the_portal_cannot_close(service, tmp_path, monkeypatch, name):
    configure(service, tmp_path, monkeypatch)
    (tmp_path / ".config/llm.json").chmod(0o640)
    monkeypatch.setattr(portal_llm.os, name, (lambda *a: None) if name == "chmod" else (lambda: -1))
    warnings = service.http.get("/api/v1/admin/llm").json()["warnings"]
    assert len(warnings) == 1 and "cannot close it" in warnings[0] and "PORTAL_CONFIG_DIR" in warnings[0]


@pytest.mark.parametrize("base,kept", [
    ("https://api.example.test/v2", True), ("https://API.example.test:443/v1", True),
    ("https://other.example.test/v1", False), ("https://api.example.test:8443/v1", False),
    ("http://127.0.0.1/v1", False)])
def test_key_belongs_to_one_address(service, tmp_path, monkeypatch, base, kept):
    configure(service, tmp_path, monkeypatch)
    change = {**SETTINGS, "base_url": base, "api_key": None}
    saved = service.http.put("/api/v1/admin/llm", json=change).json()
    assert saved["api_key_set"] is kept
    assert any("API key was removed" in n for n in saved["notices"]) is not kept
    service.http.post("/api/v1/admin/llm/test", json={})
    assert (service.fake.requests[-1][1].get("Authorization") == "Bearer " + KEY) is kept


def test_new_key_with_a_new_address(service, tmp_path, monkeypatch):
    configure(service, tmp_path, monkeypatch)
    saved = service.http.put("/api/v1/admin/llm", json={
        **SETTINGS, "base_url": "https://other.example.test/v1", "api_key": "new-key-abcdefghijkl"}).json()
    assert saved["api_key_hint"] == "…ijkl" and saved["notices"] == []


@pytest.mark.parametrize("change", [dict(model="other-model"), dict(base_url="https://api.example.test/v2")])
def test_approval_belongs_to_endpoint_and_model(service, tmp_path, monkeypatch, change):
    http = service.http
    configure(service, tmp_path, monkeypatch, patient_data_approved=True)
    approved = {**SETTINGS, "patient_data_approved": True}
    same = http.put("/api/v1/admin/llm", json={**approved, "timeout_seconds": 60}).json()
    assert same["patient_data_approved"] is True and same["notices"] == []
    moved = http.put("/api/v1/admin/llm", json={**approved, **change}).json()
    assert moved["patient_data_approved"] is False and "withdrawn" in moved["notices"][0]
    refused = http.post(f"/api/v1/guidelines/protocols/{GTV}/propose-facts", json=dict(text=NOTE))
    assert refused.status_code == 403 and not service.fake.requests


def test_approval_repeated_for_the_new_model(service, tmp_path, monkeypatch):
    configure(service, tmp_path, monkeypatch, patient_data_approved=True)
    moved = service.http.put("/api/v1/admin/llm", json={
        **SETTINGS, "model": "other-model", "patient_data_approved": True, "patient_data_confirmed": True}).json()
    assert moved["patient_data_approved"] is True and moved["notices"] == []


def list_models(service, base=SETTINGS["base_url"], **body):
    return service.http.post("/api/v1/admin/llm/models", json=dict(base_url=base, **body))


def test_list_models(service, tmp_path, monkeypatch):
    assert list_models(service).status_code == 409
    configure(service, tmp_path, monkeypatch)
    service.fake.body = json.dumps(dict(object="list", data=[
        dict(id="b-model"), dict(id="a-model"), dict(id="a-model"), dict(id="bad\nname"), dict(id=7),
        dict(id="echo " + KEY)])).encode()
    answer = list_models(service)
    assert answer.json() == dict(ok=True, models=["a-model", "b-model"]) and KEY not in answer.text
    url, headers, body, timeout = service.fake.requests[-1]
    assert url == "https://api.example.test/v1/models" and body is None and timeout <= 20
    assert headers["Authorization"] == "Bearer " + KEY
    # The stored key goes only to the address it was saved for.
    list_models(service, "https://other.example.test/v1")
    assert "Authorization" not in service.fake.requests[-1][1]
    list_models(service, "https://other.example.test/v1", api_key="typed-key")
    assert service.fake.requests[-1][1]["Authorization"] == "Bearer typed-key"
    asked = len(service.fake.requests)
    assert list_models(service, "http://other.example.test/v1").status_code == 400
    assert list_models(service, "").status_code == 400
    assert len(service.fake.requests) == asked
    service.http.post("/api/v1/admin/logout", json={})
    assert list_models(service).status_code == 401


@pytest.mark.parametrize("status,body,message", [
    (404, b"", "Endpoint returned HTTP 404"), (302, b"", "Endpoint returned HTTP 302"),
    (200, b"<html>", "did not return a model list"), (200, b'{"data": 5}', "did not return a model list"),
    (200, b"x" * (1024 * 1024 + 1), "exceeds 1 MiB")])
def test_models_not_listed(service, tmp_path, monkeypatch, status, body, message):
    configure(service, tmp_path, monkeypatch)
    service.fake.status, service.fake.body = status, body
    answer = list_models(service)
    assert answer.status_code == 200 and answer.json()["ok"] is False and message in answer.json()["message"]


def test_failed_attempts_count_per_address(service, tmp_path, monkeypatch):
    set_password(tmp_path, monkeypatch)
    # Hashing is slow by design; the limits do not depend on it.
    monkeypatch.setattr(portal_llm, "check_password", lambda password, record: password == PASSWORD)

    def attempt(address, password="wrong password"):
        http = TestClient(service.app, client=(address, 1))
        return http.post("/api/v1/admin/login", json=dict(password=password)).status_code

    for _ in range(portal_llm.LOCK_FAILURES):
        assert attempt("192.0.2.1") == 401
    assert attempt("192.0.2.1", PASSWORD) == 429
    # Others can still sign in, and signing in clears only their own count.
    assert attempt("192.0.2.2") == 401 and attempt("192.0.2.2", PASSWORD) == 200
    assert attempt("192.0.2.1", PASSWORD) == 429
    left = portal_llm.LOCK_TOTAL - portal_llm.LOCK_FAILURES
    assert [attempt(f"198.51.100.{i % 50}") for i in range(left)] == [401] * left
    assert attempt("192.0.2.3", PASSWORD) == 429
    now = portal_llm.time.time()
    monkeypatch.setattr(portal_llm.time, "time", lambda: now + portal_llm.LOCK_WINDOW + 1)
    assert attempt("192.0.2.1", PASSWORD) == 200
