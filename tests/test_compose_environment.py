"""The Compose file passes the documented settings on and changes no default."""
import ast
import re
import subprocess
from pathlib import Path

import uvicorn
import yaml

import portal_llm
from clinical_llm.transport import Client
from guideline_registry import quotations

ROOT = Path(__file__).resolve().parents[1]
SERVICE = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]["rtsegmentator"]
ENVIRONMENT = SERVICE["environment"]
# Compose sets these when the operator does not.
DEFAULTS = {key: re.sub(r"^\$\{\w+:-(.*)\}$", r"\1", str(value)) for key, value in ENVIRONMENT.items() if value is not None}


def test_documented_settings_reach_the_container():
    documented = {name for page in ("guideline-targets", "language-model-layer")
                  for name in re.findall(r"^\| `([A-Z_]+)` \|", (ROOT / f"docs/{page}.md").read_text(), re.M)}
    assert {"PORTAL_CONFIG_DIR", "GUIDELINE_QUOTES_DIR", "RTSEG_STALL_SECONDS", "RTSEG_STALL_RETRIES",
            "RTSEG_ORIENTATION_VALIDATION", "TOTALSEG_WEIGHTS_PATH"} | documented - {"TARGET_PYTHON"} <= ENVIRONMENT.keys()
    for key, value in ENVIRONMENT.items():
        assert value is None or "$" not in str(value) or value.startswith("${" + key + ":-"), key


def test_compose_defaults_equal_the_code(monkeypatch):
    source = "".join((ROOT / name).read_text() for name in ("app.py", "portal_targets.py", "target_http.py"))
    limits = re.findall(r'setting\("(TARGET_\w+)", ([\d* ]+)', source)
    limits += re.findall(r'environ\.get\("(RTSEG_STALL_\w+)", "(\d+)"', source)
    assert len(limits) == 9
    for key, default in limits:
        value = 1
        for factor in default.split("*"):
            value *= ast.literal_eval(factor.strip())
        assert int(DEFAULTS[key]) == value, key

    protocol = ROOT / "guidelines/protocols/example.json"
    for key in ("PORTAL_CONFIG_DIR", "GUIDELINE_QUOTES_DIR"):
        monkeypatch.delenv(key, raising=False)
    unset = portal_llm.config_dir("/data"), quotations.quotes_path(protocol)
    for key, value in DEFAULTS.items():
        if key.startswith("RTSEG_LLM_") or key in ("PORTAL_CONFIG_DIR", "GUIDELINE_QUOTES_DIR"):
            monkeypatch.setenv(key, value)
    assert (portal_llm.config_dir("/data"), quotations.quotes_path(protocol)) == unset
    assert Client.configured() is None
    monkeypatch.setenv("RTSEG_LLM_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("RTSEG_LLM_MODEL", "m")
    client = Client.configured()
    assert (client.timeout, client.limit, client.max_tokens) == (120, 20000, None)


def test_network_defaults_are_closed(monkeypatch):
    assert SERVICE["ports"] == ["${PORTAL_BIND:-127.0.0.1}:8080:8080"]
    assert DEFAULTS["FORWARDED_ALLOW_IPS"] == "127.0.0.1"
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "proxy.example.test")
    assert uvicorn.Config(None).forwarded_allow_ips == "proxy.example.test"


def test_portal_files_are_private():
    script = (ROOT / "docker/entrypoint.sh").read_text().replace("exec /opt/rtsegmentator/venv/bin/uvicorn", "umask #")
    result = subprocess.run(["sh", "-c", script, "sh", "portal"], capture_output=True, text=True, check=True)
    assert int(result.stdout, 8) == 0o077
    assert "\nUMask=0077\n" in (ROOT / "dicom-rt-portal.service").read_text()
    assert "\numask=077\n" in (ROOT / "deploy/dicom-rt-portal-worker.conf").read_text()
