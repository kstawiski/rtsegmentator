"""The desktop app without its window: access, dialogs, single instance, quitting and packaging rules."""
import ast
import json
import os
import re
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from desktop import launcher, notice, processes, settings
from desktop.files import DesktopFiles, Problem, file_name
from desktop.guard import Guard, desktop_page
from desktop.instance import Instance
from desktop.server import Server
from desktop.shell import Shell

ROOT = Path(__file__).parents[1]


class Dialogs:
    """Answers of the person at the screen."""
    folder = destination = None

    def __init__(self):
        self.offered, self.windows, self.pages = [], [], []

    def choose_folder(self):
        return self.folder

    def choose_destination(self, name):
        self.offered.append(name)
        return self.destination and str(self.destination)

    def open_window(self, path):
        self.windows.append(path)

    def open_browser(self, url):
        self.pages.append(url)


@pytest.fixture
def guard(portal):
    return Guard(portal.app, 8123, page=lambda: desktop_page(portal.STATIC_DIR))


@pytest.fixture
def outside(guard):
    with TestClient(guard, base_url=guard.origin, follow_redirects=False) as client:
        yield client


@pytest.fixture
def window(guard, outside):
    """The client after it opened its start link."""
    assert outside.get(guard.link()).status_code == 303
    outside.headers["Origin"] = guard.origin
    return outside


@pytest.fixture
def desktop(portal):
    """The portal behind its guard on a real port, with the desktop routes."""
    server, dialogs = Server(), Dialogs()
    guard = Guard(portal.app, server.port)
    files = DesktopFiles(portal, guard, dialogs)
    portal.app.include_router(files.router)
    server.start(guard)
    client = TestClient(guard, base_url=guard.origin)
    client.get(guard.link("/api/v1/health"))
    client.headers["Origin"] = guard.origin

    def finish(response):
        assert response.status_code == 202, response.text
        for _ in range(200):
            state = client.get("/api/v1/desktop/operations/" + response.json()["id"]).json()
            if state["state"] != "running":
                return state
            time.sleep(0.05)
        raise AssertionError("the operation did not end")
    yield types.SimpleNamespace(client=client, dialogs=dialogs, files=files, guard=guard, finish=finish, portal=portal)
    server.stop()


# Access ---------------------------------------------------------------------------------------
def test_requests_from_outside_the_window_are_refused(guard, outside):
    for path in ("/", "/api/v1/jobs", "/api/docs", "/static/app.js", "/desktop/start", "/desktop/start?ticket=guess"):
        assert outside.get(path).status_code == 403, path
    assert outside.post("/desktop/show").status_code == 403
    outside.cookies.set(guard.cookie, "guess")
    assert outside.get("/api/v1/jobs").status_code == 403


def test_the_start_link_works_once_and_sets_a_strict_cookie(guard, outside):
    link = guard.link()
    first = outside.get(link)
    assert (first.status_code, first.headers["location"]) == (303, "/")
    assert re.fullmatch(rf"{guard.cookie}=\S+; Path=/; HttpOnly; SameSite=Strict", first.headers["set-cookie"])
    assert outside.get("/api/v1/jobs").status_code == 200
    outside.cookies.clear()
    assert outside.get(link).status_code == 403


def test_the_web_browser_gets_a_host_name_of_its_own_on_windows(portal, monkeypatch):
    """Browsers send a cookie to every port of its host, so 127.0.0.1 would share the session with other servers."""
    guard = Guard(portal.app, 8123, page=lambda: b"window", on_show=lambda: None)
    before = guard.link()
    monkeypatch.setattr("desktop.guard.sys.platform", "win32")
    guard.leave_window()
    assert re.fullmatch(r"http://rtsegmentator-[0-9a-f]{16}\.localhost:8123", guard.origin) and not guard.page
    with TestClient(guard, base_url="http://127.0.0.1:8123", follow_redirects=False) as window:
        assert window.get(before).status_code == 403
        window.cookies.set(guard.cookie, guard.session)
        assert window.get("/api/v1/jobs").status_code == 403
        assert window.post("/desktop/show", headers={"X-RTsegmentator-Key": guard.show_key}).status_code == 204
    with TestClient(guard, base_url=guard.origin, follow_redirects=False) as browser:
        assert browser.get(guard.link()).status_code == 303 and browser.get("/api/v1/jobs").status_code == 200
    monkeypatch.setattr("desktop.guard.sys.platform", "darwin")
    guard = Guard(portal.app, 8123)
    guard.leave_window()
    assert guard.origin == "http://127.0.0.1:8123"


def test_the_start_link_expires(guard, outside, monkeypatch):
    link = guard.link()
    now = time.monotonic()
    monkeypatch.setattr("desktop.guard.time.monotonic", lambda: now + 121)
    assert outside.get(link).status_code == 403


@pytest.mark.parametrize("headers", [
    {"Origin": "http://127.0.0.1:9999"}, {"Origin": "null"}, {"Origin": ""}, {"Host": "attacker.example:8123"},
    {"Host": "localhost:8123"}, {"Sec-Fetch-Site": "cross-site"}, {"Sec-Fetch-Site": "same-site"}])
def test_another_page_cannot_use_the_cookie(window, headers):
    assert window.post("/api/v1/upload-sessions", headers=headers).status_code == 403


def test_the_window_can_read_and_write_and_nothing_is_cached(window, portal):
    created = window.post("/api/v1/upload-sessions", headers={"Sec-Fetch-Site": "same-origin"})
    assert created.status_code < 300 and (portal.BASE / created.json()["session_id"]).is_dir()
    assert created.headers["cache-control"] == "no-store"
    assert "access-control-allow-origin" not in created.headers
    assert window.get("/api/docs").status_code == 200


def test_only_the_desktop_page_loads_the_desktop_script(window, portal):
    assert window.get("/").text.count("/static/desktop.js") == 1
    assert "/static/desktop.js" not in (portal.STATIC_DIR / "index.html").read_text(encoding="utf-8")


# Dialogs --------------------------------------------------------------------------------------
def test_a_chosen_folder_becomes_a_checked_upload_without_http(desktop, synthetic_ct):
    (synthetic_ct / "sub").mkdir()
    (synthetic_ct / "slice-00.dcm").rename(synthetic_ct / "sub/slice-00.dcm")
    (synthetic_ct / ".hidden").write_text("x")
    desktop.dialogs.folder = str(synthetic_ct)
    state = desktop.finish(desktop.client.post("/api/v1/desktop/folder"))
    assert state["state"] == "done", state
    assert len(state["files"]) == 12 and state["folder"] == "ct"
    base = "/api/v1/upload-sessions/" + state["session_id"]
    assert desktop.client.post(base + "/assess").status_code < 300
    for _ in range(200):
        assessed = desktop.client.get(base).json()
        if assessed["status"] in ("ready", "failed"):
            break
        time.sleep(0.05)
    assert assessed["status"] == "ready" and assessed["result"]["series"][0]["slices"] == 12, assessed
    assert (synthetic_ct / ".hidden").exists()


def test_a_cancelled_dialog_changes_nothing(desktop):
    before = sorted(desktop.portal.BASE.iterdir())
    assert desktop.finish(desktop.client.post("/api/v1/desktop/folder")) == {"state": "done", "cancelled": True}
    assert desktop.finish(desktop.client.post("/api/v1/desktop/save", json={"path": "/api/v1/health"}))["cancelled"]
    assert sorted(desktop.portal.BASE.iterdir()) == before


def test_an_unusable_folder_is_explained_and_leaves_no_copy(desktop, tmp_path, synthetic_ct, monkeypatch):
    before = sorted(desktop.portal.BASE.iterdir())
    desktop.dialogs.folder = str(tmp_path / "ct" / "none")
    assert "no files" in desktop.finish(desktop.client.post("/api/v1/desktop/folder"))["error"]
    desktop.dialogs.folder = str(synthetic_ct)
    monkeypatch.setattr(desktop.portal, "MAX_BYTES", 10)
    assert "more than the limit" in desktop.finish(desktop.client.post("/api/v1/desktop/folder"))["error"]
    monkeypatch.undo()

    def unreadable(source, target):
        raise PermissionError(13, "Permission denied", str(source))
    monkeypatch.setattr("desktop.files.shutil.copyfile", unreadable)
    error = desktop.finish(desktop.client.post("/api/v1/desktop/folder"))["error"]
    assert re.search(r"could not be copied: Permission denied \(slice-\d\d\.dcm\)", error)
    assert sorted(desktop.portal.BASE.iterdir()) == before


def test_a_result_is_saved_where_the_person_chose(desktop, tmp_path):
    target = desktop.dialogs.destination = tmp_path / "health.json"
    target.write_text("old")
    state = desktop.finish(desktop.client.post("/api/v1/desktop/save", json={"path": "/api/v1/health", "name": "a/b.json"}))
    assert state == {"state": "done", "name": "health.json", "folder": tmp_path.name}
    assert "version" in json.loads(target.read_text()) and desktop.dialogs.offered == ["a_b.json"]
    assert not list(tmp_path.glob(".*.part"))
    text = desktop.client.post("/api/v1/desktop/save-content?name=r%C3%A9sum%C3%A9.md", content="# ä".encode())
    assert desktop.finish(text)["state"] == "done" and target.read_text(encoding="utf-8") == "# ä"
    assert desktop.dialogs.offered[-1] == "résumé.md"


def test_saving_reports_what_went_wrong(desktop, tmp_path):
    missing = desktop.client.post("/api/v1/desktop/save", json={"path": "/api/v1/jobs/0123456789abcdef/result"})
    assert "not found" in desktop.finish(missing)["error"].lower() and not desktop.dialogs.offered
    desktop.dialogs.destination = tmp_path / "gone" / "x.zip"
    failed = desktop.finish(desktop.client.post("/api/v1/desktop/save", json={"path": "/api/v1/health"}))
    assert "x.zip could not be saved" in failed["error"]
    for path in ("https://example.org/x", "//example.org/x", "/\\example.org", "api/v1/health"):
        assert desktop.client.post("/api/v1/desktop/save", json={"path": path}).status_code == 400


def test_one_dialog_at_a_time(desktop):
    answered = threading.Event()
    desktop.dialogs.choose_folder = lambda: answered.wait(10) and None
    first = desktop.client.post("/api/v1/desktop/folder")
    assert desktop.client.post("/api/v1/desktop/folder").status_code == 409
    answered.set()
    assert desktop.finish(first)["cancelled"]


def test_links_open_in_the_app_or_in_the_web_browser(desktop):
    def go(url):
        return desktop.client.post("/api/v1/desktop/open", json={"url": url}).status_code
    assert go("/api/docs") == go(desktop.guard.origin + "/api/v1/health") == go("https://example.org/a?b=1") == 204
    assert desktop.dialogs.windows == ["/api/docs", "/api/v1/health"]
    assert desktop.dialogs.pages == ["https://example.org/a?b=1"]
    for url in ("file:///etc/passwd", "javascript:alert(1)", "ms-settings:", "//example.org", 'https://a.example/"&calc', "https://"):
        assert go(url) == 400, url


def test_page_errors_reach_the_log(desktop, caplog):
    assert desktop.client.post("/api/v1/desktop/page", json={"ready": True, "errors": ["x is not defined"]}).status_code == 204
    assert desktop.files.page["ready"].is_set() and "x is not defined" in caplog.text


@pytest.mark.parametrize(("name", "safe"), [("../../x.zip", "_.._x.zip"), ("a:b?.txt", "a_b_.txt"), ("", "download"), ("...", "download")])
def test_suggested_names_have_no_folder(name, safe):
    assert file_name(name) == safe


# Start, second start and end --------------------------------------------------------------------
def test_a_second_start_shows_the_first_window(portal, tmp_path):
    shown, first, server = [], Instance(tmp_path), Server()
    guard = Guard(portal.app, server.port, on_show=lambda: shown.append(1))
    assert first.acquire()
    server.start(guard)
    first.publish(guard)
    second = Instance(tmp_path)
    assert not second.acquire() and second.show_first(5) and shown == [1]
    server.stop()
    assert not second.show_first(0.5)
    first.release()
    assert second.acquire()
    second.release()


@pytest.fixture
def shell(tmp_path, monkeypatch):
    portal = types.SimpleNamespace(ACTIVE_JOB_STATUSES={"processing"}, jobs=[{"status": "complete"}],
                                   targets=types.SimpleNamespace(pending=set(), running=set()))
    portal.list_jobs = lambda: {"jobs": portal.jobs}
    shell = Shell(tmp_path, Instance(tmp_path))
    shell.portal = portal
    shell.window = types.SimpleNamespace(destroyed=[], questions=[], answer=False)
    shell.window.destroy = lambda: shell.window.destroyed.append(1)
    shell.window.create_confirmation_dialog = lambda title, text: shell.window.questions.append(text) or shell.window.answer
    monkeypatch.setattr("desktop.shell.sys", types.SimpleNamespace(platform="linux"))
    yield shell
    shell.server.socket.close()


def settle(shell):
    for _ in range(100):
        if not shell.asking:
            return
        time.sleep(0.02)


def test_the_window_closes_at_once_without_work(shell):
    assert shell.closing() is True and not shell.window.questions


def test_closing_during_a_job_asks_first(shell):
    shell.portal.jobs.append({"status": "processing"})
    assert shell.closing() is False
    settle(shell)
    assert "A job is still running." in shell.window.questions[0] and not shell.window.destroyed
    shell.window.answer = True
    assert shell.closing() is False
    settle(shell)
    assert shell.window.destroyed and shell.closing() is True and len(shell.window.questions) == 2


def test_the_server_outlives_a_window_that_never_showed_the_page(shell, monkeypatch):
    """On a Mac closing the window ends the app, but not when the web browser takes over."""
    stopped, hidden = [], []
    monkeypatch.setattr("desktop.shell.sys", types.SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(shell, "finish", lambda: stopped.append(1))
    shell.window.native = types.SimpleNamespace(orderOut_=hidden.append)
    shell.in_browser = True
    assert shell.closing() is True and not stopped
    shell.in_browser = False
    assert shell.closing() is True and stopped


def test_showing_the_window_never_sets_it_on_top(shell, monkeypatch):
    """On Windows that call can wait forever for the window's thread, which froze the app at a second start."""
    class Window:
        def __init__(self):
            object.__setattr__(self, "calls", [])

        def __setattr__(self, name, value):
            raise AssertionError(f"set {name}")

        def show(self):
            self.calls.append("show")

        def restore(self):
            self.calls.append("restore")
    monkeypatch.setattr("desktop.shell.sys", types.SimpleNamespace(platform="win32"))
    shell.window, shell.minimized = Window(), True
    shell.show()
    assert shell.window.calls == ["restore", "show"]


def test_a_second_start_keeps_the_crash_log(program, tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "run", lambda *_: 0)
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs/crash.log").write_text("Fatal Python error\n")
    launcher.main(["--data", str(tmp_path)])
    assert program.codes == [0] and "Fatal" in (tmp_path / "logs/crash.log").read_text()


def test_a_target_build_counts_as_work(shell):
    shell.portal.targets.running.add("job")
    assert "Targets are still being built" in shell.busy()


def test_an_installation_of_the_model_software_counts_as_work(shell):
    import io
    state = {"runtime": {"state": "installing"}}
    shell.files = types.SimpleNamespace(fetch=lambda path, timeout: io.StringIO(json.dumps(state)))
    assert "still being set up" in shell.busy()
    state["runtime"]["state"] = "ready"
    assert shell.busy() is None

    def absent(path, timeout):
        raise Problem("Not Found")
    shell.files.fetch = absent
    assert shell.busy() is None


@pytest.fixture
def program(monkeypatch, tmp_path):
    """launcher.main without its side effects on this process."""
    seen = types.SimpleNamespace(codes=[], messages=[])
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(launcher.os, "_exit", seen.codes.append)
    monkeypatch.setattr(launcher.faulthandler, "enable", lambda *_: None)
    monkeypatch.setattr(launcher.logging, "shutdown", lambda: None)
    monkeypatch.setattr(notice, "error", seen.messages.append)
    root = launcher.logging.getLogger()
    before, level = list(root.handlers), root.level
    yield seen
    for handler in set(root.handlers) - set(before):
        root.removeHandler(handler)
        handler.close()
    root.setLevel(level)


def test_a_failed_start_shows_a_message_and_the_log(program, tmp_path, monkeypatch):
    def broken(*_):
        raise RuntimeError("Port trouble")
    monkeypatch.setattr(launcher, "run", broken)
    launcher.main(["--data", str(tmp_path / "Ünï cöde"), "-psn_0_1"])
    log = tmp_path / "Ünï cöde/logs/rtsegmentator.log"
    assert program.codes == [1] and "Port trouble" in program.messages[0] and str(log) in program.messages[0]
    assert "Traceback" in log.read_text(encoding="utf-8")


def test_the_environment_names_every_folder(program, tmp_path, monkeypatch):
    monkeypatch.setitem(os.environ, "PYTHONPATH", "elsewhere")
    monkeypatch.delitem(os.environ, "RETENTION_HOURS", raising=False)
    settings.configure(tmp_path)
    assert "PYTHONPATH" not in os.environ
    assert os.environ["PORTAL_DATA"] == str(tmp_path / "data") and (tmp_path / "config").is_dir()
    assert os.environ["PORTAL_PYTHON"] == sys.executable and os.environ["RTSEG_APP_ROOT"] == str(ROOT)
    assert os.environ["RETENTION_HOURS"] == "720" and os.environ["WORKER_MODE"] == settings.WORKER_MODE


def test_children_end_with_the_app(tmp_path):
    """A child that ignores SIGTERM, and on Windows a child of a killed app, are gone afterwards."""
    script = tmp_path / "parent.py"
    script.write_text(f"import sys\nsys.path.insert(0, {str(ROOT)!r})\nimport os, subprocess, time\n"
                      "from desktop import processes\nprocesses.tie_children()\n"
                      "child = subprocess.Popen([sys.executable, '-c', 'import signal, time; "
                      "signal.signal(signal.SIGTERM, signal.SIG_IGN); print(1, flush=True); time.sleep(600)'], stdout=subprocess.PIPE)\n"
                      "child.stdout.readline(); print(child.pid, flush=True)\n"
                      "processes.stop_children(1); os._exit(0)\n", encoding="utf-8")
    run = subprocess.run([sys.executable, str(script)], stdout=subprocess.PIPE, text=True, timeout=60)
    child = int(run.stdout)
    for _ in range(100):
        state = processes.process_identity(child)
        if state is None or state[0] == "Z":
            return
        time.sleep(0.1)
    raise AssertionError(f"{child} still runs: {state}")


RUN = """
import json, os, sys, time
from pathlib import Path
from desktop import processes, settings
root = Path(sys.argv[1])
settings.configure(root)
import local_runtime
class Ready(local_runtime.LocalRuntime):
    def hardware(self): return {"capable": True, "reason": "", "device": "cpu", "gpu": None}
    def status(self): return {"state": "ready", "device": "cpu"}
    def python(self): return Path(sys.executable)
    def environment(self): return {}
    def cancel(self): pass
local_runtime.LocalRuntime = Ready
from desktop.instance import Instance
from desktop.shell import Shell
instance = Instance(root)
assert instance.acquire()
processes.tie_children()
shell = Shell(root, instance)
import app
app.compute.app_root = root  # Holds the stand-in for run_task.py.
job, runs = app.BASE / "job-1", root / "runs.txt"
earlier = len(runs.read_text().splitlines()) if runs.exists() else 0
new = not job.exists()
shell.start_portal()
if new:
    (job / "input").mkdir(parents=True)
    (job / "input/synthetic.txt").write_text("synthetic")
    (job / "output").mkdir()
    (job / "job.json").write_text(json.dumps(dict(id=job.name, models=["total"], status="queued", created=1, updated=time.time(),
                                                  input_manifest=app.job_input_manifest(job))))
    app.enqueue_jobs([job])
for _ in range(600):
    if runs.exists() and len(runs.read_text().splitlines()) > earlier:
        break
    time.sleep(0.05)
assert shell.busy().startswith("A job is still running.")
shell.finish()
os._exit(0)
"""


def test_quitting_stops_the_model_and_the_next_start_runs_the_job_again(tmp_path):
    (tmp_path / "run_task.py").write_text("import os, time\nfrom pathlib import Path\n"
                                        "with open(Path(__file__).with_name('runs.txt'), 'a') as runs: runs.write(f'{os.getpid()}\\n')\n"
                                        "time.sleep(600)\n")
    for start in (1, 2):
        run = subprocess.run([sys.executable, "-c", RUN, str(tmp_path)], cwd=ROOT, capture_output=True, text=True, timeout=120)
        assert run.returncode == 0, run.stderr[-3000:]
        runs = (tmp_path / "runs.txt").read_text().split()
        assert len(runs) == start
        for _ in range(50):
            if processes.process_identity(int(runs[-1])) is None:
                break
            time.sleep(0.1)
        assert processes.process_identity(int(runs[-1])) is None
        job = json.loads((tmp_path / "data/job-1/job.json").read_text())
        assert job["status"] == "processing" and job["current_task"] == "total" and job["execution_backend"] == "local", job
        assert job["app_closed"] and not job.get("completed_models") and job.get("recovery_count", 0) == 0, job


# The bundled interpreter ------------------------------------------------------------------------
def helper(*arguments, **options):
    return subprocess.run([sys.executable, str(ROOT / "desktop/interpreter.py"), *map(str, arguments)], text=True,
                          stdin=subprocess.DEVNULL, capture_output=True, timeout=60, **options)


def test_the_helper_runs_scripts_code_and_modules_like_python(tmp_path):
    (tmp_path / "neighbour.py").write_text("name = 'neighbour'\n")
    script = tmp_path / "script.py"
    script.write_text("import sys, neighbour\nif __name__ == '__main__': print(neighbour.name, sys.argv[1:])\nsys.exit(3)\n")
    run = helper("-u", "-B", script, "-c", "--flag")
    assert (run.returncode, run.stdout.strip()) == (3, "neighbour ['-c', '--flag']")
    assert helper("-c", "import sys; print(sys.argv)", "a").stdout.strip() == "['-c', 'a']"
    assert helper("-X", "utf8", "-W", "ignore", "-m", "json.tool", "-h").returncode == 0
    assert helper("-m", "neighbour", cwd=tmp_path).returncode == 0
    assert "No module named" in helper("-I", "-m", "neighbour", cwd=tmp_path).stderr
    failed = helper("-c", "raise ValueError('x')")
    assert failed.returncode == 1 and "ValueError: x" in failed.stderr
    assert helper().returncode == helper("--version-of-something").returncode == 2


# Packaging --------------------------------------------------------------------------------------
@pytest.fixture
def build(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "packaging"))
    import build
    yield build
    sys.modules.pop("build")


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="needs the Git checkout")
def test_the_app_contains_the_portal_and_nothing_private(build):
    names = set(build.tracked())
    assert {"app.py", "run_task.py", "build_targets.py", "rtseg_version.py", "static/index.html", "static/desktop.js", "LICENSE"} <= names
    # Every top-level module that a shipped file imports is shipped too.
    modules = {path.stem for path in ROOT.glob("*.py")} - {"conftest"}
    for name in names:
        if name.endswith(".py"):
            tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
            used = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
            used |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module and not node.level}
            assert {f"{module}.py" for module in used & modules} <= names, name
    assert not [name for name in names if re.search(r"(^|/)(quotes|tests|\.git|docs|deploy)(/|$)", name)]


def test_only_programs_without_a_signature_are_signed(build, monkeypatch, tmp_path):
    def program(name, magic, table, entry):
        header = bytearray(512)
        header[60] = 128
        header[152:154] = magic
        header[152 + table + 32:152 + table + 40] = entry
        (tmp_path / name).write_bytes(header)
        return tmp_path / name
    signed, none = b"\0\x10\0\0\x80\x20\0\0", bytes(8)
    files = [program(*parts) for parts in (("a.exe", b"\x0b\x02", 112, none), ("b.dll", b"\x0b\x01", 96, none),
                                           ("c.dll", b"\x0b\x02", 112, signed), ("d.dll", b"\x0b\x01", 96, signed))]
    calls = []

    def run(*command):
        calls.append([path.name for path in command[len(build.SSIGN):]])
        if len(calls) == 1:  # The service refuses a login code that was already used.
            raise subprocess.CalledProcessError(1, "ssign")
        program("a.exe", b"\x0b\x02", 112, signed), program("b.dll", b"\x0b\x01", 96, signed)
    monkeypatch.setattr(build, "run", run)
    monkeypatch.setattr(build.time, "sleep", lambda seconds: None)
    build.sign_windows(*files)
    assert calls == [["a.exe", "b.dll"]] * 2

    # Every batch can meet a login code that was already used, however many batches there are.
    files, tries = [program(f"{number}.pyd", b"\x0b\x02", 112, none) for number in range(301)], []

    def run_every_second_time(*command):
        tries.append(command)
        if len(tries) % 2:
            raise subprocess.CalledProcessError(1, "ssign")
        for path in command[len(build.SSIGN):]:
            program(path.name, b"\x0b\x02", 112, signed)
    monkeypatch.setattr(build, "run", run_every_second_time)
    build.sign_windows(*files)
    assert len(tries) == 14 and all(map(build.signed, files))


def locked():
    text = (ROOT / "packaging/requirements.txt").read_text(encoding="utf-8")
    return {name.lower().replace("_", "-"): version for name, version in re.findall(r"^([\w.-]+)==([^ ;\\]+)", text, re.M)}


def test_the_lock_follows_the_portal_and_leaves_out_gpl_packages():
    pins = locked()
    assert not {"html2text", "opencv-python", "ipython"} & pins.keys()
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            name, wanted = re.match(r"([\w.-]+)(?:\[\w+\])?([^;]*)", line).groups()
            exact = re.fullmatch(r"==(.+)", wanted.strip())
            assert name.lower() in pins and (not exact or pins[name.lower()] == exact[1]), line


def test_gpl_packages_stop_the_build(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "packaging"))
    import notices
    monkeypatch.setattr(notices, "distributions", lambda sources: [])
    for kind in ("GPL-3.0-or-later", "GNU General Public License v3 (GPLv3)", "AGPL-3.0"):
        with pytest.raises(SystemExit, match="GPL"):
            notices.write(tmp_path / "n.txt", [], [("bad", "1", kind, "")])
    notices.write(tmp_path / "n.txt", [], [("good", "1", "LGPL-2.1", "text"), ("python", "3", "PSF-2.0", "text")])
    assert "good 1: LGPL-2.1" in (tmp_path / "n.txt").read_text()


def test_the_colab_client_gets_plain_text_from_html(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "packaging/shims"))
    import html2text
    assert html2text.html2text("<style>p{}</style><h1>A &amp; B</h1><ul><li>one<li>two</ul><script>x()</script>") == "A & B\n- one\n- two\n"
    sys.modules.pop("html2text")
