"""Check an installed app from outside: python packaging/check_artifact.py PROGRAM OUTPUT_FOLDER

Runs the app's own tests, then looks for processes that outlived it. Needs only the standard library, except for
--compute-server.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

WINDOWS = sys.platform == "win32"


def processes(program):
    """Command lines of processes that run from the app's folder or use its test data."""
    if WINDOWS:
        listed = json.loads(subprocess.run(
            ["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Process | Select-Object ProcessId, ExecutablePath, "
             "CommandLine | ConvertTo-Json -Compress"], capture_output=True, text=True, encoding="utf-8", errors="replace",
            check=True).stdout)
        lines = [f"{item['ProcessId']} {item['ExecutablePath']} {item['CommandLine']}" for item in listed]
    else:
        lines = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True, check=True).stdout.splitlines()
    marks = (str(program.parent).lower(), "rtseg-check-")
    return [line.strip() for line in lines if any(mark in line.lower() for mark in marks)
            and "check_artifact" not in line and "Win32_Process" not in line]


def none_left(program, seconds=20):
    deadline = time.monotonic() + seconds
    while left := processes(program):
        if time.monotonic() > deadline:
            return left
        time.sleep(1)
    return []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("program", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--quick", action="store_true", help="only the window test")
    parser.add_argument("--no-keyboard", action="store_true", help="leave out the dialogs that are answered with the keyboard")
    parser.add_argument("--compute-server", action="store_true", help="let the app run a job on the server of stand_in_server.py")
    options = parser.parse_args()
    program, output = options.program.absolute(), options.output.absolute()
    output.mkdir(parents=True, exist_ok=True)
    failures = []

    def fail(text):
        failures.append(text)
        print("FAIL", text, flush=True)

    with tempfile.TemporaryDirectory(prefix="rtseg-check-", ignore_cleanup_errors=True) as temporary:
        def test(name, *arguments, seconds=400, environment=None):
            data, started = Path(temporary) / name, time.monotonic()
            command = [str(program), *arguments, "--data", str(data), "--report", str(output / f"{name}.json"),
                       "--screenshots", str(output / "screenshots")]
            try:
                code = subprocess.run(command, timeout=seconds, stdin=subprocess.DEVNULL,
                                      env={**os.environ, **(environment or {})}).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
            print(f"{name}: exit {code} after {time.monotonic() - started:.0f} s", flush=True)
            report = output / f"{name}.json"
            if report.is_file():
                for item in json.loads(report.read_text(encoding="utf-8"))["checks"]:
                    print(f"  {'ok  ' if item['ok'] else 'FAIL'} {item['name']} ({item['seconds']} s): {item['detail'] or ''}")
            if code:
                fail(f"{name} ended with {code}")
                for log in sorted((data / "logs").glob("*.log")):
                    print(f"--- {log.name}\n{log.read_text(encoding='utf-8', errors='replace')[-12000:]}", flush=True)
            if left := none_left(program):
                fail(f"{name} left processes: {left}")

        if options.compute_server:
            from stand_in_server import compute_server
            with compute_server(Path(temporary) / "server", output / "compute-server.log") as environment:
                test("self-test", "--self-test", environment=environment)
        elif not options.quick:
            test("self-test", "--self-test")
        test("window-test", "--window-test")
        if not options.quick:
            typed = () if options.no_keyboard else ("folder", "files", "save", "print", "quit")
            for dialog in (*typed, "browser", "stalled"):
                test(f"dialog-{dialog}", "--dialog-test", dialog)
            crash(program, Path(temporary) / "crash", fail)
            unusable(program, Path(temporary) / "unusable", output / "screenshots/start-failure.png", fail)
    if failures:
        sys.exit("\n".join(failures))


def unusable(program, data, picture, fail):
    """A start that cannot work shows a message until the person answers it."""
    data.write_text("a file where the data folder should be")
    app = subprocess.Popen([str(program), "--data", str(data)], stdin=subprocess.DEVNULL)
    time.sleep(12)
    if app.poll() is not None:
        return fail(f"a failed start showed no message: exit {app.returncode}")
    if WINDOWS:
        try:
            from PIL import ImageGrab
            ImageGrab.grab().save(picture)
        except ImportError:  # Only the build systems have this package.
            pass
        # Another program can be in front, so the answer goes to the message itself.
        import ctypes
        ctypes.windll.user32.PostMessageW(ctypes.windll.user32.FindWindowW("#32770", "RTsegmentator"), 0x10, 0, 0)  # WM_CLOSE
    else:
        subprocess.run(["/usr/sbin/screencapture", "-x", str(picture)], check=True)
        subprocess.run(["/usr/bin/osascript", "-e", 'tell application "System Events" to keystroke return'], check=True)
    try:
        code = app.wait(30)
    except subprocess.TimeoutExpired:
        app.kill()
        return fail("the message about a failed start could not be answered")
    print(f"start failure: message shown, exit {code}", flush=True)
    if code != 1 or none_left(program):
        fail(f"a failed start ended with {code}")


def crash(program, data, fail):
    """Kill the running app without warning, then start it again on the same data."""
    app = subprocess.Popen([str(program), "--data", str(data)], stdin=subprocess.DEVNULL)
    deadline = time.monotonic() + 120
    while not (data / "instance.json").is_file():
        if time.monotonic() > deadline or app.poll() is not None:
            return fail("the app did not start for the crash test")
        time.sleep(0.5)
    time.sleep(5)
    before = len(processes(program))
    app.kill()
    app.wait()
    left = none_left(program)
    print(f"crash: {before} processes before, {len(left)} after", flush=True)
    if left:
        fail(f"a crash left processes: {left}")
    code = subprocess.run([str(program), "--self-test", "--data", str(data)], timeout=600, stdin=subprocess.DEVNULL).returncode
    if code:
        fail(f"the app did not start after a crash: {code}")


if __name__ == "__main__":
    os.environ.pop("PYTHONHOME", None)
    main()
