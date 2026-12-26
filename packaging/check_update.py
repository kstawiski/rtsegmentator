"""Install this build over the last public release: python packaging/check_update.py FOLDER_WITH_THE_NEW_FILES OUTPUT_FOLDER

Uses the installation folder and the data folder of the person who runs it. It removes the app and leaves the data, as the
uninstaller does. Made for the build systems.
Needs the GitHub CLI and only the standard library.
"""
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
WINDOWS = sys.platform == "win32"
if WINDOWS:
    APP = Path(os.environ["LOCALAPPDATA"]) / "Programs/RTsegmentator"
    DATA = Path(os.environ["LOCALAPPDATA"]) / "RTsegmentator"
    MENU = Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs/RTsegmentator.lnk"
    PROGRAM, PYTHON, KIND = APP / "RTsegmentator.exe", APP / "rtseg-python.exe", "windows-x64-setup.exe"
else:
    APP = Path.home() / "Applications/RTsegmentator.app"
    DATA = Path.home() / "Library/Application Support/RTsegmentator"
    PROGRAM, PYTHON, KIND = APP / "Contents/MacOS/RTsegmentator", APP / "Contents/MacOS/rtseg-python", "macos-arm64.dmg"


def run(*command, seconds=600, **options):
    print("+", *command, flush=True)
    return subprocess.run([str(part) for part in command], check=True, timeout=seconds, stdin=subprocess.DEVNULL, **options)


def github(*arguments):
    return json.loads(run("gh", *arguments, cwd=HERE, capture_output=True).stdout)


def last_release(folder, version):
    """The file of the newest public release, if possible of another version than this build."""
    tags = [release["tagName"] for release in github("release", "list", "--exclude-drafts", "--exclude-pre-releases", "--json", "tagName")]
    for tag in sorted(tags, key=lambda tag: tag == f"v{version}"):
        names = [asset["name"] for asset in github("release", "view", tag, "--json", "assets")["assets"]]
        for name in names:
            if name.endswith(KIND):
                run("gh", "release", "download", tag, "--pattern", name, "--dir", folder, cwd=HERE)
                return folder / name, tag[1:]
    sys.exit(f"No public release has a file for {KIND}")


def install(file, log):
    if WINDOWS:
        return run(file, "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", f"/LOG={log}")
    with tempfile.TemporaryDirectory() as volume:
        run("hdiutil", "attach", file, "-nobrowse", "-readonly", "-mountpoint", volume)
        try:
            shutil.rmtree(APP, ignore_errors=True)  # Finder replaces an app as a whole.
            run("ditto", Path(volume) / APP.name, APP)
        finally:
            run("hdiutil", "detach", "-force", volume)


def use(action, python=PYTHON):
    print(f"+ use_data.py {action}", flush=True)
    done = subprocess.run([str(python), str(HERE / "use_data.py"), action], capture_output=True, text=True, encoding="utf-8", timeout=300,
                          stdin=subprocess.DEVNULL)
    if done.returncode:
        sys.exit(f"use_data.py {action} ended with {done.returncode}\n{done.stdout[-3000:]}\n{done.stderr[-6000:]}")
    found = json.loads(done.stdout.splitlines()[-1])
    print(json.dumps(found, indent=2), flush=True)
    return found


def installed():
    return {path.relative_to(APP).as_posix(): path for path in APP.rglob("*") if path.is_file()}


def check_files(archive):
    """The installed files are those of this build, which the portable version holds too, and the uninstaller."""
    files = installed()
    with zipfile.ZipFile(archive) as portable:
        new = {entry.filename.partition("/")[2]: entry.CRC for entry in portable.infolist()}
    left = sorted(name for name in files.keys() - new.keys() if not re.fullmatch(r"unins000\.(exe|dat|msg)", name))
    changed = sorted(name for name in new if name not in files or zlib.crc32(files[name].read_bytes()) != new[name])
    if left or changed:
        sys.exit(f"Files of the old version are still there: {left[:20]}\nFiles are missing or not those of this build: {changed[:20]}")
    print(f"{len(new)} files of this build, none of the old version", flush=True)


def uninstall():
    if not WINDOWS:
        return shutil.rmtree(APP)
    import winreg
    run(APP / "unins000.exe", "/VERYSILENT", "/SUPPRESSMSGBOXES")
    deadline = time.monotonic() + 60
    while APP.exists():  # A copy of the uninstaller deletes the last files.
        if time.monotonic() > deadline:
            sys.exit(f"The uninstaller left {[str(path) for path in APP.rglob('*')][:20]}")
        time.sleep(0.5)
    if MENU.exists():
        sys.exit("The uninstaller left the Start menu entry")
    try:
        winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Uninstall"
                       r"\{6D0C2B6E-5C0B-4B0E-9E0C-3B1B7D7C4A51}_is1").Close()
    except FileNotFoundError:
        return
    sys.exit("Windows still lists the app as installed")


def contents():
    """Every file of the data folder except the logs, with its size."""
    return {path.relative_to(DATA).as_posix(): path.stat().st_size for path in DATA.rglob("*")
            if path.is_file() and "logs" not in path.relative_to(DATA).parts[:1]}


def main(folder, output):
    new = next(folder.glob(f"*-{KIND}"))
    version = re.match(r"RTsegmentator-(.+)-(?:windows|macos)-", new.name)[1]
    output.mkdir(parents=True, exist_ok=True)
    if APP.exists() or DATA.exists():
        sys.exit(f"{APP} or {DATA} is already there. This test would delete it.")
    with tempfile.TemporaryDirectory() as temporary:
        old, old_version = last_release(Path(temporary), version)
        install(old, output / "setup-old.log")
        run(PROGRAM, "--self-test")  # Imports a study and runs a job.
        before = use("save")
        if before["version"] != old_version or "complete" not in {status for status, _ in before["jobs"].values()}:
            sys.exit(f"Version {old_version} did not work before the update")
        if WINDOWS:
            (APP / "_internal/of_the_old_version.py").touch()  # check_files must not find it again.
        install(new, output / "setup-new.log")
    if WINDOWS:
        portable = next(folder.glob("*-windows-x64-portable.zip"))
        check_files(portable)
    else:
        shown = plistlib.loads((APP / "Contents/Info.plist").read_bytes())["CFBundleShortVersionString"]
        if shown != version:
            sys.exit(f"macOS shows version {shown}")
    after = use("show")
    if after != {**before, "version": version}:
        sys.exit(f"The update from {old_version} to {version} changed the data. It should be: {json.dumps({**before, 'version': version})}")
    run(PROGRAM, "--window-test", "--report", output / "window-test.json", "--screenshots", output / "screenshots")
    kept = contents()
    uninstall()
    if contents() != kept or not kept:
        sys.exit("The uninstaller changed the data")
    if WINDOWS:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            with zipfile.ZipFile(portable) as archive:
                archive.extractall(temporary)
            shown = use("show", Path(temporary) / "RTsegmentator/rtseg-python.exe")
        if shown["settings"] != after["settings"] or not after["jobs"].items() <= shown["jobs"].items():
            sys.exit("The portable version does not find the data")
    else:
        # docs/desktop.md names the folders to delete.
        named = {"Application Support/RTsegmentator", "WebKit/rtsegmentator.desktop", "Caches/rtsegmentator.desktop",
                 "Preferences/rtsegmentator.desktop.plist"}
        found = {f"{path.parent.name}/{path.name}" for path in (Path.home() / "Library").glob("*/*") if "rtsegmentator" in path.name.lower()}
        if not found <= named:
            sys.exit(f"The app also leaves {found - named}")
    print(f"Updated from {old_version} to {version} and uninstalled, {len(kept)} files of data kept", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).absolute(), Path(sys.argv[2]).absolute())
