"""Build the desktop app for this computer: python packaging/build.py [app] [package]

`app` builds the app folder and `package` makes the files for the release from it. Without an argument both run.
Installs nothing. The packages of packaging/requirements.txt must be present. The results are in
dist/desktop. Signing runs only when its environment variables are set (docs/PUBLIC_RELEASE_CHECKLIST.md).
"""
import compileall
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import time
import urllib.request
import zipfile
from pathlib import Path

import make_icons

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = ROOT / "build/desktop"
OUT = ROOT / "dist/desktop"
TREE = WORK / "app"
VERSION = re.search(r'__version__ = "([^"]+)"', (ROOT / "rtseg_version.py").read_text(encoding="utf-8")).group(1)
MACOS = "14.0"  # Also MACOSX_DEPLOYMENT_TARGET in .github/workflows/desktop.yml.
WINDOWS, MAC = sys.platform == "win32", sys.platform == "darwin"
UV = WORK / ("uv.exe" if WINDOWS else "uv")
UV_LICENCE = WORK / "uv-licences.txt"
SSIGN = ("ssign", "--name", "RTsegmentator", "--url", "https://github.com/kstawiski/rtsegmentator")
# Not needed to run the portal. Everything else that Git tracks goes into the app.
LEFT_OUT = {".github", "deploy", "desktop", "docker", "docs", "packaging", "scripts", "tests", "Dockerfile", "conftest.py",
            "compose.yaml", "compose.remote-worker.yaml", "compose.compute.yaml", "compute_server.py", "compute_job.py",
            "model_download.py", "mkdocs.yml", "dicom-rt-portal.service", "codemeta.json", "CITATION.cff",
            "requirements-dev.txt", "requirements-docs.txt"}


def tracked():
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout.decode()
    for name in filter(None, listed.split("\0")):
        top = name.split("/")[0]
        if top not in LEFT_OUT and not (top.startswith(".") or "/" not in name and name.endswith(".md")):
            yield name


def prepare():
    shutil.rmtree(WORK, ignore_errors=True)
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    for name in tracked():
        target = TREE / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    private = [path for path in TREE.rglob("*") if path.name in ("quotes", "tests", ".git") or path.suffix in (
        ".pt", ".pth", ".ckpt", ".onnx", ".dcm", ".gz", ".npz", ".zip")]
    if private:
        sys.exit(f"These files do not belong in the app: {private}")
    # The app folder may be read-only, so the scripts are compiled now.
    if not compileall.compile_dir(TREE, quiet=1, invalidation_mode=__import__("py_compile").PycInvalidationMode.UNCHECKED_HASH,
                                  stripdir=str(TREE)):
        sys.exit("A script of the portal does not compile")
    make_icons.write(WORK)
    fetch_uv()


def fetch_uv():
    pin = json.loads((HERE / "uv.json").read_text())["wheels"][f"{sys.platform}-{platform.machine()}"]
    with urllib.request.urlopen(pin["url"], timeout=120) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != pin["sha256"]:
        sys.exit("The uv download does not match its checksum")
    with zipfile.ZipFile(io.BytesIO(content)) as wheel:
        names = wheel.namelist()
        UV.write_bytes(wheel.read(next(name for name in names if name.endswith("/scripts/" + UV.name))))
        UV_LICENCE.write_text("\n\n".join(wheel.read(name).decode() for name in names if "/licenses/" in name), encoding="utf-8")
    UV.chmod(0o755)


def other_parts():
    """Licences of what is not a Python package: (name, version, licence, text)."""
    libraries = Path(sysconfig.get_path("stdlib"))
    python = next(path for path in (Path(sys.base_prefix) / "LICENSE.txt", libraries / "LICENSE.txt",
                                    libraries / "LICENSE", Path(sys.base_prefix) / "LICENSE") if path.is_file())
    import importlib.metadata
    import PyInstaller
    bootloader = next(file.locate() for file in importlib.metadata.files("pyinstaller") if file.name == "COPYING.txt")
    parts = [("Python", platform.python_version(), "PSF-2.0", python.read_text(encoding="utf-8")),
             ("uv", json.loads((HERE / "uv.json").read_text())["version"], "Apache-2.0 OR MIT", UV_LICENCE.read_text(encoding="utf-8")),
             ("PyInstaller bootloader", PyInstaller.__version__, "free use in any program by special exception",
              Path(bootloader).read_text(encoding="utf-8"))]
    if WINDOWS:
        parts.append(("Microsoft WebView2 SDK libraries", "as in pywebview", "BSD-3-Clause",
                      (HERE / "licenses/WebView2.txt").read_text(encoding="utf-8")))
    return parts


def version_file(name):
    """The version details that Windows Explorer shows."""
    numbers = tuple(int(part) for part in (re.findall(r"\d+", VERSION) + ["0"] * 4)[:4])
    fields = {"CompanyName": "RTsegmentator contributors", "FileDescription": "RTsegmentator", "FileVersion": VERSION,
              "InternalName": name, "LegalCopyright": "Apache License 2.0. Research use only.",
              "OriginalFilename": name + ".exe", "ProductName": "RTsegmentator", "ProductVersion": VERSION}
    strings = ", ".join(f"StringStruct({key!r}, {value!r})" for key, value in fields.items())
    path = WORK / f"{name}-version.txt"
    path.write_text(f"VSVersionInfo(ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}), kids=[StringFileInfo("
                    f"[StringTable('040904B0', [{strings}])]), VarFileInfo([VarStruct('Translation', [1033, 1200])])])",
                    encoding="utf-8")
    return path


def run(*command, **options):
    print("+", *command, flush=True)
    return subprocess.run([str(part) for part in command], check=True, **options)


def zip_folder(folder, target):
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path, Path(folder.name) / path.relative_to(folder))


# Windows ------------------------------------------------------------------------------------
def signed(path):
    """True if the entry for signatures in the header of a Windows program or library is not empty."""
    with path.open("rb") as file:
        head = file.read(4096)
    start = int.from_bytes(head[60:64], "little") + 24
    entry = start + (144 if head[start:start + 2] == b"\x0b\x02" else 128)  # 64 or 32 bit
    return any(head[entry:entry + 8])


def sign_windows(*files):
    """Sign what has no signature yet with the certificate in Certum's cloud. ssign reads CERTUM_EMAIL and CERTUM_OTP."""
    failures = 0
    while left := [file for file in files if not signed(file)][:50]:
        try:
            run(*SSIGN, *left)
            failures = 0
        except subprocess.CalledProcessError:
            failures += 1
            if failures == 5:
                raise
            time.sleep(40)  # Each login code works once and is replaced after 30 seconds.


def package_windows(folder):
    # Windows Explorer marks files from a downloaded zip, and .NET loads marked libraries only with this setting.
    (folder / "RTsegmentator.exe.config").write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n<configuration><runtime><loadFromRemoteSources enabled="true"/></runtime>'
        "</configuration>\n", encoding="utf-8")
    signing = bool(os.environ.get("CERTUM_OTP"))
    if signing:
        sign_windows(*(path for path in sorted(folder.rglob("*")) if path.suffix.lower() in (".exe", ".dll", ".pyd")))
    zip_folder(folder, OUT / f"RTsegmentator-{VERSION}-windows-x64-portable.zip")
    compiler = shutil.which("ISCC") or r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
    installer = f"RTsegmentator-{VERSION}-windows-x64-setup"
    options = ["/DSign", f"/Sssign={shutil.which('ssign')} {' '.join(SSIGN[1:])} $f"] if signing else []
    run(compiler, "/Qp", f"/DVersion={VERSION}", f"/DSource={folder}", f"/DIcon={WORK / 'icon.ico'}", f"/O{OUT}", f"/F{installer}",
        *options, HERE / "installer.iss")


# macOS --------------------------------------------------------------------------------------
def required_macos(app):
    """The newest macOS that any program or library in the app asks for."""
    newest = (0, 0)
    for path in app.rglob("*"):
        if path.is_file() and not path.is_symlink() and (path.suffix in (".so", ".dylib") or os.access(path, os.X_OK)):
            shown = subprocess.run(["xcrun", "vtool", "-arch", platform.machine(), "-show-build", str(path)],
                                   capture_output=True, text=True).stdout
            for value in re.findall(r"^\s*(?:minos|version) (\d+)\.(\d+)", shown, re.M)[:1]:
                newest = max(newest, tuple(map(int, value)))
    return newest


def package_macos(app):
    needed = required_macos(app)
    if needed > tuple(map(int, MACOS.split("."))):
        sys.exit(f"A library needs macOS {needed[0]}.{needed[1]}, but the app promises macOS {MACOS}")
    run("codesign", "--verify", "--deep", "--strict", app)
    staging = WORK / "dmg"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    run("ditto", app, staging / app.name)
    (staging / "Applications").symlink_to("/Applications")
    image = OUT / f"RTsegmentator-{VERSION}-macos-{'arm64' if platform.machine() == 'arm64' else 'x64'}.dmg"
    for attempt in range(5):  # Indexing by the system can hold the volume for a moment.
        try:
            run("hdiutil", "create", "-volname", f"RTsegmentator {VERSION}", "-srcfolder", staging, "-ov", "-format", "UDZO", image)
            break
        except subprocess.CalledProcessError:
            if attempt == 4:
                raise
            time.sleep(10)
    if os.environ.get("CODESIGN_IDENTITY"):
        run("codesign", "--force", "--timestamp", "--sign", os.environ["CODESIGN_IDENTITY"], image)
    if profile := os.environ.get("NOTARY_KEYCHAIN_PROFILE"):
        answer = json.loads(run("xcrun", "notarytool", "submit", image, "--keychain-profile", profile, "--wait",
                                "--output-format", "json", stdout=subprocess.PIPE).stdout)
        print(answer, flush=True)
        if answer["status"] != "Accepted":
            run("xcrun", "notarytool", "log", answer["id"], "--keychain-profile", profile)
            sys.exit("Apple did not accept the app")
        run("xcrun", "stapler", "staple", image)


def main(steps):
    folder = WORK / "dist/RTsegmentator"
    if "app" in steps:
        prepare()
        run(sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--distpath", WORK / "dist", "--workpath",
            WORK / "pyinstaller", HERE / "rtsegmentator.spec")
        size = sum(path.stat().st_size for path in folder.rglob("*") if path.is_file() and not path.is_symlink())
        print(f"Installed size: {size / 1e6:.0f} MB")
    if "package" in steps:
        if WINDOWS:
            package_windows(folder)
        elif MAC:
            package_macos(WORK / "dist/RTsegmentator.app")
        for path in sorted(OUT.iterdir()):
            print(f"{path.name}: {path.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main(sys.argv[1:] or ("app", "package"))
