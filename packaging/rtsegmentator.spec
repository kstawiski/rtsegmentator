# PyInstaller build of the desktop app. Run packaging/build.py, which prepares the files it needs.
import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

HERE = Path(SPECPATH)
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import build
import notices

WORK, TREE = build.WORK, build.TREE
WINDOWS, MAC = sys.platform == "win32", sys.platform == "darwin"
SUFFIX = ".exe" if WINDOWS else ""

# The portal runs its own scripts as files, so they can import anything. Read all of them for the
# packages they use, and take the whole standard library except the parts for development.
own = [path.stem for path in TREE.glob("*.py")] + [path.parent.name for path in TREE.glob("*/__init__.py")]
own += [name for package in own if (TREE / package).is_dir() for name in collect_submodules(package)]
unused = {"antigravity", "ensurepip", "idlelib", "lib2to3", "pydoc_data", "this", "tkinter", "turtle", "turtledemo", "venv"}
standard = [name for name in sys.stdlib_module_names if name not in unused and not name.startswith("_")]
packages = ("asyncio", "collections", "concurrent", "ctypes", "email", "encodings", "html", "http", "importlib", "json",
            "logging", "multiprocessing", "sqlite3", "unittest", "urllib", "wsgiref", "xml", "xmlrpc", "zoneinfo")
standard += [name for package in packages for name in collect_submodules(package)]

data = [(str(path), str(Path("app") / path.relative_to(TREE).parent)) for path in TREE.rglob("*") if path.is_file()]
data += collect_data_files("colab_cli") + copy_metadata("google-colab-cli")

analysis = Analysis(
    [str(ROOT / "desktop/__main__.py"), str(ROOT / "desktop/interpreter.py")],
    pathex=[str(HERE / "shims"), str(TREE), str(ROOT)],
    binaries=[(str(build.UV), "tools")],
    datas=data,
    hiddenimports=[*own, *standard, "colab_cli.cli", "jupyter_kernel_client", "nbformat"],
    excludes=[*unused, "test", "setuptools", "pkg_resources", "PyInstaller", "webview.platforms.qt", "webview.platforms.gtk",
              "webview.platforms.android", "webview.platforms.cef"],
    noarchive=False,
)
# The files under app/ are the only copy of the portal's own modules.
portal = {name.split(".")[0] for name in own}
analysis.pure = [entry for entry in analysis.pure if entry[0].split(".")[0] not in portal]
# Video codecs of OpenCV, 28 MB that nothing here uses.
analysis.binaries = [entry for entry in analysis.binaries if "videoio_ffmpeg" not in entry[0]]

NOTICES = WORK / "THIRD_PARTY_NOTICES.txt"
notices.write(NOTICES, [entry[1] for entry in [*analysis.pure, *analysis.binaries, *analysis.datas]], build.other_parts())
analysis.datas += [("THIRD_PARTY_NOTICES.txt", str(NOTICES), "DATA"), ("LICENSE.txt", str(ROOT / "LICENSE"), "DATA")]

pyz = PYZ(analysis.pure)
identity = os.environ.get("CODESIGN_IDENTITY") or None


def program(script, name, console):
    others = {"__main__", "interpreter"} - {script}
    return EXE(
        pyz, [entry for entry in analysis.scripts if entry[0] not in others], [("X utf8", None, "OPTION")],
        exclude_binaries=True, name=name, console=console, upx=False,
        icon=str(HERE / ("icon.icns" if MAC else "icon.ico")), version=str(build.version_file(name)) if WINDOWS else None,
        codesign_identity=identity, entitlements_file=str(HERE / "entitlements.plist") if identity else None)


collected = COLLECT(program("__main__", "RTsegmentator", False), program("interpreter", "rtseg-python", True),
                    analysis.binaries, analysis.datas, name="RTsegmentator", upx=False)
if MAC:
    BUNDLE(collected, name="RTsegmentator.app", icon=str(HERE / "icon.icns"),
           bundle_identifier="io.github.kstawiski.rtsegmentator", version=build.VERSION,
           codesign_identity=identity, entitlements_file=str(HERE / "entitlements.plist") if identity else None,
           info_plist={
               "CFBundleDisplayName": "RTsegmentator", "CFBundleVersion": build.VERSION,
               "LSMinimumSystemVersion": build.MACOS, "LSApplicationCategoryType": "public.app-category.medical",
               "NSHighResolutionCapable": True, "NSPrincipalClass": "NSApplication",
               "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
               "NSHumanReadableCopyright": "RTsegmentator contributors. Apache License 2.0. Research use only."})
