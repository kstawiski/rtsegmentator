"""Folders, bundled tools and environment of the desktop app."""
import os
import sys
from pathlib import Path

NAME = "RTsegmentator"
# The one place to change once app.py knows WORKER_MODE=desktop.
WORKER_MODE = "local"
RETENTION_HOURS = "720"

FROZEN = bool(getattr(sys, "frozen", False))
BUNDLE = Path(sys._MEIPASS) if FROZEN else Path(__file__).resolve().parents[1]
# The portal's own files stay plain files, because it starts many of them as scripts.
APP_ROOT = BUNDLE / "app" if FROZEN else BUNDLE
SUFFIX = ".exe" if sys.platform == "win32" else ""
PROGRAM = sys.executable
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))


def data_root():
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local") / NAME
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support" / NAME
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / NAME


def interpreter():
    """A Python for scripts. The app's own program is not one: it would open another window."""
    return Path(PROGRAM).with_name("rtseg-python" + SUFFIX) if FROZEN else Path(PROGRAM)


def configure(root):
    """Set the environment that app.py and every process it starts will read."""
    python = str(interpreter())
    for name in list(os.environ):
        if name in ("PYTHONHOME", "PYTHONPATH") or name.startswith("_PYI_"):
            del os.environ[name]
    os.environ.update(
        WORKER_MODE=WORKER_MODE, PORTAL_DATA=str(root / "data"), PORTAL_CONFIG_DIR=str(root / "config"),
        RTSEG_APP_ROOT=str(APP_ROOT), PORTAL_PYTHON=python, LOCAL_PYTHON=python,
        PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    os.environ.setdefault("RETENTION_HOURS", RETENTION_HOURS)
    if FROZEN:
        os.environ["RTSEG_UV"] = str(BUNDLE / "tools" / ("uv" + SUFFIX))
        sys.executable = python
        if sys.platform == "win32":
            # Processes inherit this folder, and other programs would load our libraries from it.
            import ctypes
            ctypes.windll.kernel32.SetDllDirectoryW(None)
        else:
            # The bundled OpenSSL looks for certificates where it was built.
            import certifi
            os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    for folder in ("data", "config"):
        (root / folder).mkdir(parents=True, exist_ok=True)
