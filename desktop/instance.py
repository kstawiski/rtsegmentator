"""One running app per data folder. A second start brings the first window to the front."""
import json
import os
import sys
import time
import urllib.error
import urllib.request

from desktop.guard import SHOW
from platform_support import lock_file, make_private, unlock_file

# System proxy settings must not apply to this computer.
local = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class Instance:
    def __init__(self, root):
        self.lock_path, self.record = root / "instance.lock", root / "instance.json"
        self.fd = None

    def acquire(self):
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            lock_file(fd, blocking=False)
        except BlockingIOError:
            os.close(fd)
            return False
        self.fd = fd
        self.record.unlink(missing_ok=True)
        return True

    def publish(self, guard):
        staged = self.record.with_suffix(".tmp")
        staged.write_text(json.dumps({"pid": os.getpid(), "origin": guard.origin, "key": guard.show_key}))
        make_private(staged)
        os.replace(staged, self.record)

    def show_first(self, timeout=60):
        """Ask the running app to show its window; it may still be starting."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                running = json.loads(self.record.read_text())
                if sys.platform == "win32":
                    # Windows lets a program come to the front only with the consent of the active one.
                    import ctypes
                    ctypes.windll.user32.AllowSetForegroundWindow(running["pid"])
                local.open(urllib.request.Request(running["origin"] + SHOW, method="POST", data=b"",
                                                  headers={"X-RTsegmentator-Key": running["key"]}), timeout=5).close()
                return True
            except (OSError, ValueError, KeyError):
                time.sleep(0.3)
        return False

    def release(self):
        if self.fd is not None:
            self.record.unlink(missing_ok=True)
            unlock_file(self.fd)
            os.close(self.fd)
            self.fd = None
