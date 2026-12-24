"""No process of the app outlives it."""
import os
import signal
import subprocess
import sys
import time
import webbrowser

from desktop import settings  # noqa: F401  (puts the portal's modules on the path)
from platform_support import kill_survivors, process_identity, process_tree, signal_process

job = None


def tie_children():
    """Windows ends every process in this job together with the app, even after a crash."""
    global job
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    class Limits(ctypes.Structure):
        _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64), ("flags", wintypes.DWORD),
                    ("minimum", ctypes.c_size_t), ("maximum", ctypes.c_size_t), ("processes", wintypes.DWORD),
                    ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD),
                    ("counters", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    limits = Limits(flags=0x2000 | 0x800)  # KILL_ON_JOB_CLOSE, and BREAKAWAY_OK for the web browser
    if not (job and kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            and kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess())):
        raise ctypes.WinError(ctypes.get_last_error())
    # The installer and the uninstaller look for this name before they touch the files.
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW(None, False, "RTsegmentator-running")


def open_browser(url):
    if sys.platform == "win32":
        # The browser must survive the app, so it starts outside the job.
        try:
            subprocess.Popen(["rundll32.exe", "url.dll,FileProtocolHandler", url],
                             creationflags=subprocess.CREATE_BREAKAWAY_FROM_JOB)
            return
        except OSError:
            pass
    webbrowser.open(url)


def open_folder(path):
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", str(path)], check=False)


def stop_children(grace=3):
    if sys.platform == "win32":
        return  # The job ends them.
    children = process_tree(os.getpid())
    children.pop(os.getpid(), None)
    for child in children:
        signal_process(child, signal.SIGTERM)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline and any(process_identity(child) for child in children):
        time.sleep(0.05)
    kill_survivors(children)
