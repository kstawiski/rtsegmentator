"""File locks, process trees, file replacement and private files on Linux, macOS and Windows.

Linux reads /proc. The other systems use psutil, which requirements.txt installs only there."""
from __future__ import annotations

from contextlib import nullcontext, suppress
import errno
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import time

WINDOWS = os.name == "nt"
PROC = Path("/proc/self/stat").exists()
if WINDOWS:
    import msvcrt
else:
    import fcntl

KILL = getattr(signal, "SIGKILL", signal.SIGTERM)  # On Windows os.kill ends the process with either.
# A windowed program on Windows otherwise opens a console for each command it runs.
NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if WINDOWS else {}
FILE_IN_USE = threading.Lock() if WINDOWS else nullcontext()
LOCK_OFFSET = 2 ** 31 - 2  # Windows also blocks reads of a locked byte, so the lock lies past any content.


# Files --------------------------------------------------------------------------------------
def lock_file(fd, *, blocking=True):
    """Lock an open file for one holder. BlockingIOError: someone else holds it."""
    if not WINDOWS:
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        return
    while not _lock_byte(fd, msvcrt.LK_NBLCK):
        if not blocking:
            raise BlockingIOError(errno.EWOULDBLOCK, "The file is locked")
        time.sleep(0.02)


def unlock_file(fd):
    if WINDOWS:
        _lock_byte(fd, msvcrt.LK_UNLCK)
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)


def _lock_byte(fd, mode):
    fd = fd if isinstance(fd, int) else fd.fileno()
    position = os.lseek(fd, 0, os.SEEK_CUR)
    try:
        os.lseek(fd, LOCK_OFFSET, os.SEEK_SET)
        msvcrt.locking(fd, mode, 1)
        return True
    except PermissionError:
        return False
    finally:
        os.lseek(fd, position, os.SEEK_SET)


def open_folder_lock(folder):
    """A descriptor for lock_file that stands for this folder; OSError if it is not a real folder."""
    folder = Path(folder)
    if not WINDOWS:
        return os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    # Windows cannot open a folder, and an open file inside would block deleting it.
    if folder.is_symlink() or not folder.is_dir():
        raise NotADirectoryError(str(folder))
    return os.open(_folder_lock_path(folder), os.O_RDWR | os.O_CREAT)


def remove_folder_lock(folder):
    """Remove what open_folder_lock left beside a deleted folder; a lock still in use stays."""
    if WINDOWS and not Path(folder).exists():
        with suppress(OSError):
            _folder_lock_path(Path(folder)).unlink()


def _folder_lock_path(folder):
    return folder.with_name(f".{folder.name}.lock")


def _while_in_use(action, seconds=5):
    """Repeat an action that Windows refuses while another thread or a virus scanner has the file open."""
    deadline = time.monotonic() + (seconds if WINDOWS else 0)
    while True:
        try:
            return action()
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
        time.sleep(0.01)


def replace_file(source, target, seconds=5):
    """os.replace that waits for readers to close the files."""
    def replace():
        with FILE_IN_USE:
            os.replace(source, target)
    _while_in_use(replace, seconds)


def read_text(path):
    """Text of a file that replace_file may be replacing at this moment."""
    def read():
        with FILE_IN_USE:
            return Path(path).read_text(encoding="utf-8")
    return _while_in_use(read, 2)


def remove_folder(path, hidden):
    """Delete a folder. On Windows an open file blocks this, so the folder first moves to `hidden`:
    it disappears as a whole or, with a PermissionError, not at all."""
    if not WINDOWS:
        shutil.rmtree(path)
        return
    hidden.parent.mkdir(exist_ok=True)
    _while_in_use(lambda: os.rename(path, hidden))
    with suppress(PermissionError):  # The caller's next clean-up pass removes a rest that is still being scanned.
        _while_in_use(lambda: shutil.rmtree(hidden))


def make_private(path):
    """Only the owner may open this file or folder. On Windows also administrators; there it is a best effort."""
    folder = os.path.isdir(path)
    if not WINDOWS:
        os.chmod(path, 0o700 if folder else 0o600)
        return
    # The rights Python gives a folder made with mode 0o700: owner, system and administrators.
    rights = [f"*{sid}:{'(OI)(CI)' if folder else ''}F" for sid in ("S-1-3-4", "S-1-5-18", "S-1-5-32-544")]
    with suppress(OSError, subprocess.SubprocessError):
        subprocess.run(["icacls", str(path), "/inheritance:r", "/grant:r", *rights],
                       capture_output=True, timeout=30, **NO_WINDOW)


def stored_name(name):
    """The name under which an uploaded file is kept. Windows forbids some characters, and a colon there
    would hide the content in a second stream of another file."""
    if not WINDOWS:
        return name
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)[-100:].rstrip(". ") or "upload"


# Processes ----------------------------------------------------------------------------------
def process_identity(pid):
    """(state, parent pid, start time) of a process, or None once it is gone. State Z is a zombie."""
    if PROC:
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            return fields[0], int(fields[1]), fields[19]
        except (OSError, IndexError, ValueError):
            return None
    import psutil
    try:
        process = psutil.Process(pid)
        state = "Z" if process.status() == psutil.STATUS_ZOMBIE else "R"
        return state, process.ppid(), repr(process.create_time())
    except psutil.Error:
        return None


def process_tree(root):
    """Live processes descended from root, root included, mapped to their start times."""
    tree = {}
    if PROC:
        children, starts = {}, {}
        for entry in os.listdir("/proc"):
            stat = process_identity(int(entry)) if entry.isdigit() else None
            if stat and stat[0] != "Z":
                children.setdefault(stat[1], []).append(int(entry))
                starts[int(entry)] = stat[2]
        frontier = [root]
        while frontier:
            pid = frontier.pop()
            if pid in starts and pid not in tree:
                tree[pid] = starts[pid]
                frontier.extend(children.get(pid, []))
        return tree
    import psutil
    try:
        process = psutil.Process(root)
        members = [process, *process.children(recursive=True)]
    except psutil.Error:
        return tree
    for member in members:
        with suppress(psutil.Error):
            if WINDOWS or member.status() != psutil.STATUS_ZOMBIE:  # Windows has no zombies, and asking is slow.
                tree[member.pid] = repr(member.create_time())
    return tree


def process_cpu_times(root, tree=None):
    """CPU time by (PID, start time); child exit and PID reuse cannot hide activity."""
    samples = {}
    tree = process_tree(root) if tree is None else tree
    if PROC:
        for pid, started in tree.items():
            try:
                fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
                if fields[19] == started:
                    # Include waited-for children, which may start and exit between polls.
                    samples[(pid, started)] = sum(int(fields[i]) for i in (11, 12, 13, 14))
            except (OSError, ValueError, IndexError):
                pass
        return samples
    import psutil
    for pid, started in tree.items():
        with suppress(psutil.Error):
            process = psutil.Process(pid)
            if repr(process.create_time()) == started:
                times = process.cpu_times()
                samples[(pid, started)] = times.user + times.system
    return samples


def group_options(*, hidden=True):
    """Popen options for a process that stop_group can later stop with everything it started."""
    if not WINDOWS:
        return {"start_new_session": True}
    return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | (subprocess.CREATE_NO_WINDOW if hidden else 0)}


def signal_process(pid, sig):
    """Signal a process that may have ended already. Windows reports that in several ways."""
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        pass
    except OSError:
        if not WINDOWS:
            raise


def kill_survivors(tree):
    """Kill the processes of an earlier process_tree and what they started; start times guard against reused PIDs."""
    for pid, started in tree.items():
        stat = process_identity(pid)
        if stat and stat[0] != "Z" and stat[2] == started:
            for survivor in process_tree(pid):
                signal_process(survivor, KILL)


def kill_tree(pid):
    """Kill a process and all its descendants. Each is suspended before its children are listed, so that
    none can start another behind the scan. Windows needs this: it cannot ask a process to stop."""
    import psutil
    try:
        tree = [psutil.Process(pid)]
    except psutil.Error:  # It has ended; Windows still names it as the parent of what it left running.
        tree = [child for child in psutil.process_iter(["ppid"]) if child.info["ppid"] == pid]
    for process in tree:  # The list grows while it is read.
        with suppress(psutil.Error):
            process.suspend()
        with suppress(psutil.Error):
            tree.extend(child for child in process.children() if child not in tree)
    for process in tree:
        with suppress(psutil.Error):
            process.kill()
    psutil.wait_procs(tree, timeout=10)


def stop_group(process, grace):
    """Stop a process started with group_options and everything below it. With a grace period (in seconds)
    it is first asked to stop, except on Windows, which can only kill."""
    if WINDOWS:
        kill_tree(process.pid)
    else:
        # The PID of a process that has ended may belong to another one by now.
        tree = process_tree(process.pid) if process.returncode is None else {}
        if grace > 0:
            _signal_group(process.pid, signal.SIGTERM)
            _wait(process, grace)
        _signal_group(process.pid, signal.SIGKILL)
        kill_survivors(tree)
    _wait(process, 10)


def _wait(process, seconds):
    """Popen.wait holds a lock. A signal handler that interrupted it can neither wait nor poll, so look at the process."""
    deadline = time.monotonic() + seconds
    while process.poll() is None and time.monotonic() < deadline:
        stat = process_identity(process.pid)
        if stat is None or stat[0] == "Z":
            process.poll()  # The process may have ended after the first look.
            return
        time.sleep(0.02)


def _signal_group(pid, sig):
    with suppress(ProcessLookupError, PermissionError):  # macOS refuses a group of which only zombies are left.
        os.killpg(pid, sig)
