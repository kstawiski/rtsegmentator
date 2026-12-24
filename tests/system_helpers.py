"""Programs and checks that work on Windows as well."""
import os
import stat
import subprocess
import sys


def write_program(path, code):
    """Make a program that runs this Python code. Windows needs a .cmd file, so use the returned path."""
    script = path.with_name(path.name + ".py")
    script.write_text(code, encoding="utf-8")
    if os.name == "nt":
        path = path.with_name(path.name + ".cmd")
        path.write_text(f'@"{sys.executable}" "%~dp0{script.name}" %*\n')
        return path
    path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
    path.chmod(0o755)
    return path


def is_private(path):
    """Whether other accounts are kept out of a folder that make_private closed, or of a file in it."""
    if os.name != "nt":
        return stat.S_IMODE(path.stat().st_mode) == (0o700 if path.is_dir() else 0o600)
    listed = subprocess.run(["icacls", str(path)], capture_output=True, text=True, check=True).stdout
    entries = [line for line in listed.splitlines() if ":(" in line]
    allowed = ("OWNER RIGHTS:", "NT AUTHORITY\\SYSTEM:", "BUILTIN\\Administrators:")
    return bool(entries) and all(any(who in entry for who in allowed) for entry in entries)
