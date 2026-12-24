"""Messages that work without a window, for a program whose console nobody sees."""
import subprocess
import sys

from desktop.settings import NAME


def error(text):
    show(text, error=True)


def show(text, *, error=False):
    if sys.platform == "win32":
        import ctypes
        icon = 0x10 if error else 0x40
        ctypes.windll.user32.MessageBoxW(None, text, NAME, icon | 0x10000)  # MB_SETFOREGROUND
    elif sys.platform == "darwin":
        dialog(text, ["OK"])
    else:
        print(text, file=sys.stderr)


def confirm(text):
    """Ask before quitting. True means quit."""
    if sys.platform == "win32":
        import ctypes
        return ctypes.windll.user32.MessageBoxW(None, text, NAME, 0x1 | 0x30 | 0x10000) == 1
    if sys.platform == "darwin":
        return dialog(text, ["Cancel", "Quit"]).strip().endswith("Quit")
    return input(f"{text} [y/N] ").strip().lower() == "y"


def dialog(text, buttons):
    # The text is an argument of the script, never part of it.
    names = ", ".join(f'"{name}"' for name in buttons)
    script = ["on run argv", "activate", f'display dialog (item 1 of argv) with title (item 2 of argv) buttons {{{names}}} '
              f'default button "{buttons[-1]}"', "end run"]
    command = ["/usr/bin/osascript"]
    for line in script:
        command += ["-e", line]
    return subprocess.run([*command, text, NAME], capture_output=True, text=True).stdout
