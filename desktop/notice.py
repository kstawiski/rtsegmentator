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
        # Works before anything of the app is loaded. The text is an argument of the script, never part of it.
        script = ("on run argv", "activate", "display dialog (item 1 of argv) with title (item 2 of argv) buttons {\"OK\"} "
                  "default button 1", "end run")
        subprocess.run(["/usr/bin/osascript", *[part for line in script for part in ("-e", line)], text, NAME],
                       capture_output=True)
    else:
        print(text, file=sys.stderr)


def boxes():
    """The open messages of this app on Windows. Other windows can have the same title."""
    import ctypes
    found = []
    while box := ctypes.windll.user32.FindWindowExW(None, found[-1] if found else None, "#32770", NAME):
        found.append(box)
    return found


def confirm(text, other="Cancel"):
    """Ask before quitting, on the main thread. True means quit."""
    if sys.platform == "win32":
        import ctypes
        return ctypes.windll.user32.MessageBoxW(None, text, NAME, 0x1 | 0x30 | 0x10000) == 1
    if sys.platform == "darwin":
        # An alert of this program has its icon in the Dock, which finds it behind the web browser.
        import AppKit
        program = AppKit.NSApplication.sharedApplication()
        program.setActivationPolicy_(AppKit.NSApplicationActivationPolicyRegular)
        program.activateIgnoringOtherApps_(True)
        alert = AppKit.NSAlert.alloc().init()
        alert.setMessageText_(NAME)
        alert.setInformativeText_(text)
        for name in ("Quit", other):
            alert.addButtonWithTitle_(name)
        return alert.runModal() == AppKit.NSAlertFirstButtonReturn
    return input(f"{text} [y/N] ").strip().lower() == "y"
