"""Start the desktop app: python -m desktop, or the RTsegmentator program."""
import argparse
import faulthandler
import logging
import logging.handlers
import os
import sys
from pathlib import Path

from desktop import notice, processes, settings

TEST_SECONDS = 300  # Then a test writes where every thread waits, and ends.


def options(argv):
    parser = argparse.ArgumentParser(prog=settings.NAME)
    parser.add_argument("--data", type=Path, help="folder for jobs, settings and logs")
    parser.add_argument("--self-test", action="store_true", help="check the installed app without a window")
    parser.add_argument("--window-test", action="store_true", help="check the page in the window, then close")
    parser.add_argument("--dialog-test", choices=("folder", "files", "save", "print", "quit", "browser", "stalled"),
                        help="open a native dialog, answer it with the keyboard, then close")
    parser.add_argument("--report", type=Path, help="write the result of a test to this JSON file")
    parser.add_argument("--screenshots", type=Path, help="folder for the screenshots of --window-test")
    # macOS adds arguments of its own, for example -psn_0_12345.
    return parser.parse_known_args(argv)[0]


def start_log(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    folder = root / "logs"
    folder.mkdir(exist_ok=True)
    if sys.stdout is None or sys.stderr is None:  # A Windows program without a console has neither.
        sys.stdout = sys.stderr = (folder / "output.log").open("a", encoding="utf-8", buffering=1)
    path = folder / "rtsegmentator.log"
    handler = logging.handlers.RotatingFileHandler(path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(logging.INFO)
    crash = (folder / "crash.log").open("a")  # A second start must not erase the log of the first.
    faulthandler.enable(crash)
    return path, crash


def run(choice, root):
    from desktop.instance import Instance
    from desktop.shell import Shell
    instance = Instance(root)
    if not instance.acquire():
        if instance.show_first():
            return 0
        raise RuntimeError("RTsegmentator is already running but does not answer. End it in the "
                           f"{'Task Manager' if sys.platform == 'win32' else 'Activity Monitor'} and open it again.")
    processes.tie_children()
    shell = Shell(root, instance)
    try:
        if choice.self_test or choice.window_test or choice.dialog_test:
            from desktop import selftest
            return selftest.run(shell, choice)
        return shell.run_window()
    finally:
        shell.finish()


def main(argv=None):
    choice = options(sys.argv[1:] if argv is None else argv)
    root = (choice.data or settings.data_root()).absolute()
    log, testing = None, False
    try:
        log, crash = start_log(root)
        testing = choice.self_test or choice.window_test or choice.dialog_test
        if testing:
            faulthandler.dump_traceback_later(TEST_SECONDS, file=crash, exit=True)
        settings.configure(root)
        from rtseg_version import __version__
        logging.info("RTsegmentator %s starts", __version__)
        code = run(choice, root)
    except Exception as exc:
        logging.exception("The app stopped")
        code = 1
        text = (f"RTsegmentator could not start.\n\n{exc or type(exc).__name__}"
                + (f"\n\nDetails are in this file:\n{log}" if log else ""))
        if testing:
            print(text, file=sys.stderr)
        else:
            notice.error(text)
    logging.info("RTsegmentator ends with code %s", code)
    logging.shutdown()
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.flush()
    # Threads that wait for a stopped model must not keep the process alive.
    os._exit(code)
