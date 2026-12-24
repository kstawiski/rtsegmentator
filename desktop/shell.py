"""The running app: portal, local server and native window."""
import json
import logging
import re
import shutil
import sys
import threading

from desktop import notice, processes, settings
from desktop.files import DesktopFiles, Problem
from desktop.guard import Guard, desktop_page
from desktop.server import Server

logger = logging.getLogger(__name__)
READY_SECONDS = 90
STARTING = """<!doctype html><meta charset="utf-8"><title>RTsegmentator</title>
<body style="font:18px system-ui;display:grid;place-items:center;height:95vh;margin:0;color:#00525c;background:#f7faf9">
<p role="status">Starting RTsegmentator…</p>"""
IN_BROWSER = ("RTsegmentator is open in your web browser, because its own window does not work on this computer. "
              "Keep this message open while you work.")


class Shell:
    def __init__(self, root, instance):
        self.root, self.instance = root, instance
        self.server = Server()
        self.portal = self.guard = self.files = self.window = self.failure = None
        self.leaving = self.asking = self.minimized = self.in_browser = False
        self.finished = threading.Lock()

    # Portal -------------------------------------------------------------------------------
    def start_portal(self, *, native=True):
        import app
        self.portal = app
        self.guard = Guard(app.app, self.server.port, on_show=self.show)
        if native:
            self.guard.page = lambda: desktop_page(app.STATIC_DIR)
            self.files = DesktopFiles(app, self.guard, self)
            app.app.include_router(self.files.router)
        self.server.start(self.guard)
        self.instance.publish(self.guard)

    def busy(self):
        """What a person would lose by quitting now, or None."""
        portal = self.portal
        if portal is None:
            return None
        if any(job["status"] in portal.ACTIVE_JOB_STATUSES for job in portal.list_jobs()["jobs"]):
            return "A job is still running. If you quit now, it stops and starts again when you next open RTsegmentator."
        if portal.targets.pending or portal.targets.running:
            return "Targets are still being built. If you quit now, this stops. You can build them again later."
        if self.installing():
            return "The local models are still being set up. If you quit now, this stops. You can start the setup again later."
        return None

    def installing(self):
        try:
            with self.files.fetch("/api/v1/compute", timeout=5) as response:
                return json.load(response)["runtime"]["state"] == "installing"
        except (AttributeError, Problem, OSError, ValueError, KeyError, TypeError):
            return False  # Without this answer nothing is known to run.

    def finish(self):
        """Stop the server and every process of the app. Interrupted jobs stay marked as running, so
        that the next start picks them up."""
        if not self.finished.acquire(blocking=False):
            return
        try:
            self.server.stop()
            if self.portal:
                self.portal.metadata_lock.acquire(timeout=5)
            processes.stop_children()
        except Exception:
            logger.exception("The app did not stop cleanly")
        finally:
            shutil.rmtree(self.root / "webview", ignore_errors=True)
            self.instance.release()

    # Window -------------------------------------------------------------------------------
    def run_window(self, after=None):
        """Show the window until it closes. `after` runs once the page is ready."""
        import webview
        if not has_web_view():
            self.start_portal(native=False)
            return self.run_browser()
        shutil.rmtree(self.root / "webview", ignore_errors=True)  # Left by a crash.
        self.screen = screen_size(webview)
        self.window = webview.create_window(settings.NAME, html=STARTING, min_size=(800, 560), text_select=True,
                                            zoomable=True, **self.place(1440, 960))
        self.window.events.closing += self.closing
        self.window.events.closed += self.close_others
        self.window.events.minimized += lambda: setattr(self, "minimized", True)
        self.window.events.restored += lambda: setattr(self, "minimized", False)
        self.window.events.maximized += lambda: setattr(self, "minimized", False)
        # A private session would clear the cookies again for each further window. The folder is
        # removed at the end instead, and the guard forbids storing images and results.
        webview.start(self.open_page, (after,), private_mode=False, storage_path=str(self.root / "webview"),
                      menu=self.menu(webview))
        if self.in_browser:
            return self.run_browser()
        if self.failure:
            raise self.failure
        return 0

    def place(self, width, height):
        """Size and position in the middle of the main screen, clear of its bars."""
        across, down = self.screen
        width, height = min(width, int(across * 0.92)), min(height, int(down * 0.86))
        return {"width": width, "height": height, "x": (across - width) // 2, "y": (down - height) // 3}

    def open_page(self, after):
        try:
            self.start_portal()
            self.window.load_url(self.guard.link())
            if not self.files.page["ready"].wait(READY_SECONDS):
                logger.error("The page did not load in the window; using the web browser")
                self.in_browser = True
                return self.close()
            if after:
                after(self)
        except Exception as exc:
            self.failure = exc
            self.close()

    def close(self):
        self.leaving = True
        self.window.destroy()

    def closing(self):
        """Runs when the person closes the window. False keeps it open."""
        reason = None if self.leaving else self.busy()
        if reason:
            if not self.asking:
                self.asking = True
                threading.Thread(target=self.ask, args=(reason,), daemon=True).start()
            return False
        self.leaving = True
        if sys.platform == "darwin" and not self.in_browser:
            # Quit in the app menu ends the process without returning from webview.start.
            self.window.native.orderOut_(None)
            self.finish()
        return True

    def ask(self, reason):
        try:
            if self.window.create_confirmation_dialog("Quit RTsegmentator?", reason + " Quit anyway?"):
                self.close()
        finally:
            self.asking = False

    def close_others(self):
        import webview
        for window in list(webview.windows):
            window.destroy()

    def show(self):
        if self.in_browser or self.window is None:
            return processes.open_browser(self.guard.link())
        if self.minimized:
            self.window.restore()
        # Never window.on_top: on Windows it can wait for the window's thread while that one waits for Python.
        self.window.show()

    def menu(self, webview):
        from webview.menu import Menu, MenuAction, MenuSeparator
        return [Menu("Tools", [
            MenuAction("Print…", print_active),
            MenuAction("Automation API", lambda: self.open_window("/api/docs")),
            MenuSeparator(),
            MenuAction("Open data folder", lambda: processes.open_folder(self.root)),
            MenuAction("Open log folder", lambda: processes.open_folder(self.root / "logs"))])]

    # Dialogs, used by DesktopFiles ----------------------------------------------------------
    def choose_folder(self):
        import webview
        return first(self.window.create_file_dialog(webview.FileDialog.FOLDER, directory=str(settings.Path.home())))

    def choose_destination(self, name):
        import webview
        downloads = settings.Path.home() / "Downloads"
        # Windows can hide the extension of the suggested name, and adds it again only for a file type.
        kind = re.search(r"\.(\w+)$", name)
        return first(self.window.create_file_dialog(
            webview.FileDialog.SAVE, directory=str(downloads if downloads.is_dir() else downloads.parent),
            save_filename=name, file_types=(f"{kind[1].upper()} (*.{kind[1]})", "All files (*.*)") if kind else ()))

    def open_window(self, path):
        import webview
        return webview.create_window(settings.NAME, self.guard.link(path), min_size=(600, 400), text_select=True,
                                     zoomable=True, **self.place(1000, 800))

    def open_browser(self, url):
        processes.open_browser(url)

    # Web browser instead of a window ----------------------------------------------------------
    def run_browser(self):
        self.in_browser = True
        self.guard.leave_window()
        processes.open_browser(self.guard.link())
        while True:
            if sys.platform == "win32":
                notice.show(IN_BROWSER + " Choose OK to quit RTsegmentator.")
            elif not notice.confirm(IN_BROWSER + " Choose Quit when you are done.", "Open Page"):
                self.show()
                continue
            reason = self.busy()
            if not reason or notice.confirm(reason + " Quit anyway?"):
                return 0


def first(selection):
    """pywebview returns a tuple of paths, a single path or None."""
    if not selection:
        return None
    return selection if isinstance(selection, str) else selection[0]


def has_web_view():
    """False when only a missing or outdated engine is available, such as Internet Explorer on Windows."""
    try:
        from webview.guilib import initialize
        return initialize().renderer != "mshtml"
    except Exception:
        logger.exception("No web view is available")
        return False


def screen_size(webview):
    try:
        return webview.screens[0].width, webview.screens[0].height
    except Exception:
        logger.exception("The screen size is unknown")
        return 1300, 930


def print_active():
    import webview
    window = webview.active_window()
    if window:
        window.evaluate_js("window.print()")
