"""Folder import, saving and links, behind /api/v1/desktop/.

The page never names a folder or a destination. It asks for a dialog, and only what the person
chose there is read or written. A dialog stays open for as long as the person likes, so each
request returns at once and the page polls the operation.
"""
import json
import logging
import os
import re
import secrets
import shutil
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from pathlib import Path
from urllib.parse import unquote, urlsplit

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from desktop.guard import own_path
from desktop.instance import local

logger = logging.getLogger(__name__)
MAX_TEXT_BYTES = 64 * 1024**2


class Problem(Exception):
    """A failure with a message for the person at the screen."""


class Save(BaseModel):
    path: str = Field(max_length=4096)
    name: str = Field("", max_length=255)


class Link(BaseModel):
    url: str = Field(max_length=16384)


class PageState(BaseModel):
    ready: bool = False
    errors: list[str] = Field(default_factory=list, max_length=50)


def file_name(name, fallback="download"):
    """A name that every file system accepts, without a folder."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    return name[:200] or fallback


def sent_name(headers):
    message = Message()
    message["Content-Disposition"] = headers.get("Content-Disposition") or "inline"
    return unquote(message.get_filename() or "")


def folder_files(folder):
    """Regular files below the folder, without hidden ones, as an upload of the folder would send them."""
    found = []
    for directory, folders, names in os.walk(folder, onerror=lambda error: logger.warning("%s", error)):
        folders[:] = sorted(name for name in folders if not name.startswith("."))
        for name in sorted(names):
            path = Path(directory, name)
            if not name.startswith(".") and path.is_file():
                found.append((path, path.stat().st_size))
    return found


def gigabytes(size):
    return f"{size / 1024**3:.1f} GB"


class DesktopFiles:
    def __init__(self, portal, guard, dialogs):
        self.portal, self.guard, self.dialogs = portal, guard, dialogs
        self.operations = {}
        self.page = {"ready": threading.Event(), "errors": []}
        self.router = APIRouter(prefix="/api/v1/desktop", tags=["desktop"])
        self.routes()

    def start(self, work, *arguments):
        """Run a dialog and what follows it in the background."""
        self.operations = {key: value for key, value in self.operations.items() if value["state"] == "running"}
        if any(True for _ in self.operations):
            raise HTTPException(409, "Finish the open dialog first.")
        identifier, state = secrets.token_hex(8), {"state": "running"}
        self.operations[identifier] = state

        def run():
            try:
                state.update(work(*arguments, state) or {}, state="done")
            except Problem as exc:
                state.update(state="failed", error=str(exc))
            except Exception as exc:
                logger.exception("Desktop operation failed")
                state.update(state="failed", error=f"This did not work ({type(exc).__name__}: {exc}). Try again.")
        threading.Thread(target=run, daemon=True).start()
        return {"id": identifier}

    def import_chosen_folder(self, state):
        folder = self.dialogs.choose_folder()
        return self.import_folder(Path(folder), state) if folder else {"cancelled": True}

    def import_folder(self, folder, state):
        """Copy a folder into an upload session, which the page then assesses like any other upload."""
        portal = self.portal
        files = folder_files(folder)
        total = sum(size for _, size in files)
        if not files:
            raise Problem("This folder has no files. Choose the folder that holds the DICOM files.")
        if total > portal.MAX_BYTES:
            raise Problem(f"This folder holds {gigabytes(total)}, more than the limit of "
                          f"{gigabytes(portal.MAX_BYTES)}. Choose the folder of one study.")
        if total > shutil.disk_usage(portal.BASE).free:
            raise Problem(f"There is not enough free disk space to copy {gigabytes(total)}. Free some space and try again.")
        state.update(copied=0, total=total)
        created = portal.create_upload_session()
        session = portal.BASE / created["session_id"]
        lock = threading.Lock()

        def copy(item):
            index, (path, size) = item
            shutil.copyfile(path, session / "files" / str(index))
            with lock:
                state["copied"] += size
            return {"name": path.name, "size": (session / "files" / str(index)).stat().st_size}

        try:
            with ThreadPoolExecutor(4) as pool:
                copies = list(pool.map(copy, enumerate(files)))
            with portal.upload_session(session.name) as (_, data):
                data["files"] = {str(index): {**item, "received": item["size"]} for index, item in enumerate(copies)}
                data["received_bytes"] = sum(item["size"] for item in copies)
                portal.save_session(session, data)
        except OSError as exc:
            shutil.rmtree(session, ignore_errors=True)
            raise Problem(f"The folder could not be copied: {exc.strerror or exc}"
                          f"{f' ({Path(exc.filename).name})' if exc.filename else ''}. Check the folder and try again.") from exc
        return {**created, "files": copies, "folder": folder.name}

    def fetch(self, path, timeout=600):
        request = urllib.request.Request(f"http://{self.guard.address}{path}", headers={
            "Host": self.guard.host, "Cookie": f"{self.guard.cookie}={self.guard.session}"})
        try:
            return local.open(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read())["detail"]
            except (ValueError, KeyError, TypeError):
                detail = f"HTTP {exc.code}"
            raise Problem(str(detail)) from exc

    def save_result(self, path, name, state):
        with self.fetch(path) as response:
            return self.save_stream(response, sent_name(response.headers) or name)

    def save_stream(self, stream, name):
        chosen = self.dialogs.choose_destination(file_name(name))
        if not chosen:
            return {"cancelled": True}
        target = Path(chosen)
        staged = target.with_name(f".{target.name}.{secrets.token_hex(4)}.part")
        try:
            with staged.open("xb") as handle:
                shutil.copyfileobj(stream, handle, 1024**2)
            os.replace(staged, target)
        except OSError as exc:
            staged.unlink(missing_ok=True)
            raise Problem(f"{target.name} could not be saved: {exc.strerror or exc}. "
                          "Close the file if it is open, or choose another folder.") from exc
        return {"name": target.name, "folder": target.parent.name}

    def open(self, url):
        """Own pages open in a window of the app, web pages in the default browser."""
        if url.startswith(self.guard.origin + "/"):
            url = url[len(self.guard.origin):]
        if own_path(url):
            self.dialogs.open_window(url)
            return
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname or re.search(r'[\s"<>\\^`{|}\x00-\x1f]', url):
            raise HTTPException(400, "Only web addresses can be opened.")
        self.dialogs.open_browser(url)

    def routes(self):
        @self.router.post("/folder", status_code=202)
        def choose_folder():
            return self.start(self.import_chosen_folder)

        @self.router.post("/save", status_code=202)
        def save(body: Save):
            if not own_path(body.path):
                raise HTTPException(400, "Only results of this portal can be saved.")
            return self.start(self.save_result, body.path, body.name)

        @self.router.post("/save-content", status_code=202)
        async def save_content(request: Request, name: str = ""):
            import io
            body = bytearray()
            async for chunk in request.stream():
                body += chunk
                if len(body) > MAX_TEXT_BYTES:
                    raise HTTPException(413, "This file is too large to save from the page.")
            return self.start(lambda state: self.save_stream(io.BytesIO(body), name))

        @self.router.get("/operations/{identifier}")
        def operation(identifier: str):
            if identifier not in self.operations:
                raise HTTPException(404, "Unknown operation")
            return JSONResponse(self.operations[identifier])

        @self.router.post("/open", status_code=204)
        def open_link(body: Link):
            self.open(body.url)

        @self.router.post("/page", status_code=204)
        def page_state(body: PageState):
            for error in body.errors:
                logger.error("Page error: %s", error[:2000])
            self.page["errors"].extend(body.errors)
            if body.ready:
                self.page["ready"].set()
