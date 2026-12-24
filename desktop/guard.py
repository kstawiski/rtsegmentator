"""Keep other web pages, programs and users of this computer away from the local server.

The window opens a one-time link, which sets a cookie. Every other request needs that cookie, the
expected Host and, when it changes something, the expected Origin.
"""
import hmac
import secrets
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs

START, SHOW = "/desktop/start", "/desktop/show"
TICKET_SECONDS = 120
REFUSED = b"This page works only in the RTsegmentator window. Open RTsegmentator again."


def own_path(path):
    """A path on this server. '//host' and '/\\host' would lead to another one."""
    return path.startswith("/") and path[1:2] not in ("/", "\\") and not any(c < " " for c in path)


class Guard:
    def __init__(self, app, port, *, page=None, on_show=None):
        self.app, self.page, self.on_show = app, page, on_show
        self.address = self.host = f"127.0.0.1:{port}"
        self.origin = f"http://{self.host}"
        self.cookie = f"rtsegmentator_{port}"
        self.session, self.show_key = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        self.tickets = {}

    def leave_window(self):
        """The page continues in the web browser, which sends cookies to every port of a host.

        A name of its own keeps the session away from the other local servers that the person opens. Browsers on
        Windows take every name under localhost for this computer. Safari does not.
        """
        self.page = None
        if sys.platform == "win32":
            self.host = f"rtsegmentator-{secrets.token_hex(8)}.localhost:{self.address.partition(':')[2]}"
            self.origin = f"http://{self.host}"

    def link(self, path="/"):
        """A link that opens `path` once, within two minutes."""
        now = time.monotonic()
        self.tickets = {key: value for key, value in self.tickets.items() if value[1] > now}
        ticket = secrets.token_urlsafe(32)
        self.tickets[ticket] = path, now + TICKET_SECONDS
        return f"{self.origin}{START}?ticket={ticket}"

    def signed_in(self, headers):
        for pair in headers.get("cookie", "").split(";"):
            name, _, value = pair.strip().partition("=")
            if name == self.cookie and hmac.compare_digest(value.encode(), self.session.encode()):
                return True
        return False

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.app(scope, receive, send)
        if scope["type"] != "http":
            return
        headers = {key.decode("latin-1").lower(): value.decode("latin-1") for key, value in scope["headers"]}
        path, method = scope["path"], scope["method"]
        if headers.get("host") != self.host and (path, headers.get("host")) != (SHOW, self.address):
            return await reply(send, 403, REFUSED)
        if path == START:
            ticket = parse_qs(scope["query_string"].decode("latin-1")).get("ticket", [""])[0]
            target, expires = self.tickets.pop(ticket, (None, 0))
            if target is None or expires < time.monotonic():
                return await reply(send, 403, REFUSED)
            return await reply(send, 303, b"", ("location", target),
                               ("set-cookie", f"{self.cookie}={self.session}; Path=/; HttpOnly; SameSite=Strict"))
        if path == SHOW and method == "POST":
            if not hmac.compare_digest(headers.get("x-rtsegmentator-key", "").encode(), self.show_key.encode()):
                return await reply(send, 403, REFUSED)
            if self.on_show:
                self.on_show()
            return await reply(send, 204, b"")
        # Another port of 127.0.0.1 counts as the same site, so its pages could send the cookie.
        if (not self.signed_in(headers) or headers.get("sec-fetch-site") in ("cross-site", "same-site")
                or method not in ("GET", "HEAD") and headers.get("origin") != self.origin):
            return await reply(send, 403, REFUSED)
        if path == "/" and method == "GET" and self.page:
            return await reply(send, 200, self.page(), content_type="text/html; charset=utf-8")
        await self.app(scope, receive, no_store(send) if not path.startswith("/static/") else send)


def no_store(send):
    """Images and results never enter the web view's disk cache."""
    async def wrapped(message):
        if message["type"] == "http.response.start":
            headers = [(key, value) for key, value in message["headers"] if key.lower() != b"cache-control"]
            message = {**message, "headers": [*headers, (b"cache-control", b"no-store")]}
        await send(message)
    return wrapped


async def reply(send, status, body, *headers, content_type="text/plain; charset=utf-8"):
    fields = [("content-type", content_type), ("content-length", str(len(body))), ("cache-control", "no-store"),
              ("referrer-policy", "same-origin"), *headers]
    await send({"type": "http.response.start", "status": status,
                "headers": [(key.encode("latin-1"), value.encode("latin-1")) for key, value in fields]})
    await send({"type": "http.response.body", "body": body})


def desktop_page(static):
    """The portal page with desktop.js ahead of its other scripts."""
    text = (Path(static) / "index.html").read_text(encoding="utf-8")
    page = text.replace("<head>", '<head>\n  <script src="/static/desktop.js" defer></script>', 1)
    if page == text:
        raise RuntimeError("index.html has no <head>")
    return page.encode()
