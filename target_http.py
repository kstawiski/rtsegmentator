"""HTTP request limits and privacy headers for guideline routes."""
import json
import logging

from fastapi import HTTPException, Request
from fastapi.routing import APIRoute
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as HTTPError
from starlette.formparsers import MultiPartException, MultiPartParser

from portal_targets import setting


class BuildForm(MultiPartParser):
    """Keep both parts in memory. Reject excess bytes before Starlette spools."""
    complete = False

    def on_headers_finished(self):
        super().on_headers_finished()
        name = self._current_part.field_name
        if name not in ("facts", "rtstruct") or any(key == name for key, _ in self.items):
            raise MultiPartException("invalid_rtstruct")
        self.remaining = self.limit if name == "rtstruct" else facts_limit()

    def on_part_data(self, data, start, end):
        self.remaining -= end - start
        if self.remaining < 0:
            raise MultiPartException("facts_too_large" if self._current_part.field_name == "facts" else "too_large")
        super().on_part_data(data, start, end)

    def on_end(self):
        self.complete = True


def content_type(request):
    return request.headers.get("content-type", "").split(";")[0].strip().lower()


async def build_body(request: Request):
    if content_type(request) != "multipart/form-data":
        return await clinical_facts(request), None
    parser = BuildForm(request.headers, request.stream(), max_files=2, max_fields=1)
    parser.max_part_size = facts_limit()
    parser.limit = upload_limit()
    # Starlette renamed max_file_size to spool_max_size.
    parser.max_file_size = parser.spool_max_size = max(parser.limit, facts_limit()) + 1
    try:
        form = await parser.parse()
    except (MultiPartException, ValueError) as exc:
        if getattr(exc, "message", "") == "facts_too_large":
            raise HTTPException(413, "Clinical facts too large") from None
        raise HTTPException(400, "too_large" if getattr(exc, "message", "") == "too_large"
                            else "invalid_rtstruct") from None
    try:
        if not parser.complete or "facts" not in form or isinstance(form.get("rtstruct"), str):
            raise HTTPException(400, "invalid_rtstruct")
        facts = form["facts"]
        return (decode_facts(facts if isinstance(facts, str) else await facts.read()),
                await form["rtstruct"].read() if "rtstruct" in form else None)
    finally:
        await form.close()


async def clinical_facts(request: Request):
    # A page of another site can send a form or plain text without the browser asking first, but not JSON.
    if content_type(request) != "application/json":
        raise HTTPException(415, "Send JSON.")
    limit = facts_limit()
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise HTTPException(413, "Clinical facts too large")
        body.extend(chunk)
    return decode_facts(body)


def facts_limit():
    return setting("TARGET_MAX_FACTS_BYTES", 262144)


def upload_limit():
    return setting("TARGET_MAX_RTSTRUCT_BYTES", 50 * 1024 * 1024)


def decode_facts(body):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError()
        return obj

    try:
        return json.loads(body, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        raise HTTPException(400, "Invalid clinical facts") from None


class PrivateRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def respond(request):
            try:
                response = await handle(request)
            except HTTPError as error:
                response = JSONResponse({"detail": error.detail}, error.status_code)
            except RequestValidationError:
                response = JSONResponse({"detail": "Invalid request"}, 422)
            except Exception:
                logging.getLogger(__name__).error("Target request failed")
                response = JSONResponse({"detail": "Target service error"}, 500)
            response.headers["Cache-Control"] = "private, no-store"
            return response

        return respond
