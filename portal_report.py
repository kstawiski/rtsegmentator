"""Report drafts from findings a person enters, and structure volumes to measure them with.

The configured language model writes the draft from exactly the submitted findings. The portal adds
nothing from the job, stores and logs neither findings nor drafts, and follows the patient-data
approval of portal_llm.
"""
from contextlib import suppress
import json
import os
from threading import Lock

from fastapi import APIRouter, Depends, HTTPException, Request, Response
import numpy as np

from clinical_llm.transport import parse
from clinical_llm.writing import draft_record, finding_sources
from rtstruct_geometry import SMALL_STRUCTURE_ML
from target_engine.contours import rasterize
from target_http import PrivateRoute
from viewer import contained

MAX_BYTES = 262144
VOLUMES_VERSION = 3  # Raise it when the measurement changes, so that stored volumes are measured again.


async def submitted(request: Request):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise HTTPException(415, "Send JSON.")
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_BYTES:
            raise HTTPException(413, "The findings are too long.")
    try:
        data = parse(bytes(body))
        finding_sources(data)
    except (ValueError, RecursionError) as exc:
        raise HTTPException(400, f"Invalid findings: {exc}") from None
    return data


def measure(series, index):
    """Volume of each model structure in mL, from its contours on the acquired slices."""
    if len(series.slices) < 2:
        return []
    sets, slices = index
    totals = {roi["key"]: 0 for s in sets if "build_id" not in s for roi in s["rois"]}
    thickness = np.gradient([s.position for s in series.slices])
    plane = np.zeros((series.info["columns"], series.info["rows"]), dtype=bool, order="F")
    for k, rois in slices.items():
        item = series.slices[k]
        pixel_ml = np.linalg.norm(np.cross(*item.basis)) * thickness[k] / 1000
        for roi in rois:
            if roi["key"] not in totals:
                continue
            plane[:] = False
            try:
                rasterize(plane, [np.asarray(p, dtype=float) for p in roi["paths"]], roi.get("xor", False),
                          (item.spacing[1], item.spacing[0]))
            except ValueError:  # A self-intersecting outline has no defined interior.
                del totals[roi["key"]]
                continue
            totals[roi["key"]] += float(np.count_nonzero(plane) * pixel_ml)
    return [dict(model=s["model"], name=roi["name"], volume_ml=round(volume, 1 if volume >= 1 else 3),
                 **({"small": True} if volume < SMALL_STRUCTURE_ML else {}))
            for s in sets for roi in s["rois"] if (volume := totals.get(roi["key"]))]


def with_doubts(result, job):
    """Mark the pairs that the check after the job found on exchanged sides. The stored volumes do not know them."""
    exchanged = {(model, name) for model, pairs in (job.get("exchanged_sides") or {}).items()
                 for pair in pairs for name in pair.values()}
    return {"structures": [s | ({"exchanged": True} if (s["model"], s["name"]) in exchanged else {})
                           for s in result["structures"]]}


def report_router(viewer, llm):
    router = APIRouter(prefix="/api/v1", tags=["automation"], route_class=PrivateRoute)
    measuring = Lock()

    @router.post("/llm/draft-report")
    def draft(data=Depends(submitted), synthetic: bool = False):
        client = llm.require_client(synthetic, "invented findings and tick “The findings are invented”")
        try:
            return draft_record(client, data)
        except ValueError as exc:
            raise HTTPException(502, str(exc)) from None

    @router.get("/jobs/{jid}/volumes")
    def volumes(jid: str, response: Response):
        root, job = viewer.resource(jid)
        if job.get("status") != "complete" or job.get("tool"):
            raise HTTPException(409, "Volumes require a completed segmentation job.")
        path = contained(root, root / "volumes.json")
        with measuring:
            # The model contours of a completed job do not change, so one measurement serves all requests.
            with suppress(OSError, ValueError):
                stored = json.loads(path.read_text())
                if stored.pop("version", None) == VOLUMES_VERSION:
                    return with_doubts(stored, job)
            _, _, key, series = viewer.job_series(jid)
            index = viewer.overlay_result(viewer.overlays(root, key, series))
            if index is None:
                return viewer.building(response)
            result = dict(structures=measure(series, index))
            with viewer.mutation_lock, suppress(OSError):
                before = root.stat()
                path.touch(mode=0o600)
                path.chmod(0o600)  # An earlier version left the file readable to others.
                path.write_text(json.dumps(dict(version=VOLUMES_VERSION, **result)))
                if "created" not in job:  # Retention then counts from the folder's own time.
                    os.utime(root, ns=(before.st_atime_ns, before.st_mtime_ns))
            return with_doubts(result, job)

    return router
