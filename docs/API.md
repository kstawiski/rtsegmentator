# Automation API

The versioned API is available under `/api/v1`; interactive OpenAPI documentation is at `/api/docs` and the schema at `/api/openapi.json`.

## Submit and follow a job

Submit one DICOM image series as repeated multipart `files` fields. Repeat `models` for each requested model:

```bash
curl -fsS -X POST http://localhost:8080/api/v1/jobs \
  -F 'models=total_v3' \
  -F 'files=@CT.1.dcm' \
  -F 'files=@CT.2.dcm'
```

`total_v3` is the whole-body CT model that the page preselects. A request for the earlier version `total` still runs `total`.

One request can carry at most 1000 files. Send a longer series as one ZIP archive or through a [resumable upload](#resumable-uploads).

The response contains the job `id`. Poll it and download the result after `status` becomes `complete`:

```bash
curl -fsS http://localhost:8080/api/v1/jobs/JOB_ID
curl -fLo rtstruct.zip http://localhost:8080/api/v1/jobs/JOB_ID/result
curl -fsS http://localhost:8080/api/v1/jobs/JOB_ID/manifest
```

Every segmentation result ZIP contains `rtsegmentator_manifest.json`, returned alone by the `manifest` route: the source series, each model's outcome and exact ROI names, the catalog's licence and limitation text where recorded, and the size and SHA-256 of every packaged file. See [result manifest](result-manifest.md). The route returns HTTP `409` until the job has results and `404` for packages without a manifest, such as the prostate SBRT crop tool. [`rtseg_client.py`](client.md) wraps these routes and verifies packages.

Other routes:

- `GET /api/v1/config` (alias `/api/config`) — public configuration, without credentials or storage paths. The response has exactly these fields: `{"retention_hours": 24, "max_upload_bytes": 8589934592, "worker_mode": "local", "remote_gpu_tasks": [], "version": "1.3.0", "report_task": "nv_reason_ct_report"}`. Retention and upload limits are integers reflecting the configured values; mode/version are strings and remote tasks are a sorted list of strings.
- `GET /api/v1/health` — portal mode, worker reachability, `catalog_built_at` (Unix timestamp of the last successful build, or `null`), `catalog_refreshing` (boolean), and `catalog_error` (`null` or a short failure summary). A refresh error makes health `degraded`; the last good catalog remains available. Errors clear after a successful refresh. The models endpoint returns HTTP `503` if the first build fails. `gpu_free_mb` and `gpu_total_mb` give GPU memory in MiB, or `null` if it is not known. They describe the one GPU that jobs use, on the SSH worker or in local mode on the portal host: the first one in `CUDA_VISIBLE_DEVICES`, otherwise GPU 0. In SSH mode the portal asks the worker at most every 20 seconds. If a check takes longer than 1.5 seconds, health returns the previous answer when that is less than 2 minutes old. After 8 seconds without a result, health reports the worker as not reachable.
- `GET /api/v1/models` — model catalog, modalities, outputs, availability, and curated `clinical_tags` for tumor-site discovery. Tags mean a model may be useful in that planning workflow; they do not imply tumor-segmentation capability or a clinical indication.
  Each task includes `structure_kind` (`fixed`, `variable`, `prompted`, `report`, or `unresolved`),
  `structure_names` (exact exported ROI names), and `structure_count` (an integer for `fixed`, null otherwise).
  `structure_source` and `structure_note` describe the label source and export semantics. `structures` remains
  the short human-readable output summary. Fixed names are listed in numeric label-index order after the writer's
  name normalization (ROI order inside an RTSTRUCT can differ); only structures present in a scan are written. Prompted outputs give the target ROI name;
  variable outputs describe their naming pattern in the note. Disabled tasks with unavailable exporter metadata
  are `unresolved`. A worker task missing from the generated catalog is disabled as `structure_metadata_unavailable`.
  The public contract is generated from exporter inputs in `catalog/structures.json`, without loading model weights.
  Regenerate it with `python scripts/build_structure_catalog.py --bundle-root MODEL_BUNDLE` using the worker's
  TotalSegmentator installation; add `--totalsegmentator-root PACKAGE_DIR` to select another metadata copy.
  Use `--check` for a nonzero exit and unified diff on drift. `--resolution-log PRIVATE_LOG.json` writes detailed
  provenance outside the public repository. This metadata check does not run models or establish clinical readiness.

- `GET /api/v1/jobs` — recent jobs.

## Viewer

The viewer reads the selected series on the portal host in every worker mode. It does not run a model.

| Route | Result |
| --- | --- |
| `GET /api/v1/jobs/{jid}/viewer` | Series geometry, window presets, all output RTSTRUCT ROI lists, and report availability. |
| `GET /api/v1/jobs/{jid}/viewer/slices/{index}.png` | An 8-bit grayscale PNG in the stored DICOM pixel grid. |
| `GET /api/v1/jobs/{jid}/viewer/contours/{index}` | ROI paths in that PNG's pixel coordinates. |
| `GET /api/v1/uploads/{uid}/series/{series_key}/viewer` | The same metadata envelope, with empty `structure_sets` and `report: false`. |
| `GET /api/v1/uploads/{uid}/series/{series_key}/viewer/slices/{index}.png` | An image from an assessed upload, before job submission. |
| `DELETE /api/v1/jobs/{jid}` | Deletes a terminal job, its images, output and logs; returns `{"id":"JOB_ID","deleted":true}`. |

Use the exact `series_key` returned by upload assessment (`SeriesInstanceUID|Modality`) and URL-encode it as one path segment. Upload viewing expires when the selected files move into a job or upload retention expires. Job IDs accept only letters, digits and hyphens; upload/session IDs cannot be used as job IDs. Identifiers are not filesystem paths or authorization credentials.

Example job metadata (illustrative values):

```json
{
  "series": {
    "modality": "CT", "rows": 512, "columns": 512, "slices": 96,
    "pixel_spacing": [0.8, 0.8], "slice_spacing": 2.0, "orientation": "axial",
    "plane": "axial", "column_direction": [1, 0, 0], "row_direction": [0, 1, 0],
    "window_presets": [
      {"id": "soft-tissue", "label": "Soft tissue", "center": 40, "width": 400},
      {"id": "lung", "label": "Lung", "center": -600, "width": 1500},
      {"id": "bone", "label": "Bone", "center": 400, "width": 1800},
      {"id": "brain", "label": "Brain", "center": 40, "width": 80}
    ],
    "default_window": "soft-tissue"
  },
  "structure_sets": [{
    "model": "total", "label": "Structures",
    "rois": [{"key": "a2b3c4d5e6f78901:1", "number": 1, "name": "Example ROI",
              "color": "#112233", "slices": [10, 11, 12]}]
  }],
  "report": false
}
```

`pixel_spacing` is `[row, column]` in mm. `slice_spacing` is the median distance between acquired planes (the spacing/thickness tag for a single image); it does not imply a regular stack. Missing slices are not inserted or interpolated. `orientation` is `axial`, `coronal` or `sagittal` when the normal is within 1 degree of that patient axis, otherwise `oblique`. `plane` repeats this derived plane label; the existing `orientation` field remains available. `column_direction` is the first `ImageOrientationPatient` triplet (increasing stored column/x); `row_direction` is the second triplet (increasing stored row/y). Both use DICOM patient LPS coordinates: positive x is left, positive y posterior, positive z head. These fields are identical in the job and upload viewer metadata.

PNG pixels and contour coordinates remain in the stored grid. The UI enables **Standard orientation** by default. For signed patient-axis permutations (each cosine component within `1e-4` of 0 or ±1), it flips/transposes the display: axial A at top/R at left; coronal H at top/R at left; sagittal H at top/A at left. Oblique edges, including rotation within an axial plane, stay as stored. Disabling the option restores stored order. Image, contours, clipping and inverse cursor mapping use one affine; the prompt-placement preview uses it for point/box overlays and clicks, while JSON coordinates retain stored column/row/slice indices; pan and anchored zoom use that same mapping. There is no physical-aspect correction or resampling. Four edge markers show patient R/L, A/P and H/F after the display transform; an oblique edge adds its second strongest direction when its normalized component is at least 0.3 (at most two letters).

All image routes accept either `?window=lung` (or another returned preset ID), or `?center=40&width=400`. Omission selects `default_window`. A valid first DICOM window takes precedence and appears as `dicom`. CT without that window defaults to soft tissue. MR/PT without a DICOM window use `auto`, computed once from the middle slice's 1st and 99th intensity percentiles. The selected window is applied after rescale slope/intercept, using DICOM LINEAR windowing; MONOCHROME1 is inverted. Width must be finite and at least 1; center must be finite. Do not combine a preset with numeric window parameters. PNG headers include `X-Slice-Index`, `X-Slice-Count`, `X-Columns` and `X-Rows`. Viewer JSON and images use `Cache-Control: no-store`.

Example contour response:

```json
{"index":10,"rois":[{"key":"a2b3c4d5e6f78901:1","paths":[[[27.0,3.0],[30.0,3.0],[30.0,15.0],[40.0,15.0],[40.0,18.0],[27.0,18.0]]]}]}
```

Coordinates are floats: `x = column`, `y = row`; `(0,0)` is the centre of the top-left stored pixel. Indices are zero based. Each path is a closed polygon; close its last point to its first when drawing. Use an even-odd fill rule for multiple paths belonging to one ROI, including `CLOSEDPLANAR_XOR`. `xor` is present and true if the ROI has a `CLOSEDPLANAR_XOR` contour on the slice. `key` identifies output-relative RTSTRUCT path plus ROI number, so repeated numbers/names from different models remain distinct. `model` is the filename stem with `_RTSTRUCT` removed; `label` is `StructureSetLabel` or that model name. Colours use `ROIDisplayColor`, with a fixed palette when absent or invalid. RTSTRUCT discovery includes nested DICOM output files but no hidden folders. ROIs with no matching source planes have `slices: []`; they are not overlaid on a different series. Unsupported non-closed contours return 422. Report-only and empty-prediction jobs have no structure sets. `report` means the completed job's JSON report is available through the existing report routes, including a report that records `not_generated`; it does not assert a successful diagnostic report.

Geometry and prompt contract:

- Sort slices by `dot(IPP, cross(IOP[0:3], IOP[3:6]))`, increasing along the slice normal. Do not sort by raw patient z, filename or `InstanceNumber`.
- Match a contour's `ContourImageSequence` SOP Instance UID first. A foreign UID never falls back to distance. Without image references, select the nearest acquired plane within half the smallest acquired spacing (capped by `SpacingBetweenSlices`, if present). Equidistant planes are ambiguous and omitted. This prevents a large gap from widening the matching tolerance. Conflicting references, off-plane referenced contours and nonplanar contours return 422.
- For patient point `P`, slice origin `IPP`, first IOP triplet `C`, second IOP triplet `R`, and DICOM spacing `[dr, dc]`, compute `x = dot(P - IPP, C) / dc` and `y = dot(P - IPP, R) / dr`. The portal also corrects direction cosines that are slightly off unit length or a right angle, and moves a vertex within 0.0087 mm of a pixel centre onto it. Each slice supplies its own origin. A different Frame of Reference is not treated as registration.
- The existing `/api/uploads/{uid}/preview?series_key=...&index=...` now shares this order and rendering. It retains its index-clamping behaviour and dimension headers. Its former raw-z ordering and per-image percentile window fallback have changed. New image routes reject out-of-range indices. Existing prompted runners receive `[column,row,slice]` on the selected series through `dicom_series_to_nifti.py` (GDCM/SimpleITK) and preserve those array indices. Prompts saved against the old preview can refer to a different slice in flipped/non-axial series; recreate those prompts. An irregular stack retains acquired slice indices, although NIfTI conversion represents its slice spacing with an average.

Missing, expired or already deleted data return 404, including completed jobs from before input retention was introduced. Unsupported/malformed geometry, multiframe images, colour images, decoding failures and invalid windows return 422. Compressed transfer syntaxes require an appropriate installed pydicom decoder. The selected series must have consistent dimensions, in-plane spacing, orientation and Frame of Reference, with distinct slice planes and SOP Instance UIDs. No resampling is performed. The separate prostate crop tool still has its own output package and input cleanup; it does not retain a selected viewer series.

Deletion returns 409 for queued, transferring, processing, retrieving or unknown/nonterminal states. SSH jobs, routed SSH tasks and worker-orchestrated Colab jobs use the existing remote cleanup helper before local removal. Remote failure returns 502 and keeps local data for a deletion retry. Delete and retry requests share a process-local lock; this does not add distributed job coordination. Retention still uses the existing cleanup schedule. Deletion cannot stop a running job; [cancel](#cancel-and-retry) it first.

Series headers and mapped overlays use bounded in-process caches. File paths, modification times, sizes and inode changes invalidate cached entries; RTSTRUCT parsing is reused across metadata and contour requests. PNG requests decode one slice. Cache eviction, deletion and application restart can require rebuilding an index.

HTTP `202` means accepted. HTTP `409` from the result endpoint means the job has no results yet. Validation failures use `400`/`422`.

## Security

The service handles medical data and does not implement user identity or tenant isolation. Do not expose it directly to the public internet. Put it behind authenticated TLS termination, restrict request size and network access, and use a separate data volume with an appropriate retention policy. Job identifiers are not authorization credentials.

## Resumable uploads

1. `POST /api/v1/upload-sessions` returns `session_id`, `max_request_bytes` (33554432), `max_total_bytes` and, since version 1.3, `max_batch_files` (100).
2. `PUT /api/v1/upload-sessions/{session_id}/files/{file_index}?name=CT.dcm&offset=0&size=TOTAL_BYTES` sends raw bytes. Use a stable numeric file index, original total size and basename. Continue at the returned `received` offset. A `409` response with `expected_offset` indicates where to resume.
    Send small files together, because a network drive needs almost the same time for each request whatever its size. `PUT /api/v1/upload-sessions/{session_id}/files` takes up to `max_batch_files` complete files. The body is one line of JSON that lists them, a line feed, and then their bytes in the same order without anything between them:

    ```
    [{"index": 0, "name": "CT1.dcm", "size": 527416}, {"index": 1, "name": "CT2.dcm", "size": 527416}]
    ```

    The request is stored as a whole or not at all, and sending it again is safe. Both kinds of request can be used in one session.
3. `POST /api/v1/upload-sessions/{session_id}/assess` starts assessment; poll `GET /api/v1/upload-sessions/{session_id}` for `ready` or `failed`. A ready result contains the assessed `upload_id` and series list.
4. `POST /api/v1/uploads/{upload_id}/jobs` selects repeated `series_keys` and `models`, optional `prompt_json` and optional `postprocess`. This route supplies paired-series/prompt contracts and creates one job per series. The single-series legacy `/api/uploads/{upload_id}/start` remains available.

For one unambiguous series without prompts or pairing, `/api/v1/upload-sessions/{session_id}/jobs` accepts repeated `models`. It has a four-second catalog wait and can return `503` while the catalog warms. Use assessed uploads for paired/prompted tasks; the direct and session-job routes return HTTP `400` for them because they do not supply those inputs. All creation routes check the catalog's prompt and paired-input contract. Assessed submission requires a JSON object in `prompt_json` with the task's required points, box and/or text. Coordinates must be finite numbers within the selected series. Paired CT requires present, matching Study and Frame of Reference identifiers. Request chunks over 32 MiB return `413`; stalled bodies return `408`; a busy session lock returns `429`. Finalization is idempotent for the same operation/options.

## Prostate SBRT crop

`POST /api/v1/tools/prostate-sbrt-crop` accepts repeated multipart `files`, `margin_mm` (default 150) and `keep_uids` (default false). Upload axial CT with matching RTSTRUCTs, at most 1000 files or a ZIP archive. It returns a job ID and runs on CPU.

For resumable upload, use `POST /api/v1/upload-sessions/{session_id}/prostate-sbrt-crop` with the same crop options after all files arrive. Poll the job and download its result normally. The ZIP contains cropped CT, matching RTSTRUCTs and `crop_report.txt`.

Segmentation jobs can request `postprocess=prostate_sbrt_crop` only with local `total_v3` or `total` inference. A job with both models uses the prostate of `total_v3`. This retains the full RTSTRUCT and adds a crop package or a note that says why there is none: no prostate contours, or a CT tilted by more than 1 degree.

## Cancel and retry

`POST /api/v1/jobs/{id}/cancel` stops a queued or running segmentation job. It takes no body and returns HTTP `202` with `{"id": "JOB_ID", "status": "cancelled"}`, or `"status": "cancelling"` while a running model still stops. Poll the job until `status` is `cancelled`. Cancelling a cancelled job again changes nothing.

HTTP `409` with a reason in `detail` means that the job cannot be cancelled:

- it has already ended
- its images are still being prepared (`staging`), so try again in a few seconds
- it is a prostate SBRT crop, which ends on its own
- it is running under `WORKER_MODE=colab` or `auto`, where only queued jobs can be cancelled

`cancelled` is a final status. Neither the watchdog nor a restart resumes the job. The unfinished result of the running model is discarded. If other models finished before, `partial_results` is true, and the result, manifest and viewer routes serve what they produced. The same applies to a `failed` job in which other models finished before the error, but not under `WORKER_MODE=colab`, where a failed job has no results. The [manifest](result-manifest.md) marks the models that did not finish. Report and target routes need a complete job.

`POST /api/v1/jobs/{id}/retry` queues a failed or cancelled job again with its retained input. Retention and cleanup can remove those inputs. A server runs every model again, except that a job with the CT report model keeps its finished contours. The desktop app keeps every model that finished.

## MRI sequence roles

Models declaring `input_roles` and `reference_role` use one job per selected primary
series. The primary supplies the reference role, usually axial T2W. Other selected
models without roles continue to use that primary alone. Use assessed uploads for
these models; direct single-series submission rejects them.

The batch endpoint accepts an optional `roles` form field containing a JSON object
keyed by primary `series_key`. Its values map companion role names to a series key
or selector object. For example (illustrative keys):

```json
{
  "T2_SERIES_KEY": {
    "adc": "ADC_SERIES_KEY",
    "hbv": {"series_key": "DWI_SERIES_KEY", "b_value": 1400}
  }
}
```

```bash
curl -fsS -X POST http://localhost:8080/api/v1/uploads/UPLOAD_ID/jobs \
  -F 'series_keys=T2_SERIES_KEY' -F 'models=MODEL_WITH_INPUT_ROLES' \
  -F 'roles={"T2_SERIES_KEY":{"adc":"ADC_SERIES_KEY","hbv":{"series_key":"DWI_SERIES_KEY","b_value":1400}}}'
```

All roles must have the declared modality and share a present StudyInstanceUID with
the primary. Each role uses a different series. FrameOfReferenceUID may differ;
the review UI warns about this and `input_roles` records both identifiers and
`frame_of_reference_differs`. These checks do not establish inter-sequence alignment.
Unknown primary/companion keys, undeclared roles, wrong modality/study or invalid
b-value selectors return HTTP 400 before any job is created.

An omitted role uses a suggestion only when the highest rank is unique. Automatic
ADC selection requires ADC evidence in ImageType. ADC/apparent-diffusion description
or protocol matches remain candidates but require an explicit choice.
An explicit ADC choice can select another same-study MR series. HBV candidates
require a documented b-value of at least 800 s/mm²; the highest b-value ranks first.
Each `input_roles` record includes `selection_method`: `image_type` for automatic
ADC, `b_value` for automatic HBV, or `user` for explicit choices and the selected
reference. The UI submits only choices the user changed; displaying a suggestion
does not convert it to a user choice.
A `null` role explicitly leaves that role unselected. Missing or tied required
roles skip only models requiring them, with reasons in `jobs[].skipped_models`
and `job.json`. If a primary has no runnable models, the whole batch returns 400
and retains the upload. The review page shows each skipped model before submission.

MR assessment exposes `image_type`, `is_adc`, `protocol_name`, acquisition time/date-time,
Study/Frame identifiers, orientation, spacing, dimensions, `instances`, `b_values`,
`b_value_sources`, `hbv_options` and `hbv_unavailable_reason`. Dimensions are
`[columns, rows, frames]`; an HBV option reports only the selected volume's frames.
Each instance records its SOP UID and per-frame diffusion values/geometry. Public
assessment omits source filenames. `b_value_source` is `(0018,9087)`, or
`(0019,100C); creator (0019,0010)=SIEMENS MR HEADER` for the private B_value of a
single-frame Siemens image without the standard tag. No other private tag is read, and
no b-value is inferred from a description. `b_value_path` distinguishes top-level,
shared and per-frame functional groups.
If any instance/frame lacks a b-value, the series cannot supply HBV.
Enhanced MR containing several b-values inside one instance is assessed but cannot
be selected as HBV: frame extraction is not implemented. Separate single-b Enhanced
MR instances are supported. Known repeated slice positions and inconsistent volume
geometry are rejected; no frame rewriting, resampling or ADC intensity conversion
occurs during staging.
Any rejected or unreadable instance makes its series unavailable for every role,
including the reference. `assessment_errors` and `unavailable_reason` explain the
block. An unreadable DICOM whose series cannot be recovered blocks MR selection
for that upload. Sources are reassessed before manifest creation and staged MRI
is reassessed before queueing.

A model needs one image for each slice position. A series with several phases, echoes
or b-values, with mixed orientations, image sizes or studies, or with enhanced multi-frame images
gets a `volume_problem` that names the cause, and no job can use it as its main series.
The same applies to a series without the values that contours need: image position,
image orientation, pixel spacing, SOP Class UID, Study Instance UID, Frame of Reference UID,
and the slice thickness if the series has only one image.
Study date, study time, study ID and patient data may be missing. They stay empty in the RTSTRUCT.
A CT or PET series then also gets `unavailable_reason`. An MR series does not, because
it can still supply the high-b-value images for another series. An image that was
uploaded twice is used once and counted in `ignored`. RTSTRUCT, dose and text files are
left out of the job.

A series whose slices are not evenly spaced gets a `spacing_warning`. It names the
images beside a gap, or the images with another slice distance, and counts them from 1
as the viewer does. An entry of `hbv_options` has its own `spacing_warning`. Deviations
up to 0.2 mm are ignored. The models read one slice distance for the whole scan, the
mean, so structures there can be wrong. The job still starts. Its `input_notes` repeat
the warning, also for a paired CT or another input series, and so do the job status,
`CONVERSION_NOTES.txt` and the `notes` of the result manifest.

Jobs store the reference in `input/`, companions in `input_<role>/`, and the chosen
series and b-value/source in `input_roles`. For mixed-b series, only whole instances
matching the selected b-value are copied to `input_hbv/`. Shared companions are
copied before primary files are moved. `input_manifest` covers every role directory;
`input_identity` binds that manifest to the role selections. Partial directories or
changed selectors prevent dispatch, recovery and retry. Retry keeps the original
choices. SSH transport carries the role directories and job record, including for
single-series jobs. Result packages retain declared prostate lesion/provenance JSON
and spatial maps on positive and empty results. `MAX_RESULT_BYTES` bounds total
uncompressed result files (default 8 GiB). Companions are removed after
successful result packaging; reference images remain for the existing viewer until
deletion or retention expiry.

Multi-sequence jobs support local and SSH execution. Colab execution/fallback is
blocked for these jobs because the separate Colab runners retain a single-series
transport contract. Existing single-series Colab jobs are unchanged.

## CT draft reports

Select `nv_reason_ct_report` alone or with segmentation tasks. It runs last and produces a research AI draft requiring radiologist review. The catalog identifies `output: "report"`, license and limitations. Availability requires the report acceptance marker on the task's execution worker; segmentation orientation gates remain separate.

- `GET /api/v1/jobs/{jid}/report` returns JSON.
- `GET /api/v1/jobs/{jid}/report/html` and `GET /jobs/{jid}/report` return self-contained HTML.
- The existing result route returns a ZIP with `report/nv_reason_ct_report.{json,md,html}` and any RTSTRUCTs. Report-only jobs have no RTSTRUCT.

Job metadata includes `report_status` (`pending`, `running`, `generated`, `not_generated`, `failed`, `cancelled`) and `report_reason`. Expected input/resource refusals produce a downloadable `not_generated` report. Worker crashes fail the job but retain completed contours for retry. Failed SSH retrieval retains the remote copy. Report routes return HTTP 409 until the job completes.

Inspection adds `cbct` and `cbct_reason` to each series. Single-series MR, PET and detected CBCT submissions with a report model are rejected with HTTP 400 through direct/legacy assessed routes. Batch submission applies the report only to non-CBCT CT series and rejects models applying to no selected series. Resumable direct-job submissions are accepted asynchronously; incompatible inputs then fail during staging before inference. HU and coverage refusals are recorded in the report.

JSON includes revision/hashes, package versions, geometry/HU checks, coverage mode and volumes, region decisions, raw output, filtered statements, unchecked headings, flags, crop QC/thumbnails, timings and peak model VRAM. DICOM demographic/identifier fields are excluded. ROI names and approximate contour volumes remain medical data.

When remote tasks are configured, health adds `remote_gpu_tasks`, `remote_worker` and `remote_worker_reachable`; failed reachability makes overall health `degraded` without changing local worker reachability. Routed catalog entries expose `execution_backend: "ssh"`. Unreachable remote preflight disables those tasks with `remote_worker_unreachable_or_preflight_failed`; missing task results use `remote_preflight_missing`. Catalog caching and refresh rules remain the same.


## Report draft from findings

The configured language model writes a draft from findings that a person supplies. It receives no images.
See [Report draft](language-model-layer.md#report-draft) for the findings document and its checks.

| Route under `/api/v1` | Result |
| --- | --- |
| `GET /llm/status` | `configured`, `model` and `patient_data_approved` |
| `POST /llm/draft-report` | Checked sentences of a draft. The body is a `schemas/report-findings-1.0.schema.json` document. |
| `GET /jobs/{jid}/volumes` | Volumes of the model structures of a completed job |

```bash
api=http://localhost:8080/api/v1
curl -fsS -H 'Content-Type: application/json' --data-binary @findings.json \
  "$api/llm/draft-report?synthetic=true"
curl -fsS "$api/jobs/$JOB/volumes"
```

`synthetic=true` declares invented findings. Without it, the route returns 403 unless the administrator approved
the endpoint for patient data. It returns 409 when no model is configured, 400 for an invalid document, 413 above
256 KiB, 415 for another content type and 502 with a reason when the model call fails or the input exceeds the
character limit on the Admin page. The portal sends only the document and stores or logs neither it nor the draft.

```json
{
  "model": "example-model",
  "template_version": "report-2.0",
  "limits": "The checks compare citations, numbers, units, …",
  "sections": {
    "technique": [{"text": "Axial CT.", "ids": ["examination"]}],
    "findings": [{"text": "Left focus measures 15 mm.", "ids": ["focus"]}],
    "impression": []
  },
  "rejected": [{"section": "impression", "text": "Focus of 9 mm.", "reason": "unsupported measurement"}],
  "unused": ["other"]
}
```

A kept sentence of the findings or the impression can also have `not_in_findings`, the list of its words
that the cited findings do not contain. A kept sentence of the technique can have `not_in_examination`, the words
that the examination does not contain.

`ids` name the supplied items behind each sentence. `unused` lists findings that no kept sentence cites.

The volume route returns `{"structures":[{"model":"total","name":"liver","volume_ml":1512.4}]}`. A structure under
0.05 mL also has `"small":true`. It can be false or real, so check it on the images. A structure in `exchanged_sides`
of the job has `"exchanged":true`. Do not use its volume.
Each volume counts the voxels inside or on the contour, as the target engine does, and uses the acquired slice
positions. Built guideline targets, structures without a contour on the series, structures with a self-intersecting
contour and single-slice series are left out.
The first request can return HTTP 202 with `Retry-After: 1` while the viewer indexes the contours. The result is then
kept with the job until the job is deleted. Unfinished jobs and tool jobs return 409.

## Several series from one assessed upload

After assessment, submit repeated `series_keys` and `models` form fields to
`POST /api/v1/uploads/{uid}/jobs`. Optional fields are `prompt_json` and `postprocess`.
Models form one selection: each job receives the subset supporting its series modality.
For example, select `total_v3`, `nv_segment_ctmr_ct_body`, `total_mr` and
`nv_segment_ctmr_mri_body` for a CT/MR upload. The report model runs only on non-CBCT CT.
PET models requiring CT use a copy of a series with matching, present Study and Frame of
Reference identifiers. The matching CT can also be selected for its own job.

The response is HTTP 202:

```json
{"batch_id":"batch-example","ids":["JOB_CT","JOB_MR"],"jobs":[
  {"id":"JOB_CT","series_key":"CT_KEY","models":["total_v3","nv_segment_ctmr_ct_body"]},
  {"id":"JOB_MR","series_key":"MR_KEY","models":["total_mr","nv_segment_ctmr_mri_body"]}
]}
```

All selection validation precedes job creation. HTTP 400 identifies duplicate/unknown
series keys, unavailable models, models applying to no selected series, a series with
nothing to run, missing paired CT, or invalid prompts/postprocessing. Interactive models
require exactly one selected series because prompt coordinates refer to that series.
`postprocess=prostate_sbrt_crop` applies only to jobs supporting local `total_v3` or `total` inference;
requesting it when no job qualifies returns 400. A rejected selection leaves the staged
upload available for correction. Successful submission moves the selected series into
separate jobs and removes the staged upload, including unselected series.

`GET /api/v1/jobs` and `GET /api/v1/jobs/{id}` expose `batch_id`, `batch_index` (one based),
`batch_size`, and `series` with `key`, `series_uid`, `modality`, `description`, `slices`,
`rows`, `columns`, `study_date`, and `cbct`. `report_status` is `pending` only in jobs
including the report model; it is null in the others. Older jobs can lack the new fields.
The recent-jobs list groups batches newest first and keeps each batch in series order. Its
100-job limit includes the whole last batch so sibling links remain available.
Use `GET /api/v1/jobs?batch_id=BATCH_ID` to retrieve an older batch for sibling navigation.
Jobs execute sequentially in FIFO acceptance order; each submission or manual retry
receives a new `queue_sequence`. A manual retry joins behind jobs already waiting.
A batch reserves consecutive queue positions in the submitted series order.
Waiting `detail` reports the number of earlier
jobs and updates as jobs finish: "Next in queue", "Queued behind 1 earlier job", or
"Queued behind N earlier jobs". Restart and watchdog recovery re-enter this dispatcher
in original creation order among waiting jobs without reordering existing reservations.
FIFO reservations and jobs awaiting input staging are live to the watchdog.
A task stall retry keeps the running job’s queue position.

The legacy `POST /api/uploads/{uid}/start` accepts one `series_key` with its existing
strict model/series validation and still returns HTTP 200 with `{"id":"JOB_ID"}`.
It uses the shared creation code and records batch fields with `batch_size=1`.
Direct and resumable single-series segmentation submissions also record size-one batches;
resumable submissions fill the series metadata after staging and before inference.
Input preparation uses a non-runnable `staging` status. New jobs record expected input
file names and sizes in `input_manifest`, including PET CT companions. Only complete
inputs become `queued`; interrupted assessed batches are restored to their upload when
safe, and their job records fail with an explicit preparation error. Incomplete retained
input cannot be retried; submit the upload again.
Jobs created by this version always carry an `input_manifest` key (null until staging completes), so a failed
or interrupted staging can never be retried or recovered from a partial input. Jobs created before input manifests
existed (no `input_manifest` key and no staging marker) were recorded only after their series was in place; they
keep the earlier rule: retry and recovery accept a nonempty input that holds one image series (and the recorded
slice count, when present).

## Job activity and task logs

`GET /api/v1/jobs/{id}` includes these optional progress fields in `job.json`:

| Field | Meaning |
| --- | --- |
| `current_task` | Model/task identifier currently being executed. |
| `stage`, `stage_key` | Human-readable stage and stable stage identifier. |
| `stage_done`, `stage_total` | Completed and total items in the current stage, or null when unknown. |
| `stage_started` | Unix timestamp when this stage began. |
| `task_started` | Unix timestamp when the current task attempt began. |
| `last_activity` | Unix timestamp of the latest observed log growth/progress. |
| `last_cpu_activity` | Unix timestamp of the latest observed increase in local process-tree CPU ticks; initialized at attempt start. |
| `task_remote` | True for an SSH-monitored task; activity is based on log growth. |
| `task_timings` | Object keyed by task with `started`, `attempt_started`, `attempts`, `status` (`running`, `done`, `failed`), and, after completion, `finished` and `duration` in seconds. Duration includes retries. |
| `completed_models` | Successfully completed tasks; retained outputs can be reused during recovery. |
| `stall_threshold`, `stall_warning` | Configured inactivity interval in seconds and warning state before recovery. |
| `stall_events` | Event array with `task`, human-readable `stage`, Unix `time` and `action` (`retry`, `failed`, `orphan_recovery`). |
| `task_pid`, `task_pid_started` | Internal local runner/SSH-client process identity for liveness checks; cleared after the attempt. |
| `recovery_count`, `interrupted_status` | Existing interrupted-job recovery count and prior state. |
| `cancel_requested`, `cancel_reason` | Unix time of the request to cancel, and why the app itself cancelled the job. The job is still stopping while `status` is not `cancelled`. |
| `partial_results` | True when a cancelled or failed job has downloadable results. |
| `small_structures` | Object keyed by task that lists written structures under 0.05 mL with `name`, `volume_ml` and `at_scan_end` (on the first or last slice). The viewer route repeats the last two as `small` of the structure. |
| `exchanged_sides` | Object keyed by task that lists pairs of written structures whose `left` one lies further to the patient's right than its `right` one. The viewer route marks both with `exchanged`. |
| `execution_backend` | Where the current model runs. In the desktop app `local`, `server` or `colab`. |
| `task_backends` | Desktop app only. Object that gives `local`, `server` or `colab` for each finished task. |
| `empty_models` | Desktop app only. Finished tasks that found no structures. |
| `compute_note` | Desktop app only. Why the job moved from this computer to another place, or an empty string. |

`detail` remains available and names the actual task, stage and structure count when known. `updated` records metadata writes, including monitor polls; use the activity fields for liveness. Older jobs can lack these fields.

`GET /api/v1/jobs/{id}/log?task=total&lines=40` returns `{"task":"total","lines":["..."]}`. Omitting `task` selects `current_task`. Only a task in the job's `models` list is accepted. Invalid job/task identifiers, unknown jobs/tasks and symlinked task logs return 404. A task without a log returns an empty `lines` array. `lines` is clamped to 1–200 and the file read is capped at 256 KiB; the response can contain fewer lines. ANSI escape sequences are removed and carriage-return progress updates collapse to their latest rendition. The endpoint reads the log only and accepts no file paths.

`RTSEG_STALL_SECONDS` (default 1200) and `RTSEG_STALL_RETRIES` (default 1) configure automatic task recovery. A monitor publishes a warning for one polling interval before stopping a stalled task. A silent local task with increasing process-tree CPU time remains active. SSH monitoring currently relies on log growth. See [Operations](OPERATIONS.md#task-progress-and-stall-recovery) for retry and orphan-watchdog behavior.

## Desktop app

The desktop app runs the same portal with `WORKER_MODE=desktop`. Each job runs on this computer, on the user's compute server or in the user's own Google Colab account. The page `/#compute` and the routes below exist only in this mode. They answer requests from the app's own pages and from programs on the computer. A request that a browser sends from another site gets HTTP `403`.

| Route | Result |
| --- | --- |
| `GET /api/v1/compute` | The state described below. |
| `PUT /api/v1/compute` | Changes `backend` (`auto`, `local`, `server` or `colab`), `gpu` (`T4`, `L4` or `A100`) or both. |
| `POST /api/v1/compute/runtime` | Starts the setup or update of the local models. The optional field `device` is `gpu`, `mps` or `cpu`. |
| `POST /api/v1/compute/runtime/cancel` | Stops the setup. |
| `DELETE /api/v1/compute/runtime` | Removes the local models. |
| `PUT /api/v1/compute/server` | `{"url": "https://gpu.example.org", "key": "..."}` asks this compute server for its state and saves the address and the access key if it answers. |
| `DELETE /api/v1/compute/server` | Disconnects the compute server and deletes the saved address and key. |
| `POST /api/v1/compute/colab/consent` | `{"accepted": true, "version": 1}` accepts the conditions with this version. `{"accepted": false}` withdraws the consent and stops a job that is running on Google Colab. |
| `POST /api/v1/compute/colab/sign-in` | Returns `{"url": "..."}`, the page of Google that shows a sign-in code. |
| `POST /api/v1/compute/colab/sign-in/complete` | `{"code": "..."}` finishes the sign-in. |
| `POST /api/v1/compute/colab/sign-out` | Disconnects the Google account. |
| `GET /api/v1/compute/colab/usage` | Asks Google for the compute units. Returns `{"usage": {"balance": 87.4}}`, possibly with more fields, or `{"usage": null}`. |

Every changing route except `sign-in` returns the new state. HTTP `409` means that a job is using this place or that a setup is already running. A wrong address or access key and an error of Google Colab return HTTP `400`. HTTP `502` means that the compute server or Google could not be reached.

The state has these fields:

| Field | Meaning |
| --- | --- |
| `hardware` | Graphics card, memory, free disk space, and `capable` with a `reason`. |
| `runtime` | Local models. `state` is `absent`, `installing`, `ready`, `failed` or `outdated`, with `detail`, `progress` in percent, `size_bytes` and `error`. |
| `server` | Compute server: `connected`, `url`, `version`, `gpu` with `name` and `memory_mb`, `queue` with `running` and `waiting`, `encrypted`, `problem`, a sentence that says why it takes no jobs now, and `guide`, the address of the instructions. `checking` is true until the server first answers after a start of the app. No route returns the access key. |
| `account` | Google account: `connected`, `email` and `detail`. No route returns a token. |
| `settings`, `gpus` | The chosen `backend` and `gpu`, and the GPU types to choose from. |
| `consent` | `version` and `points` of the conditions, `accepted` and `accepted_at`. |
| `effective` | `backend` is where the next job runs (`local`, `server`, `colab` or null), and `text` says so in words. |
| `active` | The job that is using each place now. |

With `auto`, a job runs in the first place that can take it: this computer if the local models are ready and the hardware is sufficient, the compute server if it is connected and ready, Google Colab if the account is connected and the conditions are accepted. The app decides when the job starts, and asks the compute server for its state at that moment. If a model runs out of memory on this computer, the app moves it and the models after it to the next place in this order, and `compute_note` says so. With `local` no images leave this computer. With `server` none go to Google.

The app checks the choice at submission too. If no place can run the models, the job and retry routes return HTTP `409` with `{"detail": "...", "code": "compute", "link": "/#compute"}` and keep the upload.

Before images go to a compute server or to Google Colab, the app removes the DICOM attributes that identify the patient. It puts them back into the RTSTRUCT on this computer. All models of a job share one Colab session or one job on the server. When the app closes during a job, it stops the model and ends the session or deletes the job on the server. The job continues with the missing models at the next start.

Health has `worker_mode: "desktop"`, `worker` with the text of the page header, and status `degraded` while no job can run. In the model catalog, `status_note` explains a disabled model in words. The added `status` values are `license_key_required`, `google_colab_required`, `local_models_required` and `server_installation_required`.

## Viewer loading and contour batches

Job viewer metadata returns series geometry without waiting for the overlay index.
`contours_ready` is a boolean; `contours_state` is `building`, `ready` or `failed`.
Automatic metadata polling stops at `failed`. The viewer shows the error in its
overlay controls. **Retry viewer** reloads metadata with `retry_contours=true`,
which discards only failed background index entries and starts another build.
While building, `structure_sets` can be empty. Poll the metadata route to obtain
ROI names, colours and available slice indices after the build finishes. A failed
index leaves the image viewer available and supplies `contours_error`; contour
requests then return the geometry/metadata error (422).

Both `GET /api/v1/jobs/{jid}/viewer/contours/{index}` and
`GET /api/v1/jobs/{jid}/viewer/contours?start=K&count=N` return HTTP 202 with
`Retry-After: 1` and `{"contours_ready":false,"contours_state":"building"}`
while the single-flight index build is pending (including a busy build queue).
Retry these responses; they are not empty contour sets. A completed range returns
`{"start":K,"slices":{"K":[ROIS],"K+1":[]}}`, with one entry for every requested
zero-based index, including empty planes. `start` is required and nonnegative;
`count` is required and between 1 and 32 (422 otherwise). The entire requested
range must exist (404 otherwise). Range and single-slice entries are identical.
All these responses retain `Cache-Control: no-store`.

The browser retains decoded images in a per-viewer memory LRU (96 MiB estimated
RGBA plus PNG transfer bytes, at most 256 entries), and contour payloads in a
separate LRU (16 MiB estimated JavaScript payload size, at most 256 entries).
Loading another series or destroying the viewer clears both. There is no patient
image disk cache. Cache hits display immediately; other slice requests wait for a
60 ms scrolling pause. Up to four image/contour/metadata requests run at once,
with prefetch covering up to 16 slices in the scroll direction and six behind.
Contour prefetch uses range requests. Requests outside the new window are aborted.
The displayed image and contours always share an index; the label retains that
index and identifies a pending slice. Contours can arrive after the image, with a
small loading status. Window changes also retain the displayed window readout
until the replacement image arrives. Background builds and their caches remain
process-local and are invalidated by output/source file versions and job deletion;
restart or eviction can require rebuilding. This implementation does not persist
an overlay index to disk.

## Guideline targets

These routes create [research drafts for review](guideline-targets.md) on a
completed segmentation job. Job detail adds only the `target_builds` count.
Use the synthetic registry for these examples. Set `JOB` to a completed test
job with a retained series and a `total_v3` or `total` model RTSTRUCT containing `liver`.

```bash
api=http://localhost:8080/api/v1
targets="$api/jobs/$JOB/targets"
cat >facts.json <<'JSON'
{
  "schema": "rtsegmentator.clinical-facts",
  "schema_version": "1.0",
  "protocol_id": "synthetic-switch",
  "facts": {"enabled": true},
  "basis": {"enabled": "flag-42"},
  "parameter_selections": {"size": 1}
}
JSON
```

Both POST routes accept `schemas/clinical-facts-1.0.schema.json` with a required
`protocol_id`. Omit unknown answers or use `"unknown"`. Each basis identifier
starts with an ASCII letter or digit and can contain ASCII letters, digits, dots,
underscores, colons and hyphens, up to 200 characters. Invalid facts, unknown
fields and unknown protocols return 400. A content type other than
`application/json`, or `multipart/form-data` for creation, returns 415. All job-scoped target routes
return 404 for missing or expired jobs. Job status and deletion of a finished
job remain available until cleanup. Global guideline routes have no job deadline.
Incomplete jobs and tool jobs return 409. Quotations are omitted unless
`TARGET_SHOW_QUOTES=1` and the server stores the
[private quotation texts](guideline-protocols.md#private-quotation-texts).

| Route under `/api/v1` | Example | Result |
| --- | --- | --- |
| `GET /guidelines/protocols` | `curl -fsS "$api/guidelines/protocols"` | Indexed protocols, sources, currency, verification, ordered questions, parameters and model sources |
| `GET /guidelines/status` | `curl -fsS "$api/guidelines/status"` | Registry currency for every topic |
| `GET /jobs/{jid}/targets/protocols` | `curl -fsS "$targets/protocols"` | Protocols with each task and ROI marked available, missing or ineligible, with reasons |
| `POST /jobs/{jid}/targets/plan` | `curl -fsS -H 'Content-Type: application/json' --data-binary @facts.json "$targets/plan"` | Synchronous plan without storage |
| `POST /jobs/{jid}/targets` | `curl -fsS -H 'Content-Type: application/json' --data-binary @facts.json "$targets"` | HTTP 202 with `id` and `state`. Set `BUILD` to this ID. |
| `GET /jobs/{jid}/targets` | `curl -fsS "$targets"` | Builds newest first, with creation time, protocol, state and counts |
| `GET /jobs/{jid}/targets/{bid}` | `curl -fsS "$targets/$BUILD"` | State, counts, queue position across all jobs, facts, plan and completed structure summaries, including partial causes and companion outcomes |
| `GET /jobs/{jid}/targets/{bid}/download` | `curl -fsS "$targets/$BUILD/download" -o targets.zip` | Separate target package, or 409 until complete |
| `DELETE /jobs/{jid}/targets/{bid}` | `curl -fsS -X DELETE "$targets/$BUILD"` | Removes a finished build and its viewer entry. Active builds return 409. |

Viewer structure sets from completed builds carry `kind: "guideline_targets"`,
`build_id` and a label with protocol title and creation time. Each ROI includes
`dicom_type` and `partial`. An unreadable target file yields
`overlay_status: "failed"` and no ROIs. Model sets keep their existing fields.

Build lists, details and manifests separate `complete` and `partial` structures.
`not_constructed` counts planned outputs without a contour. `manual_only`
counts included volumes and organs that require entirely manual drawing. Counts of output
structures are available when packaging finishes.

Creation returns 409 with a reason when no eligible source can supply a
required input. A missing supplied ROI is identified by its protocol name.
Creation and the job's protocol catalog also return 409 when another request
is still reading the contours of the same job after 60 seconds. Try again later.
A full waiting queue returns 429. Neither response creates a build.
Creation also computes the preview digest again from the plan, the job, its
CT series and the model RTSTRUCT files on disk. When the request carries
`expected_plan_sha256` and the recomputed digest differs, creation returns 409
with `The plan changed after the preview. Preview it again.` and queues
nothing.
The subprocess timeout cannot exceed the job's remaining retention.
A verified record indicates that quotations were checked against the source.
Without the private texts, `evidence_verification.notice` gives the date of that
check and says that the quotations are not stored on this server.
The four unverified states are `absent` (missing), `stale` (out of date),
`foreign` (another protocol) and `invalid` (unreadable or malformed).
A corrupt record affects only its protocol. The catalog, preview, archived
plan and executable specification retain `invalid`. Older plans may contain
`absent` with warning code `evidence_verification_invalid`. Build detail
returns the stored plan unchanged apart from quotation filtering.
Lists and details include
`verification_status` and `superseded` from the build. Viewer labels
identify unverified protocols and superseded sources.

A contour is partial when the protocol requires manual completion, an
input approximates the definition, an optional input was omitted, an input
reaches or crosses the image boundary or a companion structure is missing.

Creation accepts an optional `confirmed_by` in the JSON object, including
the multipart `facts` part. Use one nonblank line of at most 200 printable
characters without controls. The portal stores it separately from facts
and returns it in build detail and the package manifest. This field extends
the strict version 1.0 manifest schema. Deleting the build or job removes
the server copy.

Target responses use `Cache-Control: private, no-store`.

### Catalog and preview

Both protocol catalogs include `supplied_sources`. Each entry gives the
protocol `input`, exact `roi`, whether the input is `required`, whether this
source is an `alternative`, and the `definition_note` when available.
Entries in `currency.newer_current_sources` include `id`, `year`, `title`,
`issuing_body` and `document_type`.

The catalog marks a model ROI available after the builder's reader can
rasterize at least one voxel. Reasons distinguish `no_series`, `multiple_series`, `missing_file`,
`missing_roi`, `frame_mismatch`, `series_mismatch`, `image_mismatch`,
`invalid_rtstruct`, `empty_roi` and `invalid_roi`. A later input error reports
`input_failed`, `input_kind` and `task` on the failed build.

The job routes name the whole-body CT model that the job has. A protocol source
from `total` is listed with task `total_v3` when the job has a `total_v3` result,
and with `total` when only that result exists. Without either, `total_v3` is named
as the model to run, and a `total` result works too. `GET /guidelines/protocols` has
no job and keeps the task `total` of the protocol file. See
[whole-body CT models](guideline-targets.md#whole-body-ct-models).

Preview accepts JSON only. Add `?steps=true` to the plan URL to receive
`{ "plan": …, "steps": … }`. The plan is unchanged. The steps object maps
each planned output name to its ordered operations, resolved operands,
distances in millimetres, border when applicable and citations. An empty
object means there are no operations to run. Preview does not inspect files.

### Plan fields

The portal returns the format 2.2 planner fields in a version 1.0 plan.
The same quotation policy applies to nested references throughout the response.
In the catalog, submit the original `facts[].values`. Display the matching
`labels` entry or the conflict reading's `label` and `rule_refs`. For example,
`{"labels":{"red":"Red sample"}}` displays “Red sample” and submits `red`.
If a label is missing, replace underscores with spaces for display only.

| Field | Meaning and example |
|---|---|
| `schema`, `schema_version` | Document type `rtsegmentator.target-plan` and version `1.0`. |
| `protocol_id`, `title`, `topic`, `encoder_notes` | Selected protocol, display title, topic and encoding notes. The example uses `synthetic-switch`, “Synthetic shapes”, `synthetic-topic` and an empty note. |
| `source`, `additional_sources` | Main and other cited records with identifiers, index `title`, year, status, replacements and corrections. For example, `synthetic-old` is superseded and the additional list is empty. |
| `currency`, `additional_topics` | Main and related topic checks with dates, screening, current sources and attention flags. The example has `last_checked` of `2005-01-01` and no other topics. |
| `warnings`, `evidence_verification` | Each warning has a code, message and detail, for example `source_superseded`. A `newer_current_source` detail entry gives the newer document `id`, `year` and, when the index has one, `title`. The quotation record gives status, protocol digest, whether checks ran and any saved verification details or warning. A missing record gives `absent`. |
| `facts`, `basis`, `declarations` | Answers, evidence identifiers and input overrides with status and basis. The example gives `enabled=true`, basis `flag-42` and no overrides. |
| `parameters`, `parameter_selections` | Each parameter's `label`, units, allowed values or ranges, qualifiers and references, then selected numbers. The example selects 1 mm from the two `size` options. |
| `answered_questions` | Ordered question, raw answer and display label. See the excerpt below. |
| `unknown_facts`, `unanswered_not_needed` | Unanswered questions with optional notes, keyed by fact. Only the first group can affect the plan. Both are empty when the switch is answered. |
| `source_conflicts` | Questions with differing passages, selected value or `unknown`, basis, question references and each reading's label and references. One example is `anterior_nodes` in `rectum-ctv-international-2016`. |
| `enumeration` | Combination limit, largest enumeration and names where the limit was reached. An empty `limit_reached` means no structure reached the limit. |
| `clinical_decision` | Responsibility sentence for the whole plan, shown once before the structures. |
| `anatomy`, `visual_references` | Input definitions with sources, alternatives, requirement, definition match, notes and citations. The synthetic `seed` uses the liver ROI. Visual references such as `levator_ani` identify landmarks for manual review; the page lists each with its definition note and citations. |
| `volumes`, `organs_at_risk` | Ordered target decisions and organ entries keyed by input, for example `Shape` and `sample`. An organ-only protocol returns `volumes: []`. |
| `organ_protocols` | Separate regional protocols by ID, topic and the linked protocol `title`, for example `{"id":"pelvic-oar-rtog-2012","topic":"pelvic-oar","title":"RTOG pelvic normal tissue consensus atlas (2012) with sigmoid erratum"}`. |
| `exclusivity_unproven`, `manual_evidence`, `clip_borders` | Names with possible variant overlap, evidence to check by volume, variant, step, field, parameter, rule and reason, with what the clinician checks in the paper in `what_to_check`, and active borders with landmark and offset. All three lists are empty in the switch example. |
| `spec_sha256`, `plan_sha256` | Digest of the quotation-free executable specification (`null` for no build) and the portal digest of the normalized plan, the protocol file, the job id, the CT series instance UID and the SHA-256 of each model RTSTRUCT file the plan reads, taken from the files on disk. Creation computes the digest again from the files on disk and returns 409 when it differs. Send the preview digest as `expected_plan_sha256` to enable that check. |

Example preview excerpt for the synthetic request above

```json
{
  "answered_questions": [{"question":"Is the switch on?","answer":true,"label":"Yes"}],
  "enumeration": {"limit":4096,"largest":1,"limit_reached":[]},
  "clinical_decision":"The clinical decision on every structure remains with the clinician.",
  "volumes":[{"name":"Shape","status":"included","state":"included",
    "outputs":[{"name":"Shape","alternative_of":null,"parameters":{"size":1},
      "executed_steps":["Expand liver, margin 1 mm."]}]}]
}
```

#### Structure fields

- `name`, `role`, `dicom_type` and optional `definition` identify the structure, for example the CTV `Shape`. `condition` (organ `include_when`), `evaluation`, `facts_used`, `variant` and `rule_refs` explain selection.
- `status` drives processing. Read `state` for the distinction between “not indicated by the answers given” and “excluded by rule”. The latter carries `restriction_refs`. A manual organ has `action` and `state` of “to be drawn manually”. Organs carry the same states as volumes. `value to choose` marks a decided structure that waits only for parameter values, named in `unresolved_parameters`.
- `unknown_facts`, `unresolved_parameters` and `blocked_by` name pending answers, distances and dependencies. For example, an unanswered switch can leave `Shape` unresolved. `dropped_operands` lists removed inputs and `reason` explains failures such as `all_operands_excluded`.
- `constructibility` rates the selected rule. `effective_constructibility` includes dependencies. An included organ carries `constructibility` `full`, `partial` or `none`; an excluded or unresolved structure has no `constructibility` and a null `effective_constructibility`. `inputs_used` gives their definition matches and notes. `part_of_target` names the group, companions, outputs and warnings. `incomplete_targets` identifies inherited gaps.
- `rules_not_executed` lists manual instructions with reasons, references and any origin. `common_manual_rules` applies across possible answers. `advice` contains cited text and does not lower a full rating. For example, “Check the shape.” can accompany an automatic step. An excluded structure carries no instructions, inputs, distances or advice. A structure whose inclusion is undecided has empty `common_manual_rules` and `advice`.
- `outputs` lists names, `alternative_of`, parameter values, `executed_steps` as in the excerpt and `steps`, which gives the `id` and `rule_refs` of each executed step in the same order. A copied organ carries its steps directly. `qualified_distances` gives the step, field, rule, quantity, unit, qualifier and any parameter, direction or selection notice. For example, `minimum` means at least the stated distance. `zero_distances` distinguishes a stated zero from an unstated distance.

### Supplied contours

Build creation also accepts `multipart/form-data`. Send the clinical-facts
JSON in `facts` and optionally one DICOM RT Structure Set in `rtstruct`.

```bash
curl -fsS -F 'facts=<facts.json' -F 'rtstruct=@contours.dcm' "$targets"
```

The portal accepts only Implicit VR Little Endian and Explicit VR Little
Endian. It checks the transfer syntax before parsing the data set and
rejects uploads for plans without supplied contours. Frame, series, image
references and ROI names are checked across the file. Only ROIs used by
the plan, including alternatives, undergo contour geometry checks and
rasterization. A present ROI with no voxels returns HTTP 400 with
`detail.reason` set to `empty_roi` and its protocol name in `detail.roi`.
A contour crossing the image edge is clipped and marks the result partial.

Other rejected files return HTTP 400 with a `detail` code of `invalid_rtstruct`,
`no_retained_series`, `frame_mismatch`, `series_mismatch`, `image_mismatch`,
`invalid_roi`, `unsupported_transfer_syntax`, `no_supplied_contours` or `too_large`. No build is queued. The default file limit is
52,428,800 bytes. The default limit
for a JSON facts body or multipart facts part is 262,144 bytes. Excess facts
return 413 before JSON parsing.

When a file is supplied, build detail and the target manifest include
`supplied_rtstruct.sha256` and a `supplied_rtstruct.sources` array. Each
entry has `input`, `roi` and a boolean `found`. Presence of a name does not
establish use. Check the result input's `source_kind` and `sha256` for the
source actually used. The download excludes the supplied file.
