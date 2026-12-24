# MCP server

A clinician can use an assistant to inspect a segmentation job, review a proposed target plan and request a build. Every contour is a research draft. A radiation oncologist must review the plan, the inputs, the omissions and each structure.

The assistant’s model reads everything a tool returns. The clinician’s plan answers and selected parameter values travel through the local server to the portal for previews, structure lookups and builds. Choose an assistant approved for these data. The assistant must leave unanswered questions open. It must never select a rule, answer, parameter value or contour.

## Registration

Register a standard input and output server in the assistant's MCP client. Use a Python environment with `jsonschema` as specified in the repository's development requirements.

```json
{
  "command": "/path/to/python",
  "args": ["/path/to/RTsegmentator/rtseg_mcp.py"],
  "env": {
    "RTSEG_URL": "https://portal.example",
    "RTSEG_MCP_ROOTS": "/srv/review",
    "RTSEG_MCP_MAX_RESULT_CHARS": "60000"
  }
}
```

Set `RTSEG_URL` to the portal base address. If a proxy requires headers, supply `RTSEG_CLIENT_HEADERS` as newline-separated `Name: value` pairs in the server environment. Keep credentials out of the conversation. Tools cannot configure the connection.

Set `RTSEG_MCP_ROOTS` to existing directories separated by the operating system's path separator. The operator chooses these roots as the access boundary. A hard link inside a root is readable even if another name for the file lies outside. Use dedicated directories under the operator's control. Use absolute paths and an existing destination directory. The server resolves symbolic links and rejects paths outside these directories and paths containing a parent traversal. It rejects relative paths, null bytes and files ending in `.age` in any letter case. On Linux it pins open files and folders through `/proc/self/fd`. Other systems without this facility cannot pin paths across requests. A download requires a new filename. The server rechecks the directory before linking and checks the published file at the returned path. Without roots, file tools and the optional build argument `rtstruct_path` are unavailable.

Set `RTSEG_MCP_ALLOW_SUBMIT=1` only to enable DICOM submission under a configured root. The selected directory must contain only files intended for upload. The server checks model names and availability before upload. It uploads all visible files recursively. After assessment it submits available series whose modality matches the selected models. Without catalog modality information it submits all available series. It returns job IDs only.

## Tools

| Tool | Inputs and result |
| --- | --- |
| `rtseg_health` | Check the portal and worker. |
| `rtseg_models` | List short records with model ID (`name`), title, modality and structures. Optional `query` matches all words across ID and title, ignoring case. Optional `modality` matches a catalog modality. Models that this portal cannot run come last with `available` false. |
| `rtseg_job_status` | Use `job_id` to check progress and completion. |
| `rtseg_protocols` | List every protocol with its source, last check, stale flag, index attention, report completeness, currency status, newer source count, evidence verification and question count. |
| `rtseg_target_sources` | Use `job_id` to see required and available contours for every protocol. A null availability means the portal did not report it, as for clinician-supplied contours. The whole-body CT model is `total_v3` or `total`, whichever the job has. |
| `rtseg_protocol_questions` | Use `protocol_id` to read questions, notes, allowed answers, parameter choices, contour requirements and full source records. |
| `rtseg_plan_targets` | Supply `job_id`, `protocol_id`, `answers` and `selected_values` to preview the plan and get a token. Use empty objects for omitted selections. |
| `rtseg_plan_structure` | Repeat the preview inputs with the exact `structure_name` of one volume or organ to read its full portal record. |
| `rtseg_build_targets` | Repeat those inputs with `plan_token` and the approving clinician's name in `confirmed_by`. Optionally provide the clinician's RTSTRUCT in `rtstruct_path`. The result includes the build ID and current status. |
| `rtseg_builds` | Use `job_id` to list builds and counts. |
| `rtseg_build_status` | Supply `job_id` and `build_id` for the plan, state, counts and compact structure records. Add the exact `structure_name` for one full build record with input digests and rules that did not run. |
| `rtseg_download_targets` | Supply both IDs and a new ZIP `path`. The client checks the package and IDs before publishing the file. Existing files are never replaced. |
| `rtseg_verify_targets` | Use `path` to check a local ZIP against its target manifest. |
| `rtseg_submit_series` | Supply a directory `path` and a nonempty list of `models`. |

## Reading a plan

Preview, build and status calls return a compact plan with a token. Check the source, guideline currency, evidence verification, warnings and encoder notes. Review the open questions and allowed answers in `unknown_facts`. The portal separates unanswered questions that cannot change the plan in `unanswered_not_needed`. Each open or not-needed question gives its `type`, `kind` and `values`, and `labels` gives the label of each value; for a source conflict the labels are those of its readings. Read the question and note for each source conflict to compare the readings. The plan also shows selected and unresolved parameters, organ protocol titles, visual references and the specification digest.

For each volume and organ, read its `state` first. The states are included, excluded, unresolved, blocked, to be drawn manually, excluded by rule, not indicated by the answers given, no rule of the protocol applies and value to choose. Then check constructibility, remaining manual work and `advice`, the guideline sentences that guide review without leaving geometry unfinished. A structure carries `constructibility` only when the plan gives one, so an excluded organ has none. The plan lists the answers it rests on in `answered_questions` and states once in `clinical_decision` that the decision on every structure remains with the clinician. `condition` on a volume and `include_when` on an organ give the inclusion condition as a nested dict, and `unknown_facts` names the questions that still block the decision. Each `inputs_used` entry gives the `definition_match` and `definition_note` of that input, and a structure whose inclusion is decided while its variant is still open keeps its `common_manual_rules`. Check the selected variant, target group and qualified distances where supplied. Each manual instruction in `rules_not_executed` lists its citations, and each `manual_evidence` row names its `rule_id` and says in `what_to_check` what the clinician checks in the paper. Every citation gives its source ID, place and rule ID; the place is the section, table or figure of the paper, and the saved-file locator stays in the data for review. An `advice` sentence omits references that the structure's own `rule_refs` already lists, so each citation appears once per structure.

Use `rtseg_plan_structure` for the inclusion expression with its rule references, the complete citations and the quotation text when the portal supplies it. This call resolves the case again. It leaves the session’s preview unchanged and cannot authorize a build. A status token alone cannot authorize a build either.

## Synthetic exchange

After initialization, the assistant checks job `demo-7`. The job is complete. The clinician selects protocol `demo`, answers its three questions and selects a size. The assistant sends this request.

```json
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"rtseg_plan_targets","arguments":{"job_id":"demo-7","protocol_id":"demo","answers":{"flag":true,"side":"left","flags":["x"]},"selected_values":{"size":1}}}}
```

In this example the plan says to draw a volume manually. It flags an outdated topic and absent evidence verification. The assistant shows the plan with these marks. Only after Dr Example reads it and agrees to proceed does the assistant send the same inputs with the returned token.

```json
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"rtseg_build_targets","arguments":{"job_id":"demo-7","protocol_id":"demo","answers":{"flag":true,"side":"left","flags":["x"]},"selected_values":{"size":1},"plan_token":"9f4bb64a201b483161d9c97199a8020cd38eeec627837a886cf4e511cf1e414d","confirmed_by":"Dr Example"}}}
```

Use the returned `id` as `build_id` to follow the build. If a request may have started a build but the reply is missing, check the build list before resubmitting. A completed build can include partial structures, manual work and structures that were never built. While a build is queued or running, `outcome` says that it has not finished. Afterwards it counts complete and partial contours together. The manual count covers manual-only structures. A partial contour can still need manual work. Check the state before interpreting counts. Review all four counts (`complete`, `partial`, `manual_only`, `not_constructed`) and the reasons for omissions. Verification checks that the files match the manifest. It cannot establish who made the archive or whether a contour is clinically suitable. The client reads warnings, currency and evidence status from `target_plan.json` inside the archive. The build manifest records input digests. Its `plan_sha256` hashes the packaged file bytes.

The client limits each manifest and each plan, result or specification read into memory to 64 MiB. It checks a supplied RTSTRUCT against a 50 MiB limit before reading it. The portal can impose a lower limit.

## Checks and limits

The server checks the argument schema and consults the portal catalog before sending clinical facts. It accepts a token only for the latest preview of the same job and protocol in this session. The token binds the job, answers and selections to the portal preview digest (`plan_sha256`). The digest covers the protocol file, plan decisions, instructions, evidence, warnings, currency, specification, the job id, the CT series instance UID and the SHA-256 of each model RTSTRUCT file the plan reads, taken from the files on disk. It excludes elapsed time since the currency check. The portal recomputes the digest from disk when the build is requested, and the server compares the token against the recomputed digest, so a replaced or missing model contour file is refused. The token excludes the optional contour file.

The server checks a fresh plan and spends the token when submitting a build. Preview again for another build. The page and server send `expected_plan_sha256` with the clinical facts. The portal recomputes the digest from the plan and the model files on disk during creation and compares it with that value. A mismatch returns HTTP 409. Older clients may omit the digest. The build record then shows `expected_plan_sha256` as null. At creation the portal rejects a selected distance greater than the longest physical image dimension. This is a technical limit.

The tool requires `confirmed_by` on one line of at most 200 printable characters without controls. It sends the name to the portal only for creation. The portal retains it with the build and includes it in build detail and the downloaded manifest. Deleting the build or job removes the server copy. It cannot verify identity, who supplied the answers, whether anyone read the plan or whether the clinician agreed.

Send newline-delimited JSON over standard input. The server rejects lines over 1 MiB including the line ending. It ignores blank lines and client responses. It accepts `ping` before initialization. It accepts batches only after negotiating `2024-11-05` or `2025-03-26`.

Each tool reply contains one JSON text item. Version `2025-06-18` also returns the object in `structuredContent`. Read `review` when present before interpreting structure results. Tool failures set `isError` to true. When the portal rejects a request, `error` repeats the portal's own sentence if it is one of a fixed list, for example that the job was not found. Otherwise `reason` gives the portal's code, with the `task` or `roi` it concerns.

`RTSEG_MCP_MAX_RESULT_CHARS` limits the JSON text to 60,000 characters by default (minimum 64). Protocol lists contain every short record or return an error. A compact plan always travels with its token.

A shortened result sets `cut` and says which call returns the rest. It never drops the review sentence, the build `id`, `state`, `counts`, `verification_status`, `superseded`, a failed input's `input_kind` and `task`, or the failure `reason`, `detail` and `outcome`; if these do not fit, the server returns an error that asks for a higher limit. Shortened build structures keep their name, outcome, DICOM type and the reasons a structure is partial or missing, and drop their input lists. The model and build lists give the omitted count. Downloads and verification keep the review sentence, verified flag, path, counts, evidence status, warnings and currency, or return an error. A requested full build structure must also fit in full.

For a single plan structure, the server shortens citations to source IDs, rule IDs, places and saved-file locators first. If necessary it removes citation lists before withholding the record. Other lists keep whole entries. Compact build records list input names and the number of rules that did not run. Shortened replies can omit structure details to keep the plan and counts. If even the compact plan cannot fit, the reply omits both plan and token. Very small limits can leave room only for an error.

Increase the limit and restart before making the indicated call. Repeat the preview after restarting. For an existing build, call `rtseg_build_status`. If the build ID is missing, check `rtseg_builds` first. To check an existing download, call `rtseg_verify_targets`. The server checks that the expected job IDs will fit before submitting a batch.

See the [portal API](API.md) and [guideline targets](guideline-targets.md) for the underlying records.
