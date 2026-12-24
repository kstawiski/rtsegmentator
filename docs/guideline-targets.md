# Building targets from a guideline

A completed segmentation job can supply model contours for a guideline protocol.
The portal builds research drafts on the retained image series. A radiation
oncologist must review the plan, source contours, manual steps and every output.
A geometry check cannot establish clinical accuracy or applicability.

## Available guidelines

The table shows what each protocol can give. Your answers decide which volumes apply
to the patient. Volumes from model contours are partial: edit them by hand before use.
Gross tumour volumes and boost volumes are always drawn by hand.

| Guideline and protocol ID | Built from model contours | Built from contours you supply | Drawn by hand |
| --- | --- | --- | --- |
| ESTRO ACROP 2018, prostate and seminal vesicles<br>`prostate-intact-estro-acrop-2018` | Prostate CTV for most answers, rectum | None | Seminal vesicle CTV, anal canal |
| ESTRO 2026, prostate focal boost<br>`prostate-boost-estro-2026` | None | PTV around the GTV, risk volumes (PRV) around the rectum, bladder and urethra | GTV, boost volume |
| ESTRO ACROP 2023, prostate bed<br>`prostate-bed-estro-acrop-2023` | None | PTV around the prostate bed CTV | Prostate bed CTV |
| FROGG 2025, prostate bed and pelvic nodes<br>`prostate-bed-frogg-2025` | None | PTV around the bed CTV, PTV around the nodal CTV | GTV, both CTVs |
| NRG Oncology 2021, pelvic nodes in prostate cancer<br>`prostate-nodes-nrg-2021` | Nodal CTV around the iliac vessels, small bowel | Margin around suspicious nodes | Nodal boost |
| GFRU 2024, pelvic nodes in prostate cancer<br>`prostate-nodes-gfru-2024` | Nodal CTV around the iliac vessels | None | Obturator and presacral CTV |
| Radical radiotherapy for bladder cancer, 2021<br>`bladder-radical-2021` | Bladder CTV and PTV, bowel bag, rectum, femoral heads | PTV around the index tumour CTV | GTV, index tumour CTV, pelvic nodes, anal canal |
| ASTRO 2026, bladder<br>`bladder-astro-2026` | None | None | All volumes |
| International consensus 2016, rectal CTV<br>`rectum-ctv-international-2016` | None | None | All volumes |
| Dutch guideline 2023, rectal CTV<br>`rectum-ctv-dutch-2023` | None | Margins around involved nodes, ischiorectal fossa from the GTV and the sphincter | All other volumes |
| ESTRO 2026, rectal GTV and dose escalation<br>`rectum-gtv-estro-2026` | None | CTV around involved nodes, if your department uses this margin | GTV of the tumour and nodes, CTV of the tumour |
| RTOG 2012, pelvic organs<br>`pelvic-oar-rtog-2012` | Organs that the models provide | None | All other organs |
| Global Harmonization Group 2020, pelvic organs<br>`pelvic-oar-ghg-2020` | Organs that the models provide | None | All other organs |
| SFRO 2025, pelvic organs<br>`pelvic-oar-sfro-2025` | Organs that the models provide | None | All other organs |
| ESTRO 2026, organs in rectal cancer<br>`pelvic-oar-estro-rectum-2026` | Bladder, prostate and seminal vesicles | None | All other organs |

The plan names the model task and the structure behind each contour. Most copied
organs only approximate the definition of the guideline, and the plan says how they
differ.

### Whole-body CT models

The protocols take the bladder, bowel, femurs and iliac vessels from the
TotalSegmentator model `total`. A job with the newer model `total_v3` can supply the
same structures. When a job has both results, the portal uses `total_v3`. The inputs,
the plan, the result and the manifest name the model that supplied each structure.

Three spine names are never exchanged: `sacrum`, `vertebrae_S1` and `vertebrae_L6`.
In `total_v3` the first sacral vertebra is part of `sacrum`. In `total` it is a
structure of its own. A protocol that asks for one of these names from `total` needs a
`total` result. No indexed protocol asks for them.

## Targets tab

Open a completed segmentation job and choose **Targets**. The tab is unavailable
for tool jobs. Read the source and encoder notes before choosing a guideline.

- Check when the topic was last searched, which documents await screening
  and whether a newer guideline, replacement or correction is listed.
- A verified record means the quotations were checked against the source.
  Four states mean the protocol is unverified. The record is missing
  (`absent`), out of date (`stale`), for another file (`foreign`) or
  unreadable or malformed (`invalid`). Check the source before relying
  on the encoding. When the server does not store the quotations, the page
  says so and gives the date of the check.
- **Inputs** lists model contours and their availability. For missing or
  ineligible contours, check the reason and the named model task. For supplied
  contours, select one DICOM RTSTRUCT with the exact ROI names shown.

Answer the questions and select distances where needed. Unknown answers and
blank distances are omitted. For a set, clear **Unknown** and leave every
value unchecked to record an empty set. Department policy choices and
conflicting statements in the guideline are identified separately. Expand
**Citations** to see the relevant rules and locations.

For a minimum you can enter a value above the printed range. For a maximum
you can enter one below it. The plan shows the chosen value beside the
guideline's printed range, for example “margin about 6 mm (chosen; the
guideline gives 5 to 7 mm)”, and names a selection outside the range.

Select **Review plan**. Check warnings, unanswered questions, affected
structures, operations and manual work. **Notes from the encoding** opens the
plan when the protocol has encoder notes. Each open question, each question
that cannot change the plan and each conflicting statement shows its note
under the question. A warning keeps its details as lines underneath:
`superseded_by`, `current_replacements`, recorded corrections and the
verification warning. The plan describes intended work.
Changing a question, distance, guideline or file invalidates it. Answers
stay in page memory for this job and guideline until you switch. Job polling
preserves them. Only preview and build requests send your answers.

Select **Start build** and check the result and history. **Built in full** counts
structures built without a partial flag. **Partial** means the protocol
requires manual work, an input approximates the definition, an optional
input was omitted, an input reaches or crosses the image boundary or a
companion structure is missing. **Not built** means there is no
contour for that planned output. **Manual only** counts included volumes
and organs drawn entirely by hand. Follow the manual checklist or review the reason
given. A completed build can have no contours. Use **Show in viewer** to
reload structure sets. Check the label, ROI type and partial marks.
Download the build ZIP or reopen a build from its history. Confirm deletion
to remove a finished build.

The server receives the supplied file only when you start a build. It refuses
the file if the plan uses no supplied contour. It accepts only Implicit VR
Little Endian and Explicit VR Little Endian. Before queueing, it checks the
frame, series, image references and ROI names across the file. It checks
contour geometry and fills masks only for ROIs the plan requests, including
alternatives. If a requested ROI is present but covers no voxel, the portal
refuses the upload and names the ROI. A model ROI with no voxels is
unavailable. A contour that crosses the image boundary retains the part
inside the image and the affected structure is marked partial.
A missing required ROI returns 409 with the name from the protocol.
Treat the file as patient data like the input images. It stays inside the
build directory and is removed with the build or job. The viewer and download
exclude the original file. Both can contain derived contours. The build
detail and manifest record the file digest and which expected names were found.
From the command line, add `--rtstruct contours.dcm` to `target-build`.
The optional `--confirmed-by` records a name on one line of up to 200
characters without control characters. The page does not request a name.

### Reading the plan

**Your answers** pairs each question with the selected label. Check these
answers before reviewing a structure. An unanswered question under **These
questions cannot change the plan** needs no answer for this plan. Where
passages differ, read both citations before selecting a reading.

The clinical decision on every structure remains with the clinician.
A structure may be built in full, built in part or drawn manually. **Manual
work** lists the instructions that remain and appears only when instructions
exist. An approximated organ without manual work reads **Will be built from
an approximate model structure. Check the note below.** **Advice from the
guideline** can also apply to a fully built structure. **Instructions below**
appears only when instructions follow. For **Not decided yet**, check
what the structure waits for. **Holds under every answer** lists the
instructions and advice common to all remaining answers. A structure whose
inclusion is undecided shows none: they appear once inclusion is decided.
**A value is still to be chosen** names the distances a decided structure
waits for, using the label of each parameter. If there are
too many combinations to check, answer more questions for that structure.
Organs carry the same states as targets.

**Not indicated by the answers given** refers to the answers in this plan.
**Excluded by a rule of the guideline** identifies a restriction and shows
its citation. An excluded structure shows only its state sentence and its
citations: it carries no instructions, inputs, distances, approximation
notes or advice. A gap in the guideline means no rule applies to these
answers. A regional organ link opens a separate protocol for the same job.
Switching clears the current answers. A protocol may list only organs.

An organ copied from a model structure reads **Copied from the model.** when
the model structure has the organ's name. Otherwise the line names the
model's label for that structure, for example **Copied from the model's
femur left.** An organ taken from your RTSTRUCT reads **Copied from the
supplied contour.** If the protocol allows both, the line names them in the
order in which the build tries them. The plan cannot know which one the build
will find. A structure whose inputs were all declared missing reads **Will not
be copied** or **Will not be built**, with the declared reason.
Organ names keep their exact spelling, for example Femur_L.

Running text uses the wording of the guideline and the protocol's questions.
Variant names, rule identifiers, field keys and parameter keys stay out of
it: a distance is named by its parameter label, otherwise by its direction,
for example “anterior margin”. A distance or border that the program could not prove from the guideline
sentence appears as **Check against the source**, with the reason and what to
look at in the paper on the lines below. The citation block keeps the rule identifiers and quotations.

### Fields in a saved plan

Use the [API field reference](API.md#plan-fields) to interpret a downloaded
plan. The examples below illustrate individual fields.

| What to check | Plan fields and example |
|---|---|
| Protocol | `schema` is `rtsegmentator.target-plan`. `schema_version` is `1.0`. Check `protocol_id`, `title`, `topic` and `encoder_notes` for the selected guideline and scope. For example, `synthetic-switch` is “Synthetic shapes” on `synthetic-topic` with an empty note. |
| Sources | `source` identifies the main document. `additional_sources` lists other cited documents. Each record carries the index `title` when the index has one. Read `currency` and `additional_topics` for their topic checks. In the switch example the main source is superseded, the last check was on 2005-01-01 and the additional lists are empty. |
| Warnings | `warnings` gives each code, message and detail, such as the replacement for a superseded source. `evidence_verification` records the quotation check and its file digest. Its `notice` says when the quotations are not stored on this server. An unreadable record gives `invalid` in the plan and specification. Older archives can show `absent` with an `evidence_verification_invalid` warning. |
| Answers | `facts` stores the submitted values and `basis` their identifiers. For example, `enabled` is true with basis `flag-42`. `answered_questions` displays “Is the switch on?” with “Yes”. `unknown_facts` lists questions that could matter. `unanswered_not_needed` lists the rest. Both lists are empty for this answered switch. |
| Different readings | `source_conflicts` records each relevant question, answer, basis and cited readings. For example, `rectum-ctv-international-2016` can ask about `anterior_nodes`. `enumeration` records the limit, largest combination count and affected structures, as below. |
| Inputs | `anatomy` describes input definitions and sources, such as the liver ROI for `seed`. `declarations` lists overrides and their basis, for example an input declared `not_supported`. `visual_references` lists landmarks such as `levator_ani` to inspect; the summary pairs each with its definition note. |
| Distances | `parameters` gives each label, the choices, units and bounds. `parameter_selections` records selections, for example 1 mm for `size`. Check `qualified_distances` for limits and notices and `zero_distances` for whether a zero was stated. |
| Structures | `clinical_decision` states responsibility. `volumes` lists target decisions and `organs_at_risk` lists organs, such as `Shape` and `sample` in the synthetic example. `organ_protocols` points to separate protocols with the linked `title`, for example `pelvic-oar-rtog-2012`. |
| Selection | Compare `status` and `state` with `condition` or `include_when`, `evaluation`, `facts_used`, `variant`, `rule_refs` and any `restriction_refs`. Check `exclusivity_unproven` for possible overlap. An unanswered switch can leave `Shape` unresolved. |
| Construction | Check `constructibility` and `effective_constructibility` against `inputs_used`, `blocked_by`, `dropped_operands`, `reason` and `unresolved_parameters`. Review companions in `part_of_target` and inherited gaps in `incomplete_targets`. The example below gives the intended `executed_steps` under `outputs`. A copied organ lists these steps directly. |
| Manual review | Read `rules_not_executed`, `common_manual_rules` and `advice` with their citations. An excluded structure keeps none of them. `manual_evidence` identifies source checks, each with `what_to_check` in the paper, and `clip_borders` identifies borders to verify against a landmark. Both lists are empty for the synthetic switch. |
| Matching records | `spec_sha256` identifies the executable specification or is null when nothing can be built. `plan_sha256` identifies the portal preview for the job inputs: the plan, the protocol file, the job, its CT series and the SHA-256 of every model contour file the plan reads, taken from the files on disk. Creation computes the digest again from disk; a changed answer, another job or a replaced model contour file gives HTTP 409. |

For example, this excerpt from a prostate bed plan records a minimum
distance. The page displays “at least 5 mm”. The step describes what the
build will attempt. Check the result for the actual contour.

```json
{
  "protocol_id":"prostate-bed-estro-acrop-2023",
  "enumeration":{"limit":4096,"largest":1,"limit_reached":[]},
  "organ_protocols":[{"id":"pelvic-oar-rtog-2012","topic":"pelvic-oar","title":"RTOG pelvic normal tissue consensus atlas (2012) with sigmoid erratum"}],
  "volumes":[{"name":"PTV_Bed","state":"included",
    "outputs":[{"name":"PTV_Bed","executed_steps":["Expand CTV_Bed, margin 5 mm (minimum)."]}]}]
}
```

### Contour boundaries

The reader includes a voxel if its centre lies on a contour line, including
the edge of a hole. A hole drawn through voxel centres therefore removes
only centres strictly inside the hole. The boundary tolerance is
√3 × 0.005 mm plus 0.000000001 mm for numerical error. Rounding each of
three coordinates to two decimal places can move each by 0.005 mm.
The reader measures distance in millimetres on the acquired plane so the
same tolerance applies to oblique images and unequal pixel spacing.

## Workflow

1. List the [protocols and topic status](API.md#guideline-targets). Check the
   source, date, evidence verification, currency warnings and encoder notes.
2. Check the job's model sources. Each input names a task and an exact ROI name.
   An alternative is usable only when the protocol lists it. A missing file or
   ROI identifies the task that could supply it. A file referring to another
   series, frame or source image is ineligible. This can happen when a model
   used a companion series that the portal no longer retains. The
   [eligibility reasons](API.md#catalog-and-preview) also distinguish missing
   or multiple series, unreadable files and invalid ROI geometry.
3. Preview the plan with [structured facts](guideline-protocols.md#clinical-facts)
   and a protocol ID. Review unknown answers, parameter choices, conflicting
   readings, manual work and exclusions. The preview stores nothing.
4. Submit the facts to create a build. The portal plans again and recomputes
   the preview digest from the plan, the job, its CT series and the model
   contour files on disk. A request carrying `expected_plan_sha256` returns 409
   when the digest differs. It never starts another segmentation, guesses
   answers or chooses a margin. An unresolved range needs a selection. The
   planner can list up to four combinations of discrete options per volume.
5. Poll the build. Review each outcome, input, volume, warning, partial marking
   and companion status. Download and verify the ZIP. The viewer lists a
   separate structure set for each build with contours.

For example, use the synthetic registry and facts file in the
[API example](API.md#guideline-targets). Set `RTSEG_URL` to the portal address.

```bash
python rtseg_client.py protocols
python rtseg_client.py target-sources "$JOB"
python rtseg_client.py target-plan "$JOB" facts.json
python rtseg_client.py target-build "$JOB" facts.json
python rtseg_client.py target-download "$JOB" "$BUILD" --out targets.zip
python rtseg_client.py target-verify targets.zip --job "$JOB" --build "$BUILD"
```

The build command waits and prints the build ID and outcome counts. Set
`BUILD` to that ID. Download checks the job and build IDs and verifies file
sizes and SHA-256 digests. Local verification checks the archive against its
own manifest and cross-checks the specification, plan, result, sources and
counts. The optional IDs check that the package belongs to the requested
job and build. Verification checks internal consistency. The manifest is
unsigned.

## States and storage

The CPU queue is independent of segmentation. A `queued` build has a one-based
position among waiting builds across all jobs. A `running` build checks inputs, constructs
structures and packages results. A `failed` build reports a reason and short
detail. Restart marks unfinished builds as failed with reason `interrupted`.
A build whose state could not be written, for example on a full data drive, is reported as failed with reason `not_saved`.

A `complete` build can contain partial structures or no structures. When the
planner produces no specification, the build completes immediately with an
empty result, a null specification digest and no RTSTRUCT. Creation returns
409 if a required source is unavailable and has no usable alternative or
declaration. Review optional omissions and declared absences in the result.

Builds expire with the job. Job-scoped target routes return 404 at expiry.
Job status and deletion remain available until cleanup removes the job.

Files live in `PORTAL_DATA/JOB/targets/BUILD/`. The portal publishes
`build.json` atomically and keeps `clinical_facts.json`, `target_plan.json`,
`target_spec.json` when present, and `build.log`. Completed builds add
`target_result.json`, `targets.zip` and, when contours exist,
`targets.rtstruct.dcm` with its orientation sidecar. NIfTI masks are temporary.
The original segmentation package and its manifest remain unchanged.

The target ZIP contains the facts, plan, executable specification when present,
result, review instructions, any
RTSTRUCT and sidecar, and `rtsegmentator_manifest.json`. Its schema is
`schemas/target-manifest-1.0.schema.json`. A named build adds `confirmed_by`
to the manifest. The strict version 1.0 schema excludes this extra field.
The plan digest covers the exact
downloaded plan. The specification digest uses the engine's canonical JSON.
The manifest also identifies the source series, protocol, evidence verification
and model files used. Model files stay on the server. The portal excludes
quotation text from the executable specification under both quotation settings.

## Configuration

The service checks all size and count limits at startup. Each must be a positive integer.

Run one portal process per data directory. Planning uses the local registry.
The builder runs on the portal host even when another host performed segmentation.
Its Python environment needs NumPy, SciPy, nibabel, pydicom, SimpleITK,
OpenCV (`cv2`) and rt-utils (`rt_utils`), with access to the application,
schemas and job directory. The container image includes these packages. On a portal
installed from `requirements.txt` alone, add them or set `TARGET_PYTHON` to an
environment that has them.

| Variable | Default | Meaning |
| --- | --- | --- |
| `TARGET_PYTHON` | `PORTAL_PYTHON`, else `LOCAL_PYTHON` or the portal interpreter | Python executable for the builder and converter |
| `TARGET_MAX_RTSTRUCT_BYTES` | 52428800 | Maximum supplied RTSTRUCT size in bytes during upload |
| `TARGET_MAX_FACTS_BYTES` | 262144 | Maximum JSON facts body or multipart facts part in bytes. Larger requests return 413. |
| `TARGET_MAX_LOG_BYTES` | 1048576 | Keep the beginning and end of longer logs with a marker between them. |
| `TARGET_MAX_QUEUE` | 20 | Waiting CPU builds across all jobs. A full queue returns 429. |
| `TARGET_WORKERS` | 1 | Concurrent CPU builds in submission order. Minimum 1. |
| `TARGET_TIMEOUT_SECONDS` | 1800 | Finite positive subprocess time in seconds, capped by remaining job retention |
| `TARGET_MAX_BUILDS_PER_JOB` | 20 | At capacity, remove the oldest finished build. If all slots are active, creation returns 409. |
| `TARGET_SHOW_QUOTES` | 0 | Set to 1 to include guideline quotations and quoted clauses in responses and downloads. Needs the private quotation texts. |
| `GUIDELINE_QUOTES_DIR` | `guidelines/quotes` | Directory of the [private quotation texts](guideline-protocols.md#private-quotation-texts). Optional. |

## Privacy and quotations

Use only protocol choices, booleans, documented parameter selections and
structured declarations. Use evidence identifiers for both kinds of `basis`.
Keep patient identifiers and free text out of the request. Treat facts,
plans and downloads as patient-related data. Restrict access to authorized
users and protect client output, including the printed plan.

The portal stores submitted facts only inside the build directory. They stay
out of job metadata, logs, segmentation packages and remote workers.
The released files contain no guideline quotations, only their fingerprints.
The texts stay in a private directory that is never published. Without them
the portal plans and builds in the same way and shows no quotation. With them
the stored plan retains quotations, and by default the portal omits them from
responses and downloads pending a licensing decision. Set `TARGET_SHOW_QUOTES=1`
only where the readers may see the publishers' text. Citations retain source,
rule ID and locator. The switch also applies to later downloads of existing
builds. See [retention and deletion](OPERATIONS.md#guideline-target-builds).

Clinician-facing output names the section, table or figure of the paper rather
than a saved text file and line number. The maps from saved text lines to those
labels live in `guidelines/source_sections/`, one JSON file per saved text. A
new protocol citing a new saved text needs a map there, and
`tests/test_source_sections.py` fails without one. Citations show this label as
`place`; the saved-file `locator` stays in the data for review.
