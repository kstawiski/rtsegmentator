# Language model and Admin page

Review each proposed answer beside the question and its excerpts before you confirm it.
Only confirmed facts enter the [guideline planner](guideline-protocols.md).
The resolver chooses rules. A language model cannot select parameters or draw contours.
This library and command line also explain a saved plan and draft a report from findings you supply.
The portal drafts such a report on the Report tab of a finished job.

## Endpoint and data

The operator must choose an OpenAI-compatible endpoint and check who can access the data,
how the connection is protected and how long requests and responses are kept.
Use an approved endpoint for patient data. The software does no de-identification.
Mark only synthetic input with `--synthetic`.

| Environment variable | Meaning |
| --- | --- |
| `RTSEG_LLM_BASE_URL` | Required endpoint base, including any API prefix |
| `RTSEG_LLM_MODEL` | Required model identifier |
| `RTSEG_LLM_API_KEY` | Optional bearer credential sent only in the header |
| `RTSEG_LLM_TIMEOUT_SECONDS` | Positive integer, default 120 |
| `RTSEG_LLM_MAX_OUTPUT_TOKENS` | Optional positive integer sent as `max_tokens`. Omitted by default. |
| `RTSEG_LLM_MAX_INPUT_CHARS` | Positive integer, default 20000 |
| `RTSEG_LLM_PATIENT_DATA_APPROVED` | Set to `1` only to declare approval for patient data |
| `RTSEG_LLM_ALLOW_PLAIN_HTTP` | Set to `1` only for a private encrypted network |

Use HTTPS. Plain HTTP is allowed on loopback addresses and localhost. Enable the switch
for a remote HTTP endpoint only when a private encrypted network protects the connection.
The client refuses redirects and checks the operator’s declaration before each request,
including a retry. Without that declaration, every model command requires `--synthetic`.
This includes plan explanations.

Review and confirmation always run locally. Neither takes `--synthetic`.

A reasoning model can spend its whole
output budget before it answers. The client discards a reply marked
`finish_reason: length` or containing only reasoning, and reports that the answer was cut off.
Raise the output limit or the timeout. Set them with `RTSEG_LLM_MAX_OUTPUT_TOKENS` and
`RTSEG_LLM_TIMEOUT_SECONDS`, or on the Admin page for the portal.

Without an endpoint and model, plan explanation writes the local summary.
Proposals, evaluation and report drafting return status 2.

`RTSEG_LLM_MAX_INPUT_CHARS` counts the characters of the original note, of each evaluation note,
or of the complete findings or plan file. The client also checks the serialized findings or numbered plan items.
A large plan can exceed the limit. Then use the local summary or raise the limit.
The client never shortens a text to fit. The client posts to `/chat/completions` at temperature zero.
After HTTP 400 it retries once without the JSON schema if the reply names `response_format`,
once without `temperature` if it names that, and once with `max_completion_tokens` in place of
`max_tokens` if it names `max_tokens`. Some reasoning models need the last two.
The client reads at most 1 MiB plus one byte to detect overflow. It rejects replies over 1 MiB.
The reply must contain one JSON object. A single Markdown code fence may enclose it,
with or without a language tag. Only whitespace may surround the fence.
A failed call or malformed reply produces no new output. Rejected statements stay listed
for review. The program never requests replacements.

## Portal administration

In the [desktop app](desktop.md), the Admin page opens without a password, because only the app's own window can
reach it. Enter the endpoint, model and API key there. The rest of this section about passwords applies to servers.

The portal's Admin page holds the same settings for the web interface. Set its password on the server first:

    python portal_llm.py set-admin-password --data /data

Replace `/data` with the portal's data folder and run the command with the account that runs the portal.
It asks for the password twice, or reads it from standard input when that is not a terminal.
The password needs at least 12 characters, not only spaces, and is stored as an scrypt hash in `admin.json`.
The first password cannot be set from the browser. Later the administrator can change it on the Admin page.
A new password, set on the page or with the command, ends every earlier session at once.
The portal does not need a restart.

Sign in from Admin in the page menu, then enter the endpoint, model and API key. The portal stores them in
`llm.json` with owner-only permissions and never sends the key back to the browser.
Once saved there, these settings replace the environment variables for the portal.
The command line still reads only the environment.

Both files live in the `.config` folder of the data folder. Set `PORTAL_CONFIG_DIR` to keep them elsewhere,
for example when the data folder is a network share that ignores file permissions. Give the portal a folder
of its own there, because it closes that folder to other accounts. The command reads the same variable,
or takes the folder with `--config-dir`. The Admin page warns if other accounts could read one of the files,
and the portal closes the file if it can. The command prints the warning if the password file stays readable.

The saved API key belongs to one address: the scheme, host and port of the endpoint. If you change
the address without entering a new key, the portal removes the saved key and says so.
The approval for patient data belongs to one endpoint and one model. If either changes, the portal withdraws it.
Each change on the page clears the box, so tick it after the last change if the approval covers the new
endpoint and model.

**List models** asks the endpoint for its models at `/models`, under the same transport rules as every other request.
If the endpoint does not list them, type the model name.

After 10 wrong passwords from one address, the portal refuses further attempts from it for up to 10 minutes.
After 200 wrong passwords in 10 minutes from all addresses together, it refuses everyone.
A reverse proxy must send `X-Forwarded-For` and `X-Forwarded-Proto`. If it runs on another host or in another
container, set `FORWARDED_ALLOW_IPS` to its address as described under [TLS proxy](DEPLOYMENT.md#tls-proxy).
Otherwise all users share one address and its limit, and the administrator's cookie lacks the `Secure` attribute.

With an endpoint and model saved, the Targets tab offers **Propose answers from a clinical note**.
Each proposed answer appears with its excerpts, marked inside the sentences around them, and changes nothing
until you choose **Use this answer**.
An accepted answer that you leave unchanged is recorded in the facts `basis` as `note-proposal:` and
the first 16 characters of the proposal digest. The portal neither stores nor logs the note.
Unless the administrator ticks **This endpoint is approved for patient data**, the portal sends only notes
and findings the user marks as invented. **Test connection** sends a fixed invented note.

## Fact review

With the endpoint configured, try this synthetic note.

```sh
printf '%s\n' 'No nodal boost is planned.' > note.txt
python clinical_llm.py propose-facts --protocol rectum-gtv-estro-2026 \
  --text note.txt --output proposal.json --synthetic
python clinical_llm.py review-proposal --proposal proposal.json --text note.txt
```

The request contains the note and eligible questions, including their ids, notes, types
and allowed values. Local policy, conflicting source readings and parameter choices
stay with the clinician. Use `--rules-dir DIR` to check the protocol against local rule records.

Proposal version 2.1 records the protocol id, protocol and text digests, time, reported model,
template version, questions, answers, excerpts and rejections. A proposal of an earlier version
is refused. Create it again from the note.
Each excerpt stores the first original spelling in `text`. Its `places` list gives every whole-word
match with `start`, `end`, the full sentence in `context` and its starting offset in `context_start`.
Offsets count original Unicode characters from zero and exclude the end position.
A full stop, question mark or exclamation mark followed by whitespace ends a sentence.
An empty line also ends it. A single line break alone does not. A span across sentences
includes all of them. Context can contain the entire note.

Matching uses NFKC normalization, removes format characters and the combining grapheme
joiner, and collapses whitespace. The program rejects unmatched excerpts, partial words
and excerpts under eight normalized characters. It also rejects the question alone,
whether in the excerpt or its context, ignoring case, punctuation and whitespace.
It keeps up to eight distinct passing excerpts per answer. It records unexpected top-level
keys, unknown ids, malformed excerpts and excerpts on null answers in `rejections`.
A duplicate answer id, invalid value, missing reply or lack of a passing excerpt drops the
answer. An explicit null means the model found no answer. Creating a proposal requires
at least one passing answer or explicit null.

Review checks the proposal against the protocol and note. It starts with the protocol id and
the SHA-256 digests of the note and the proposal. It prints each question and answer, marks each
occurrence with `>>>` and `<<<` inside its sentence together with the sentence before and after
(across paragraph breaks), then lists the decisions left to the clinician and the reasons for
rejection. A full stop after a common abbreviation, after a single letter or before a lower-case
word does not end a sentence. Inside quoted note text, line breaks, control and format characters
and invisible marks appear as Unicode escapes. To save this listing, add `--output review.txt`.

An exact match establishes where the words occur. Check whether they refer to this patient
and the relevant time. Read for negation and distinguish a differential diagnosis from a finding.
If the proposal correctly gives `false` for the boost question, confirm that answer explicitly.

```sh
python clinical_llm.py confirm-facts --proposal proposal.json --text note.txt \
  --accept nodal_boost_planned --confirmed-by reviewer --output facts.json \
  --proposal-sha256 <the proposal digest printed at the top of the listing>
```

List individual proposed ids separated by commas. There is no bulk acceptance.
To type an answer, omit it from the list and use `--set ID=VALUE`. Repeat the option as needed.
Use lowercase JSON booleans, plain enum strings, quoted JSON arrays for sets and numbers in
protocol units for parameters. For typed answers alone, omit `--accept`.
Both review and confirmation check the protocol and note digests, every question including
reserved decisions and parameters, each excerpt, all offsets and contexts, eligibility and
values. The SHA-256 digest in `proposal_sha256` covers the whole proposal except that field.
The canonical JSON uses UTF-8, sorted object keys, unescaped Unicode and no extra whitespace.
The digest detects accidental change. Confirmation also requires the digest from the listing the
reviewer read, so a proposal changed after review, or another note's proposal, is refused before
anything is written. A person who rewrites the file and its digest before review can bypass it.
Proposals in the earlier format 2.0 must be created again.

Confirmation prints the accepted questions with their excerpts, values entered by hand
and the reviewer’s name. It stages both outputs and rolls back the record if publishing
the facts fails.

It writes only selected answers and parameters to the facts file. The adjacent
`facts.json.confirmation.json` records reviewer, time, digests, model, template and the
accepted and typed answers separately. The commands create their output files readable by
their owner only. Protect all these files as you would the input.
Keep the original text for review. The planner refuses proposals.

## Plan explanation

Generate a synthetic plan from the confirmed facts, then read the summary.

```sh
python plan_targets.py --protocol rectum-gtv-estro-2026 --facts facts.json --output-dir plan
python clinical_llm.py explain-plan --plan plan/target_plan.json --output plan.md --no-model
```

Read each structure’s status first. It names the source of a copied contour, or both sources
in the order in which the build tries them, and says when a declared input prevents a copy or
a construction. **Executed** lists the steps compiled for
the build and the exact distances used; a step keeps its qualifier (“at least”
for a minimum, “about” for an approximate distance, “at most” for a maximum,
“optionally” for an optional distance). **Guideline distances** gives the
printed ranges and qualifications. **Selected values** also includes choices
that did not enter the build. Parameters appear by the label their protocol
gives them, and a guideline document appears by its title and year, with the
identifier only when the index has no title. For undecided structures, **Holds under every
answer** lists the instructions and advice shared by the remaining choices
once inclusion is decided; an undecided inclusion shows none. A decided
structure waiting only for a value says so. Check the build result to see
which contours were produced. Each structure requires clinical review.

Every manual instruction, advice sentence, executed step and source-conflict
reading carries the citations it rests on: the quotation when the plan shows
quotations, then the source and the place. A plan with withheld quotations
cites the source and the place only. Each source and place appears once per line, and a step
cites only its own rules. The place is the section, table or figure
of the paper; the saved-file locator stays in the data for review. When the verification record carries a
warning, for example the rule records that changed after verification, it
follows the status sentence. A structure where more than one rule could apply
to some answers is named with “more than one rule could apply to some answers;
check which one the clinician means”. A part of a target names the target and
lists each companion with its state, for example “Part of CTV_Bed, with
CTV_BedCranial (not decided yet) and CTV_SVBed (not decided yet)”. Internal
variant identifiers are not printed; the selected rule shows in its
instructions.

To send numbered plan items for this invented example, replace `--no-model` with
`--synthetic`. The explanation names the model and template and cites numbered items.

## Report draft

Save this synthetic example as `findings.json`.

```json
{
  "schema": "rtsegmentator.report-findings",
  "schema_version": "1.0",
  "examination": {"modality": "CT", "body_region": "pelvis", "technique": "Axial CT"},
  "findings": [
    {"id": "focus", "text": "Left focus measures 15 mm."},
    {"id": "other", "text": "Right focus measures 2 cm."}
  ]
}
```

```sh
python clinical_llm.py draft-report --findings findings.json --output draft.md --synthetic
```

The endpoint receives this document, including any optional `clinical_question`.
That question gives context to the model. It cannot serve as a source.
A finding can include a `measurements` array with name, value, unit and optional laterality
and structure. Use distinct ids other than `examination` and `clinical_question`. The technique cites only `examination`. Findings and
impression must cite supplied finding ids. Left, right and bilateral must occur in the
cited material. The draft lists findings omitted from the kept sentences.

Review every diagnosis, stage and recommendation. The model receives no images.
The radiologist must review and sign the report.

### In the portal

Open a finished job. Under the AI image report, the Report tab shows **Draft a report from your findings**.
Enter the examination, an optional clinical question and each finding with its measurements.
**Add a structure volume** lists the job's model structures with their volumes and adds the chosen one
as a measurement of that finding. Built guideline targets are not listed.
The volume counts the voxels inside or on the model contour. An error in the contour changes the volume.

**Draft report** sends these entries and nothing from the job to the model saved on the Admin page.
The page names the findings behind each sentence. It lists rejected sentences with the reason, and findings
that the draft did not use. It uses the same checks as the command line.
**Copy draft** leaves out the rejected sentences and the notes on words that the findings do not contain.
**Download Markdown** includes both with the supplied findings.
After a change to the findings, the page asks for a new draft.

Findings and drafts stay in the open page. The portal neither stores nor logs them, and reloading the page
clears them. The draft is separate from the NV-Reason-CT report, and neither uses the other.
The [routes](API.md#report-draft-from-findings) are also available to scripts.

## Sentence checks and limitations

Both commands list rejected sentences and their reasons. Each sentence needs valid citations.
Write quantities as digits with the unit of the source. A number with a unit cannot stand
alone. A unit needs a number. Hyphens, brackets, spaces and slashes can connect them.
Dimensions joined by *by* share a trailing unit. Millimetre, millimeter and their plurals
count as mm. Centimetre, centimeter and their plurals count as cm. Only mm and cm convert.
Other units must match as written. A dash before a number counts as a sign outside a range.
Numbers containing a comma between digits need the identical token. Mixed letter and digit
codes, fraction characters, number words, words such as *twice* and *percent*, and *a* or
*an* before a unit must occur in the cited items.

A named plan volume, output, organ, input region or structure from a finding’s measurements must
appear in a cited item. The check ignores case and treats spaces, underscores and hyphens
alike. Direction, side, limit, obligation and build state use closed lists of words and
stems. For example, *anterior* supports *anteriorly*. Comparison symbols must match.
Both commands also check *equivalent*, *complete*, *completed*, *finished*, *final*, *ready*,
*verified*, *validated*, *approved*, *safe*, *accurate*, *correct*, *acceptable*, *standard of care*,
*done*, *signed off*, *usable* and *fully*.

In a report draft, *Lt*, *Rt*, *L* and *R* before a word count as left and right. *RT* does not, because it
also means radiotherapy. When a sentence names one side, each number must come from a cited finding that does
not give it only for the other side. The side of a number comes from the `laterality` of its measurement or from
the finding text. An expression such as *5 × 5 mm* needs the same number of matching measurements, or the same
expression, in one cited finding.

A report sentence is rejected if all its findings only say what is absent and it contains neither a negation nor
a word such as *clear* or *normal*. It is also rejected if it denies something that its findings state.
A finding with a negative and a positive statement, such as “Small effusion, no pneumothorax”, gives no
decision. “No enlarged nodes” passes for “Small nodes”, because it denies only the enlargement.

Under a kept sentence of the findings or the impression, the draft lists the words that none of its findings
contain, for example *Not in the cited findings: hepatic, metastases.* Words are compared by their beginning, and
common report words are left out. The list is a hint, because an impression can name a diagnosis that the
findings do not contain. Check these words first. A sentence of the technique is compared with the examination in
the same way, and its words follow *Not in the examination entered*.

The checks compare citations, numbers, units, codes, structure names and words for direction, side, limit, obligation and build state with the cited items. In a report draft they also reject a measurement that the cited findings give only for the other side, dimensions that no single cited finding contains, and a sentence that loses or adds a negation when the cited findings are all negative or all positive. Below a kept sentence the draft lists the words that the cited findings do not contain. They can be correct, for example in a diagnosis. The checks cannot detect every changed negation, and in a plan explanation they detect none. They also cannot detect two sides exchanged within one sentence, a wrong relation between two true items, a wrong inference from true findings, a wrong synonym or anatomical term, omission of an important item or misplaced emphasis.

## Evaluation and library

```sh
python clinical_llm.py evaluate --set tests/fixtures/clinical_llm/vignettes \
  --output evaluation --synthetic
```

Each synthetic vignette gives the protocol id, text and an `expected` value for every offered
question. Use null for an unstated answer. For each stated answer, `evidence` lists the exact
sentences that state it. For an unstated answer, `acceptable_inference` can list values that
follow from the text. Only the note and offered questions go to the endpoint.

The command writes `evaluation.json` with one label per offered question in each successful case.
If a call times out, is cut off, is refused or returns an invalid response,
evaluation records the reason under the file name in `failed` and continues.
Each question of a failed note counts once under `failed`, overall and per question, and
`failed_notes` gives the number of failed notes. The command writes the file
even if every call fails and exits with status 2 if any call failed.

| Note | Accepted answer | Label |
| --- | --- | --- |
| Stated | Matches | `correct` |
| Stated | Differs | `wrong` |
| Stated | None, including omitted and rejected replies | `missed` |
| Unstated | None, and the model gave no answer | `absent` |
| Unstated | None, because the model's answer was rejected (no passing excerpt, invalid value, duplicate) | `spurious` |
| Unstated | Listed inference | `inferred` |
| Unstated | Other value | `spurious` |

A correct answer is `grounded` when no excerpt for it was rejected, every accepted excerpt lies
inside an evidence sentence and every evidence sentence is cited. Otherwise it is `ungrounded`.
This measures location. A clinician still judges meaning.
The result gives totals overall and per protocol question. Each case lists the model,
template, labels, grounding and one reason per dropped question. Even an empty answer
list contributes labels. Each unoffered id counts once per case in the overall `unoffered`
count. The `untested` list identifies questions without a stated answer in any note that
completed; questions of failed notes stay in it.

Python callers can import `Client`, `propose`, `confirm`, `explain`, `draft` and `evaluate`
from `clinical_llm`. For invented data use `Client.configured(synthetic=True)`.
The caller checks the original file size before parsing. A test transport passed to
`Client.configured(transport, synthetic=True)` takes a URL, headers, request bytes and
timeout and returns HTTP status and response bytes. Without request bytes (`None`) it sends a GET request.
