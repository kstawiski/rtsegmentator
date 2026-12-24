# Guideline sources and updates

Use the registry to see which references cover a target or organ at risk, when the literature was checked and which decisions remain open. A current record identifies a bibliographic reference for review. The registry contains no contouring rules and gives no clinical approval.

## Coverage

| Topic ID | Volumes |
| --- | --- |
| `prostate-intact` | Prostate and seminal vesicles |
| `prostate-bed` | Postoperative prostate bed |
| `prostate-recurrence` | Macroscopic local recurrence after prostatectomy or radiotherapy |
| `prostate-nodes` | Pelvic nodes in intact and postoperative disease, including para-aortic extension |
| `bladder-directed` | Bladder, focal tumour and postoperative bed |
| `bladder-nodes` | Elective pelvic nodes with bladder preservation or after cystectomy |
| `rectum-ctv` | Preoperative and postoperative clinical target volumes and subsites |
| `rectum-gtv` | Gross tumour and boost volumes |
| `rectum-recurrence` | Locally recurrent rectal cancer |
| `pelvic-oar` | Pelvic organs at risk, including urinary structures |

## PubMed searches

Each topic in `guidelines/topics.json` has three searches. The first uses title terms. The second combines site and volume terms in titles or abstracts with radiotherapy text or MeSH indexing. Publication types and title terms identify guidance. PubMed accepts `Consensus Development Conference*[pt]` and `"Consensus Statement"[pt]` in the second search.

The third search also finds guidelines and consensus statements that omit contouring terms. It does not require a society name. The prostate searches include bed boundaries, salvage treatment, recurrence, nodal disease and oligometastases. The bladder searches include MIBC (muscle-invasive bladder cancer). The rectal searches include mesorectal target volumes. The organ search includes guidance across tumour sites and named pelvic structures.

The searches also cover planning and delivery guidance. A hit can concern a different setting. Screening determines which topics a retained source covers. PubMed issue dates determine publication years, including issues assigned in advance.

`guidelines/sources.json` holds one record per document. Record IDs stay fixed when PubMed assigns a PMID later. The watch checks a DOI-only record in Crossref and looks for its PMID in PubMed. For a PubMed book, the journal field holds the collection or book title. The index retains screened exclusions to prevent repeat work. For the Dutch national lateral compartment guideline, see Appendix E1 of [PMID 39971233](https://pubmed.ncbi.nlm.nih.gov/39971233/). The record is current because the appendix contains the guideline. The study evaluates variation.

## Check and ingest

Run these commands from the repository root. Use the same data directory throughout. Each command accepts `--data DIR` in place of `guidelines/`.

```sh
python guideline_watch.py validate
python guideline_watch.py check --output watch-output
python guideline_watch.py ingest --report watch-output
python guideline_watch.py status --report watch-output
```

`check` writes only `watch_report.md` and `watch_report.json` in the output directory. Read the Markdown report first for retractions and withdrawals. Exit code 0 means retrieval succeeded. Screening remains a separate step.

Keep each report until you finish reviewing it. Supply its directory or JSON file to commands that take `--report`. Only `ingest` transfers search results and checks into the index. It adds candidates and missing identifiers, records successful checks and flags new corrections. A candidate inherits each topic whose search returned its PMID. The history names the search and the topic loses its screening date. The report lists current, superseded and screened-out hits under **Indexed under other topics** when they lack the searching topic. These hits leave document decisions intact.

Reports carry the UTC start time of the check. Ingest them in order, including reports that share a page or automatic document. Ingestion rejects an older report or a different report with the same timestamp before writing anything. Replaying the latest report is safe. A report with only a date can seed a topic with no prior report or replay its own digest. Its time is midnight UTC. For a different legacy report, run a new check.

The index retains changed document and page alerts across failed or missing fetches. Acceptance requires the latest ingested check for the item. A newer successful observation matching the accepted state also clears the alert. A new page still needs its first baseline. Clearing an alert does not record a topic check.

A Crossref 404 triggers a registration agency lookup at doi.org. If another agency holds the DOI, `ingest` saves its name and the status `not_registered_here` under `crossref`. PubMed can supply notices for a record with a PMID. A current record at another agency needs a PMID or a document watch, which can be manual. Without either, the check is incomplete. A later successful Crossref lookup clears the agency exception. A 404 for a Crossref DOI, a failed agency lookup or another unresolved HTTP error leaves the report incomplete.

Use `--topic prostate-bed` to check one topic. For a quick look, `--since 2026-12-01` limits searches by inclusive PubMed entry date. You can ingest partial results. Recording requires a complete full-history run to capture later changes in indexing.

## Screen documents

Choose the command for your decision. Use the record ID in `sources.json`. A unique `--pmid` can stand in for `--id` on `screen`, `show`, `withdraw`, `review-correction`, `accept-document` and `confirm-document`. For a broad hit, choose the topics it covers. `--topics` replaces the list and is required for promotion.

```sh
python guideline_watch.py screen --id "$ID" --decision screened_out --reason "$REASON"
python guideline_watch.py screen --id "$ID" --decision candidate --reason "$REASON"
python guideline_watch.py screen --id "$ID" --decision current --topics prostate-bed \
  --document-type guideline --issuing-body "$BODY" --reason "$REASON"
python guideline_watch.py retopic --id "$ID" --topics prostate-bed,prostate-nodes --reason "$REASON"
python guideline_watch.py supersede --old "$OLD" --new "$NEW" --reason "$REASON"
```

Reopen an exclusion as a candidate before promoting it. A current source needs a document type of `guideline`, `consensus atlas`, `recommendation`, `clinical protocol` or `trial protocol`. Use `clinical protocol` for an institution’s or national programme’s treatment protocol. Supply the issuing body when supported. Retain parallel references separately.

Use `retopic` for a current, candidate or screened-out record. It refuses empty, unknown, repeated or unchanged topics. A topic change through `retopic` or `screen --topics` stores the previous list, date and reason in `topic_history` and clears screening for both lists. Only current records appear in `current_sources`.

On promotion, repeat `--supersedes ID` for each current source replaced. For indexed editions, `supersede` links a current, candidate or superseded record to a current or superseded replacement. A replacement for a current source must cover every topic of the earlier source. Keep earlier links when inserting an intermediate edition. Validation rejects cycles and broken reciprocal links. The replacements together must cover the earlier record’s topics. A topic edit that breaks coverage fails.

### Reassess a decision or update metadata

```sh
python guideline_watch.py reassess --id "$ID" --decision candidate --reason "$REASON"
python guideline_watch.py annotate --id "$ID" --year "$YEAR" --issuing-body "$BODY" --note "$NOTE"
python guideline_watch.py screen --id "$ID" --decision screened_out --reword --reason "$REASON"
```

Each edit requires a nonempty note or reason. The record’s `history` retains the previous values, date and reason.

- `reassess` moves a current record to `candidate` or `screened_out`. It removes the record from current coverage and clears screening for the former current topics. Optional `--topics` replaces the topic list with a history entry. A candidate also resets screening on the assigned topics. The command names and refuses any earlier records that would lose their only replacement for a topic. Otherwise it removes the old replacement links.
- `annotate` changes one or more of `--document-type`, `--issuing-body` and `--year` for a current, candidate or screened-out record. It refuses an unchanged entry or invalid metadata.
- `screen --decision screened_out --reword` replaces only the reason for an existing exclusion. It refuses a status change, topic assignment, replacement link or metadata edit.

When two PMIDs share one DOI, the report names both. New candidates keep the disputed DOI in `shared_doi` and use their PMIDs for identity. Crossref checks still use that DOI.

## Review notices and links

Ingestion matches forward notices by PMID or complete DOI within a family. Errata, corrections and corrigenda form one family. Retractions, expressions of concern and updates each have their own family. The match ignores case and recognises bracketed DOIs and Crossref relations. Reverse links stay separate. An existing review and the PubMed citation survive a match.

`show` numbers corrections from 1. `review-correction` refuses an absent number. Reviewing the same notice again replaces the note and keeps the earlier review in history. Review notices on current documents before recording a topic. `withdraw` accepts only a current or candidate record. It prints the earlier records left without a replacement. Both records’ topics then carry `replacement_withdrawn`.

```sh
python guideline_watch.py show --id "$ID"
python guideline_watch.py review-correction --id "$ID" --correction 1 --note "$NOTE"
python guideline_watch.py withdraw --id "$ID" --reason "$REASON"
python guideline_watch.py accept-pages --report watch-output --page "$URL" --note "$NOTE"
```

To watch a new index, register its URL before running the check.

```sh
python guideline_watch.py add-page --page "$URL" --topics bladder-directed,bladder-nodes
python guideline_watch.py check --output watch-output
python guideline_watch.py ingest --report watch-output
python guideline_watch.py accept-pages --report watch-output --page "$URL" --note "$NOTE"
```

A first fetch has no baseline. `validate` reports the missing snapshot, while other commands remain available. The topic carries `index_pages_changed` with the URL until the page has a baseline and the topic check is recorded. Review all added and removed links. A page may show a menu after losing its guideline list.

`accept-pages` requires a watched URL, a successful fetch and a nonempty note. Repeat `--page` to accept several pages. It stores links, date and note in `guidelines/index_snapshots/`. It refuses an empty filtered list unless you also supply `--allow-empty`. This exception cannot override a fetch error. A later nonempty acceptance removes the exception.

To inspect only a new page, run `check-page --page "$URL" --output first-fetch` after `add-page`. It writes a JSON report for `accept-pages --report first-fetch --page "$URL" --note "$NOTE"`. It cannot advance a topic, replace a baseline or override an ingested page change. Use it before ingesting the first topic check of that page. `remove-page --page "$URL"` removes the URL from all topics, clears their screening dates and deletes its snapshot. It refuses an unwatched URL or removal of a topic’s last page.

Comparison ignores URL fragments, paths starting with `/cdn-cgi/` and query parameters `state` and `nonce`. On first acceptance, repeat `--ignore-pattern REGEX` to exclude matching target URLs. Later checks use the stored patterns. For XML sitemaps the watch reads each URL and its modification date when present. HTML links do not reveal changes behind a stable URL. Use a document watch for those changes.

## Add documents

For a missed citation, use `add --pmid "$PMID"` or `add --doi "$DOI"` with `--topics` and `--note`. PubMed or Crossref supplies the metadata. Each addition starts as a candidate.

```sh
python guideline_watch.py add --url "$URL" --title "$TITLE" --issuing-body "$BODY" \
  --year "$YEAR" --version "$VERSION" --topics prostate-bed --watch auto --note "$NOTE"
python guideline_watch.py accept-document --id "$ID" --report watch-output --note "$NOTE"
python guideline_watch.py confirm-document --id "$ID" --note "$NOTE"
```

Automatic checks compare the SHA-256 digest of visible text after normalising whitespace. PDFs need extractable text and `pdftotext`. With `--version-pattern REGEX` the watch compares the first match instead. Add `--revision-pattern REGEX` to compare a SHA-256 digest of all full revision matches in order. Either change triggers `document_changed`. A pattern that fails to match nonempty text leaves the check incomplete. Revision tracking requires a version pattern and an automatic watch.

```sh
python guideline_watch.py set-patterns --id "$ID" --version-pattern "$VERSION_RE" --revision-pattern "$REVISION_RE"
python guideline_watch.py check --output watch-output
python guideline_watch.py ingest --report watch-output
python guideline_watch.py accept-document --id "$ID" --report watch-output --note "$NOTE"
```

`set-patterns` replaces both patterns on an automatic document. Omit the revision pattern to monitor the version alone. It clears the baseline and requires acceptance. `accept-document` refuses failed checks or a different URL, watch mode or pattern. Read the document before acceptance. If the guidance changes, add the new edition and link it to its predecessor.

Use `--watch manual` when plain HTTP cannot retrieve the document. After reading it, use `confirm-document` to date the check. This command refuses automatic documents. Ingestion never renews a manual confirmation.

## Record a check

```sh
python guideline_watch.py record-check --topic prostate-bed --report watch-output
python guideline_watch.py status --today 2026-12-15 --max-age-days 90
```

Record each topic against its latest ingested report. Rerun the full check and ingest again if the strategies changed or a current source or page was missed. Resolve all candidates, unreviewed notices on current sources, withdrawn replacements and page or document changes first. Any candidate hit from the topic’s searches blocks recording even if its topic list has since changed. Confirm any overdue manual documents.

Recording sets both dates to the report date and saves digests of the strategies and page list. It refuses future dates and dates before the last check. New candidates and changes to current coverage clear the screening date.

## Currency in Python

```python
from datetime import date
from guideline_registry import currency_state

topics = currency_state(date.today(), 90)
```

`status` returns the same data. Both interfaces validate index records and snapshots. They allow missing baselines and report the affected URLs. The age limit must be nonnegative. `stale` flags a missing check, an age over the limit or a clock before the last check. `up_to_date` requires an empty `attention` list. `detail` gives record IDs, URLs or strategy names. Where an older check lacks individual hashes or a previous page list, the detail lists all current entries for review. Candidate counts come from the index.

Without a report, or for a topic outside its scope, `report_date` and `report_complete` are unset. For a covered topic, a digest different from the latest ingested report adds `report_not_ingested`. Failed retrieval or incomplete coverage against current strategies, sources and pages sets `report_complete` to false and adds `report_incomplete`. Either code prevents an up-to-date result.

## Watched pages

All topics track RCR clinical oncology publications. Prostate and bladder topics also track the EAU and FROGG pages. Prostate topics include EORTC. Rectal topics include the Dutch colorectal guideline. Prostate and rectal topics include PTCOG.

The [NRG genitourinary](https://www.nrgoncology.org/ciro-genitourinary) index covers prostate and bladder topics. The [NRG gastrointestinal](https://www.nrgoncology.org/ciro-gastrointestinal) index covers rectal topics. Both contribute links for pelvic organs at risk.

The watch reads links in the returned HTML. ESTRO and ESMO require JavaScript to display their guideline lists. ASTRO returns HTTP 403. The watch searches PubMed for these societies’ publications. The Dutch bladder guideline URLs tested returned HTTP 404.

Prostate, bladder and rectal topics track the NCCN disease guidelines and Swedish RCC care programmes. Bladder and rectal topics also track RCR consensus statements. Rectal topics include Danish DCCG guidelines. Prostate topics include the Dutch prostate guideline and Danish DAPROCA guidance. The Danish national sitemap lists active DAPROCA guideline pages under `/selskaber/daproca-`. The old DAPROCA home page links to obsolete DMCG addresses.

## Limits and maintenance

The [SFRO RecoRad page](https://www.sfro.fr/ressources/recorad) links to journal issues and a separate site. It exposes no individual pelvic guideline links. The dedicated site and sitemap returned HTTP 401. The watch relies on PubMed for these publications. The Swedish RCC page exposes direct programme links in the returned HTML.

The RCR publication list is paginated. The rectal IMRT document watch checks the dated PDF. A different PDF published at a new address may escape that check. The NRG genitourinary link labelled “Bladder Atlas” points to a logo. The bladder protocol template is a separate link.

The eviQ site answers only from some countries. From elsewhere its requests time out and the run is incomplete. The watch honours the standard `HTTPS_PROXY` and `HTTP_PROXY` variables, so set them to a proxy in a permitted country before `check`.

The watch spaces requests at least 350 ms apart and reads the optional `NCBI_API_KEY`. A PubMed `ErrorList` fails a strategy even alongside hits. Read PubMed's message in the report. Split searches exceeding 9,999 hits. Truncation, missing citations and failed lookups also make a run incomplete with exit code 1.

`validate` checks both version 1.0 schemas, identifiers, topic membership, current coverage, reciprocal links, snapshots and correction fields. Refresh recorded fixtures when searches change. Check the PubMed translation in each fixture. The topic ID names the first search fixture. The second uses `-broad` and the third uses `-society`. `recall.json` lists the PMIDs and topics used to test recall. Run `python -m pytest tests/test_guideline_*.py -q` offline.
