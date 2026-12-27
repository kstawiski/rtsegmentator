# Changelog

## 1.3.0 — 2026-12-27

This release corrects models that gave wrong contours in versions 1.0.0 to 1.2.0. The next
section lists them. The portal now also warns if a model exchanges left and right, uploads
faster to network drives, and runs many models in their newest versions.

RTsegmentator is research software. Review every contour, target volume and report draft
against the source images. The export checks do not show that a contour is anatomically
or clinically correct.

### Do not use these earlier results

We compared how the portal prepares the images for each model with the program of its authors.
Then we tested the old and the new version on public images. **The models below could give wrong
contours in versions 1.0.0, 1.1.0 and 1.2.0.** The jobs ended without an error. Do not use such
contours. Run the job again with this version, unless the text says that the model is no longer
offered. The numbers are the overlap with reference contours (Dice: 0 is none, 1 is complete).
The [model ledger](https://kstawiski.github.io/rtsegmentator/external-models/) describes each test.

- **MOOSE lung lobes (`moose_clin_ct_lungs`):** the left and right lobes were exchanged. The error
  was in version 3.2.2 of the MOOSE program. The task now needs moosez 4.0.1 in the environment
  `envs/moose` and refuses version 3. The other MOOSE tasks did not have this error.
- **MedSAM2 (`medsam2_ct_lesion_prompted`) on CT that is not 512 x 512 pixels:** the contour was in
  the wrong place. In our test, 15 of 16 contours did not touch the target. The overlap is now 0.78
  in CTs of 768 x 768 pixels and 0.61 in CTs cut to 400 x 352 pixels. In CT of 512 x 512 pixels the
  place was right, but the portal kept only the largest part of the result. The lesion at the prompt
  could therefore be missing.
- **Medical-SAM2 (`medical_sam2_prompted_ct`):** the model received a wrong grey scale, and the
  portal could keep a wrong part of the result. With a box around an organ the overlap rose from
  0.41 to 0.81. Results with one click (0.41) and in tumours and lymph nodes are still poor. Use a
  box around one organ, and use another model for tumours and nodes. If the model draws nothing at
  the box or the points, the job now stops with a message.
- **Head and neck nodes on MRI (`cerr_mr_hn_nodule_smit`):** the model received a wrong grey scale.
  The overlap rose from 0.02 to 0.50 in ten patients.
- **Vertebrae (`myeloma_spine_verse20_early_ct`, `_stable_ct` and `_mm_ct`) on sagittal or coronal
  CT:** the contours were not usable. In our sagittal test images, the overlap rose from at most 0.08
  to at least 0.88. Axial CT was not affected.
- **Lymphoma target models (`isrt_ct_resunet`, `isrt_ct_segresnet` and `isrt_ct_swinunetr`):** they
  received the CT with a wrong voxel size, and only a box around the lungs. In three public CTs of
  children, 1% to 73% of the lymphoma lay inside their contours. Now it is 82% to 99%. On a CT with
  slices of 5 mm, the contours also included 165 to 1018 mL of breast tissue, and now none. The
  models now need a graphics card with 16 GB of memory instead of 24 GB.
- **Lymphoma in children (`pediatric_thoracic_lymphoma`):** the model received only a box around the
  lungs, so it could not draw disease in the neck or the abdomen. It now receives the whole CT.
- **Prostate zones from MONAI (`monai_prostate_anatomy_mr`):** the central gland could lie outside
  the prostate. In 32 MR images its mean overlap rose from 0.78 to 0.81, and in one of them from
  0.01 to 0.74. The peripheral zone stayed at 0.67.
- **FastSurfer (`fastsurfervinn_t1_mr`) on slices of 3 mm and more:** most structures were missing or
  wrong. All were drawn in our three test images, but coarsely. The overlap rose from 0.13 to 0.83
  for slices of 3 mm. In images longer than 256 mm in one direction, a part of the brain could also be
  missing, for example the lower cerebellum. The portal now cuts such images around the brain.
- **RANO 2.0 assist (`rano2_assist_t1c_mr`) on thick slices:** with slices of 5 mm, most of a tumour
  could be labelled as a resection cavity. The portal now aligns the head to the atlas first, as the
  authors require. The overlap of the enhancing tumour rose from 0.51 to 0.83.
- **MARS brainstem (`mars_brainstem_t1_mr`) on sagittal T1 images:** the medulla oblongata could be
  missing. Sagittal images now give the same contours as axial images.
- **SynthSeg (`synthseg_v1_brain`) on CT:** almost all structures were missing. With a repair, large
  parts were still missing in three of six CTs, so the portal now offers this model for MRI only.
- **MedLSAM (`medlsam_structseg_han_oars`):** the model received a wrong grey scale. After the
  repair, the spinal cord (mean overlap at most 0.17) and the mandible (at most 0.42) were still
  clearly wrong in eight CTs. The task is no longer offered.
- **MONAI whole brain (`monai_whole_brain_unest_mr`):** it drew labels in the air around the head. It
  needs a head that is aligned to a template, and the portal does not do this. The task is no longer
  offered.

### New checks of the results

- The portal compares the position of structures that have a left and a right partner. If a
  pair looks exchanged, the job page, the viewer and the result files say so. Nothing is
  deleted. [Validation](https://kstawiski.github.io/rtsegmentator/validation/) explains the
  rule and which structures it cannot check.
- Structures under 0.05 mL are now named with their volume. They can be false or real, so
  check them on the images.
- If one model of a job fails, you can now view and download the results of the models that had
  finished. Before, the job offered no results.
- If you retry a job from an earlier version, all its models run again, so no old contour stays in
  the result. A job with a model that is no longer offered for its images cannot be retried.
- The portal compares its version with the program files on a GPU worker. If they differ, it offers
  no model of that worker, sends it no waiting job and says what to do.
- The error of a failed job starts with the reason. Before, it could show only progress bars.
- Before a job starts, the page warns about missing slices and uneven slice distances, also in
  a paired CT or another input series. The job can still run.

### CT with a negative slice spacing

- Some CT, for example from Philips scanners, store the distance between slices as a negative
  number (tag 0018,0088). Earlier versions turned such an image upside down. Contouring jobs then
  stopped with an error at the end, so no wrong contours were saved. These images now work.
- The draft CT report did not have this check. If you made a report draft from such a CT with an
  earlier version, do not use it.

### Uploads and downloads

- Uploads to a data folder on a network drive are much faster. In our test, 179 CT images took
  39 seconds instead of about 6 minutes.
- An interrupted download of TotalSegmentator weights keeps the parts that are complete.
- Error messages for uploads and jobs use plain words.

### Models

- The portal now checks many more files of each model before it shows the model as ready. Before, a
  job could stop with an error after it had started.
  Some models combine several trained networks. If one of them is missing, the model is not
  ready. Before, it ran with the others and gave another result without a warning.
- The nnU-Net version 1 models, HD-BET and HippUnfold did not find the files that
  `rtseg-models` had downloaded for them. This is corrected.
- New task `urinary_oars_t2_mr` for T2 MRI: bladder, prostate, rectum, ureters, bladder
  trigone, bladder neck and three parts of the urethra. The trigone, the bladder neck and the
  part of the urethra inside the prostate overlap the whole bladder and prostate.
- New task `nninteractive_v2_prompted` with nnInteractive v2.0. It takes points or a box, as
  version 1.0 does. Each prompt corrects the mask of the prompts before it. In a large organ,
  one point can select only a vessel or a small part. The weights are for non-commercial use.
  `nninteractive_v1_prompted` still runs version 1.0.
- The four LN-Seg-FM models for visible lymph nodes in the head and neck can be downloaded.
  On a CT that also shows the chest and head, two of them marked places outside the neck.
  Delete such contours.
- The MONAI models use the newest versions of their files. The weights are the same, and
  our tests gave the same contours.
- VoxTell uses version 0.1.2 of its program. The weights are the same.
- Other model programs are at their newest versions: nnU-Net 2.8.1, lungmask 0.2.22,
  TotalSpineSeg 20261119, TPTBox 1.1.1 and GOUHFI 2.0.1. On public images, the models that we
  compared gave almost the same contours as before.
- The Spinal Cord Toolbox models use version 7.4. The spinal canal is now drawn completely on T1
  images. In one lumbar test image, version 7.3 named the vertebrae two levels too low, so check
  the level names in contours that you made with `sct_spine` before.
- The spinal cord and canal models can draw a small false contour on an image without a spinal
  cord, such as a prostate MRI. This was so with the earlier version too.
- The MOOSE tasks and DentalSegmentator now also run on virtual GPUs.
- Use DentalSegmentator only on images of the head. On a CT with the shoulders, it marked
  shoulder bones and the couch as skull, and parts of the clavicle as teeth. The portal now says so.
- LungTumorMask (`lungtumormask_ct`) now prepares the CT with the publisher's own functions. In ten
  public CTs the mean overlap was 0.56 before and 0.58 now: seven contours became better and three
  worse, and one tumour is now missed. Its result is a list of places to check, not a target volume.
  If the CT shows no lung, the job stops with an error. Before, it gave an empty result.
- The CERR rectal tumour model (`cerr_mr_rectum_gtv_smit`) now keeps only the largest part of its
  result, as the publisher does. Before, it could also mark parts of other organs.
- The heart model for cine MRI (`mnms_cardiac_cine_mr`) now runs all ten networks of its publisher.
  Before, it ran five. The mean overlap in ten patients rose from 0.87 to 0.89. Download the model
  again.
- The CERR lung organ model (`cerr_ct_lung_oar_mrrn`) now prepares and cleans the images as its
  publisher does. The overlap rose from 0.71 to 0.78 for the spinal cord and from 0.73 to 0.74 for
  the esophagus in six CTs.
- The CERR head and neck model (`cerr_ct_hn_smit`) now names its 16 structures. Before, they had
  numbers.
- MRAnnotator (`mrannotator_pelvis_prostate_mr`) named two structures wrongly. `FemoralHeads` is now
  `Femora_Upper`, and `Ilium` is now `Bone_Pelvic`. The contours are the same.
- SAT3D starts again. The files from `rtseg-models` did not work with version 1.2.0. With one click
  its results are weak: the mean overlap was 0.43 in four tumours and lymph nodes on CT. It now takes
  only CT, because its contours on MRI were not usable and PET was not tested. If the positive points
  lie too far apart for the part of the image that the model sees, the job stops with a message.
- MedSAM (`medsam_vit_b_box_2d`) uses the grey scale of its publisher. The mean overlap in four
  tumours and lymph nodes on CT rose from 0.74 to 0.84. In organs it did not change.
- The Raidionics models run with raidionicsseg 1.5.2.
- Medical-SAM3 stays on checkpoint 5. In our test on public images, the newer checkpoint 8 was
  better in large organs, but worse in lesions and lymph nodes.
- Two structures of `cads_open_557_brain_tissues` have the publisher's corrected names:
  `head_vessels` (before: `blood`) and `rectus_eye_muscles` (before: `head_muscles`). In
  `cads_research_557_brain_tissues`, the new names are `head vessels` and `rectus eye muscles`, with
  spaces.
- TotalSegmentator stays at version 2.18.0, the newest release. Version 3 is not released yet.
  We compared its preliminary version on public CT and MR images. The
  [model ledger](https://kstawiski.github.io/rtsegmentator/external-models/) gives the results.

### Windows and macOS apps

- Every build now installs the last public version, updates it, removes it and checks that jobs
  and settings stay.
- The guide explains how to update the portable version.
- A release becomes public only when all its files are attached.
- The files still have no commercial certificate, so Windows and macOS warn at the first start.

### Installation

- [Upgrade notes for 1.3.0](https://kstawiski.github.io/rtsegmentator/DEPLOYMENT/#from-120-to-130)
  list the folders to move and the models that need a new acceptance test on your worker.
- The Compose file for the compute server names the image
  `ghcr.io/kstawiski/rtsegmentator:1.3`.

## 1.2.0 — 2026-12-24

RTsegmentator is now also an app for Windows and macOS. It runs the TotalSegmentator
models on your own computer or, if the computer is not suitable, on your own compute
server or on a GPU in your own Google Colab account. This release also corrects errors in
contours, structure names and PET values. The next section lists the earlier results to
repeat.

RTsegmentator is research software. Review every contour, target volume and report draft
against the source images. The export checks do not show that a contour is anatomically
or clinically correct.

### Repeat these earlier results

Repeat the job with this version if you use results of version 1.1.0 or earlier that
belong to one of these groups.

- **Spinal nerve rootlets (`sct_rootlets`).** Every rootlet had the name of the next
  level down. The C5 rootlets were called C6.
- **ISRT models with PET.** The SUV was wrong if the PET was corrected for decay to the
  injection time, if the series time was that of a later reconstruction, or if the
  injection time was given in another time zone than the scan. An FDG PET corrected to the injection
  time gave an SUV 1.46 times too high one hour after the injection.
- **ISRT CT models.** If one of the three folds gave no result, the previous fold was
  counted twice.
- **Series that are not one volume.** A series with two phases or two images at the same
  slice position could give contours on a distorted or mirrored volume. The export checks
  did not notice this.
- **Images with their own rescale values.** If the first image of a series had a rescale
  slope of 1, the values of the other images could be rounded or wrong. This concerns
  mainly PET. The same could happen if the images of one series stored their pixels in
  different formats.
- **Structures with thin walls or single-pixel spurs.** The RTSTRUCT could enclose too
  little area on such a slice, in our tests up to 61% less. A planning system then
  calculates too small a volume.
- **AI report draft for CT.** The volumes of structures with a hole were too large.

### Newer whole-body CT model

- The page now preselects `total_v3`, the newer whole-body CT model of TotalSegmentator.
  The earlier model `total` stays in the list, and API requests for `total` still run it.
- `total_v3` draws no separate first sacral vertebra (`vertebrae_S1`). Select `total` if
  you need it, for example as a landmark. In our two test scans, about 90% of this vertebra
  was part of the sacrum of `total_v3`. Do not compare the sacrum of one model with the
  sacrum of the other.
- `total_v3` can draw a sixth lumbar vertebra (L6), which most people do not have. It drew
  none in our two test scans of people with five. If it draws one, the job asks you to
  check the vertebral levels. The earlier model included such a vertebra in
  `vertebrae_S1`, [according to its authors](https://github.com/wasserth/TotalSegmentator/blob/v3.0.1/resources/improvements_in_v3.md).
- The guideline targets accept both models and name the one they used.
- TotalSegmentator is now version 2.18.0. Every week a check looks for a newer version, so
  that the next release can include it.

### Model files

- TotalSegmentator still downloads its files at the first use of a model. For the other
  models of the catalog, the new command `rtseg-models` downloads the files from their
  publishers, checks them and puts them into the right folder. It covers 207 models.
- [Model downloads](https://kstawiski.github.io/rtsegmentator/model-downloads/) gives the
  size, licence and source of each model. It also names the 17 models that cannot be
  downloaded, with the reason.
- Every week a check asks all addresses whether the files are still there.
- The page now marks 28 more models whose publishers allow only non-commercial or research
  use, for example the nnU-Net version 1 models and `monai_multi_organ_ct`. Before you use
  a model, read its licence.
- The container image now contains the manifests of the models. Without them, the portal
  could not enable the CADS research, LNQ atlas, LNCTVSeg and HD-CTBET models in the
  container.

### Windows and macOS apps

- Download the app for Windows, for a Mac with Apple silicon or for a Mac with an Intel
  processor from this release. The
  [installation guide](https://kstawiski.github.io/rtsegmentator/desktop/) shows each step.
- Windows and macOS warn at the first start, because the files have no commercial
  certificate yet. The guide explains how to open the app and how to check the download.
- The app has the same pages as the portal. It keeps your images on your computer unless
  you choose a compute server or Google Colab, or connect a language model.
- On the Compute page you choose where the models run. The automatic choice prefers your
  own computer.
- The app runs the TotalSegmentator tasks that need no licence key. The other models of
  the catalog need a server installation.

### Models on your own computer

- The app checks the computer and says whether it can run the models. It needs a suitable
  NVIDIA graphics card or a Mac with Apple silicon, and 16 GB of memory.
- One button installs the model software in the app's own folder, without administrator
  rights. See
  [Local models](https://kstawiski.github.io/rtsegmentator/local-inference/).

### Your own compute server

- A computer with an NVIDIA graphics card can now run the models for the app. Start one
  Docker container on it and enter its address and access key on the Compute page. The
  [guide](https://kstawiski.github.io/rtsegmentator/compute-server/) shows each step.
- Several people can use one server. It runs one job at a time, and the others wait.
- The app sends the images without the patient's identity, as it does for Google Colab. The
  server deletes them after the job.

### Google Colab

- Sign in with your Google account and accept the conditions. The app then starts a GPU
  session for each job, saves each result and ends the session. No terminal or notebook is
  needed.
- Before the upload, the app builds new DICOM files without the patient's name, number,
  dates, institution and descriptions, and with random UIDs. It puts the original
  identifiers back into the RTSTRUCT on your computer.
- Text drawn into the images and the surface of the face stay in the pixels. The app
  refuses series that are marked as having burned-in text.
  [Google Colab](https://kstawiski.github.io/rtsegmentator/colab/) lists every attribute
  that is sent.

### Jobs

- You can cancel a queued or running job on the page, through the API and with
  `rtseg_client.py cancel`. Models that finished before keep their results.
- The portal refuses a series that is not one volume, or that lacks the position, spacing
  or identifiers that contours need, before the job starts. It names the cause. Such jobs
  used to fail after the model had run.
- Missing patient data, dates or descriptions and stray files such as an RTSTRUCT, a dose
  or a localizer no longer stop a job.
- The portal also refuses a series whose images differ in pixel spacing or whose spacing
  between slices is given as 0.
- The ISRT models with PET refuse a series that does not say how its decay was corrected,
  or that names the time zone of the injection but not the one of the scan.
- A tilted CT no longer fails a job with the prostate crop. The segmentation stays, and a
  note says why there is no crop.
- A folder copied from a Mac, a file name of any length and an image that was uploaded
  twice no longer cause errors.
- The portal starts even if the SSH worker does not answer. Before it runs an interrupted
  job again, it stops the model that is still running on the worker.
- An upload check that a restart interrupted ends with a message. It used to wait for ever.
- `MAX_UPLOAD_BYTES` now also limits the unpacked size of all ZIP archives of one upload.
- A damaged file of one external model no longer makes all external models unavailable.

### Page, targets and report drafts

- The viewer shows images with non-square pixels in their real proportions.
- The Targets tab opens faster after a restart, and it keeps your answers if the check of
  the contours fails.
- A proposed answer now shows the sentences around the quoted words.
- The technique of a report draft passes the same checks as the other sentences. The
  draft lists its words that the examination does not contain.
- The job page keeps the keyboard focus and selected text while it refreshes. The Admin
  page keeps your entries if the session ends.

### Client and MCP server

- `rtseg_client.py` downloads a result again if the connection ends early. It used to save
  the incomplete file. A failed download no longer stops the rest of a batch.
- An assistant sees which models cannot run and why the portal rejected a request.

### Installation

- The test suite now also runs on Windows, on macOS and with Python 3.12.
- The Compose files now name the image `rtsegmentator:1.2`.
- [Upgrade notes for 1.2.0](https://kstawiski.github.io/rtsegmentator/DEPLOYMENT/#from-110-to-120)
  list the models that need a new acceptance test on your worker.

## 1.1.0 — 2026-12-24

After a segmentation job, the portal can now build draft target volumes and organs at
risk for the pelvis. It follows one of fifteen published guidelines and a clinician's
answers to its questions.

- The new Targets tab shows which volumes a guideline asks for. It builds what it can
  from the contours of the job and lists what must be drawn by hand.
- The Report tab can turn the findings that you enter into a draft report.
- Administrators connect a language model on the new Admin page. The portal uses it only
  for report drafts and for proposing answers from a clinical note.
- 18 CT tasks now replace the fill outside the reconstruction circle with air before the
  model runs. This fill could make a model miss structures, and the export checks did
  not detect the loss.

RTsegmentator remains research software. A clinician must review every contour, plan
and report draft before use.

### Guideline targets

The protocols follow these guidelines:

- Prostate: ESTRO ACROP 2018 (prostate and seminal vesicles), ESTRO 2026 (focal boost),
  ESTRO ACROP 2023 and FROGG 2025 (prostate bed), NRG Oncology 2021 and GFRU 2024
  (pelvic nodes).
- Bladder: the 2021 recommendations for radical radiotherapy, and ASTRO 2026.
- Rectum: the 2016 international consensus and the Dutch 2023 guideline (CTV), and
  ESTRO 2026 (GTV and dose escalation).
- Pelvic organs at risk: RTOG 2012, Global Harmonization Group 2020, SFRO 2025, and
  ESTRO 2026 for rectal cancer.

They differ in what the portal can build:

- Four protocols build target volumes from model contours: ESTRO ACROP 2018 (prostate
  CTV), NRG Oncology 2021 and GFRU 2024 (nodal CTV around the iliac vessels), and the
  2021 bladder recommendations (bladder CTV and PTV). All these volumes are partial and
  need manual editing.
- Five protocols add margins around contours that you draw and supply as an RTSTRUCT:
  both prostate bed protocols, the prostate focal boost, the rectal GTV protocol and the
  Dutch rectal protocol.
- ASTRO 2026 for the bladder and the 2016 rectal consensus are checklists for manual
  drawing. The four organ protocols copy the organs that the models provide and list the
  others.
- You always draw gross tumour volumes and boost volumes yourself.

[Building targets from a guideline](https://kstawiski.github.io/rtsegmentator/guideline-targets/)
lists what each protocol builds.

### Targets tab

- Answer the questions of the guideline, choose distances where it gives a range and
  review the plan. Nothing is built until you start the build.
- Each instruction names the section, table or figure of the guideline. The page warns
  when a guideline has been replaced or corrected and when the last search for newer
  guidelines is too old.
- The result says for each structure whether it was built in full, built in part, not
  built or left for manual drawing. Partial structures carry the note "Partial: manual
  editing required" in the RTSTRUCT.
- Each build has its own ZIP package with a manifest, and its contours open in the
  viewer. The API and `rtseg_client.py` can also plan, build, download and verify
  targets.
- The portal refuses a build if the plan or a model contour changed after your review.

### Report drafts

- Enter findings and measurements on the Report tab. You can add the volumes of model
  contours as measurements. The language model receives these entries and no images.
- Every sentence must cite an entry. The portal rejects a sentence with a number, side
  or named structure that its cited entries do not contain. It also rejects a measurement
  taken from the other side and a sentence that reverses negative or positive findings.
- The draft lists the rejected sentences and the findings it did not use. Below each
  sentence it shows the words that the cited findings do not contain.
- These checks cannot find every error, for example a wrong conclusion or an omitted
  finding. A radiologist must review and sign the report.
- The portal does not store the findings or the draft. Copy or download the draft
  before you leave the page.

### Language model and Admin page

- The Admin page holds the address, model, key and limits of any endpoint compatible
  with the OpenAI API. It can list the models and test the connection.
- On the Targets tab, the model can propose answers from a clinical note. Each proposal
  shows the passage it came from and has no effect until you accept it.
- Until the administrator approves the endpoint for patient data, the portal sends only
  text that the user marks as invented. The approval covers one endpoint and one model.
- [Language model and Admin page](https://kstawiski.github.io/rtsegmentator/language-model-layer/)
  describes the settings.

### MCP server

- `rtseg_mcp.py` lets an assistant that supports the Model Context Protocol check jobs,
  preview target plans and start builds. A build needs a previewed plan and the name of
  the clinician who approved it. The server cannot verify that name.
- The assistant can use files and submit scans only if the operator allows it.
- See [MCP server](https://kstawiski.github.io/rtsegmentator/mcp-server/).

### Models and CT preparation

- BiomedParse v2 can now be installed. It segments one named target, for example an
  organ or a lesion, on CT, MR or PET. The weights have a non-commercial licence.
- In the
  [18 CT tasks](https://kstawiski.github.io/rtsegmentator/external-models/#ct-input-preparation),
  the most frequent fill value of each slice becomes air. The job log warns if other
  fill values remain. The NV-Segment CT tasks replace all the fill they recognise.
- Slices that contain only fill are not repaired.

### RTSTRUCT export

- An RTSTRUCT appears in the results only after all export checks have passed. A failed
  export leaves no incomplete file there.
- The checks now also confirm that the file refers to the correct study, series and
  images, that no structure with content is missing, that each structure has a contour on
  every slice with its voxels, and that the contour borders fit the source images. The
  tolerances are unchanged.
- The export stops if a prediction contains invalid values or label numbers that the
  label map does not name exactly once.
- The result notes name the structures that a model did not find. If a model found
  nothing, its tables and maps stay in the package.
- A repeated task clears only its own earlier output.
- A task fails if it finished on the SSH worker but its result cannot be copied. The
  result stays on the worker. An interrupted copy leaves no incomplete file.

### Portal

- After an update, the browser loads the new version of the pages by itself.
- The status line shows the GPU memory of the SSH worker. It turns red only when the
  worker cannot be reached.
- Jobs show the titles of the models, the transfer size and the number of active jobs.
- The health route answers within seconds when the worker does not respond.
- If a job moves to Colab because the GPU memory is full, a retry still runs all the
  models you asked for.
- Retention deletes only jobs and uploads. Other folders in the data folder stay.

### When you update

- Run the technical acceptance again for the two GTRC-Net tasks and for BiomedParse.
  Their source files changed, so they stay disabled until new acceptance markers exist.
- `compose.yaml` now publishes port 8080 only on the host itself. If other machines
  connect to the container directly, set `PORTAL_BIND` and put an authenticated TLS proxy
  in front. If the proxy runs in another container or on another host, name it in
  `FORWARDED_ALLOW_IPS`. See
  [TLS proxy](https://kstawiski.github.io/rtsegmentator/DEPLOYMENT/#tls-proxy).
- Files that the container and the supplied service examples create can no longer be read
  by other accounts on the host.
- Set the first administrator password on the server. The browser cannot set it. See
  [deployment](https://kstawiski.github.io/rtsegmentator/DEPLOYMENT/).
- `PORTAL_CONFIG_DIR` moves the password hash and the language model settings out of the
  data folder. Use it if the data folder is a network share that ignores file
  permissions.
- Target builds run on the portal host. A portal with an SSH worker needs the
  [listed Python packages](https://kstawiski.github.io/rtsegmentator/guideline-targets/#configuration)
  there. The container image includes them.
- The release contains no guideline quotations. It contains their locations and
  fingerprints, and the portal plans and builds without the text. To show quotations,
  put your own copies in `GUIDELINE_QUOTES_DIR` and set `TARGET_SHOW_QUOTES=1`. See
  [private quotation texts](https://kstawiski.github.io/rtsegmentator/guideline-protocols/#private-quotation-texts).
- The `TARGET_*` variables limit the size, number and duration of target builds. The
  `RTSEG_LLM_*` variables configure the language model until an administrator saves
  settings on the Admin page. All of them are optional.
- The Compose files now name the image `rtsegmentator:1.1`.

## 1.0.0 — 2026-10-25

First public release.

### Portal and API

- Upload of folders, extensionless DICOM files and ZIP archives through resumable
  sessions (requests up to 32 MiB); assessment groups images by study, series and
  modality and reports why a series cannot be used.
- Versioned automation API under `/api/v1` with OpenAPI documentation at
  `/api/docs`. One job per selected series; jobs run in a serialized GPU queue with
  progress, per-task time limits, retries from retained input and deletion.
- Local GPU and SSH GPU workers, with per-task routing of selected models to an SSH
  worker.
- Model catalog built from the installed TotalSegmentator runtime and committed
  external-model catalogs. Each task exposes its modality, licence, exact exported
  ROI names, structure kind and the reason it is disabled when it cannot run.
- Slice viewer for uploaded and completed series with patient orientation markers
  and RTSTRUCT overlays; prompted models take points, boxes or text from the viewer.
- MRI sequence roles (for example T2W, ADC and high-b-value DWI) selected from
  standard DICOM evidence for multi-sequence prostate models.
- NV-Reason-CT research draft reports for covered chest and abdomen CT, and a CPU
  crop tool for prostate SBRT CT and RTSTRUCT.

### RTSTRUCT export

- Masks are mapped directly onto the source image grid. Export checks source SOP
  references, physical bounds and a contour-to-mask round trip (Dice ≥ 0.95,
  plane tolerance 0.05 voxel) before an RTSTRUCT is released.
- A shared, lossless orientation contract converts DICOM to NIfTI for every model
  and restores predictions to the acquired grid; external tasks are enabled only
  with recorded orientation evidence.

### Result manifest and client

- Every segmentation result ZIP contains `rtsegmentator_manifest.json`
  (schema `rtsegmentator.result-manifest` 1.0, published in
  `schemas/result-manifest-1.0.schema.json`). It lists each file with its size and
  SHA-256, the source series, and per model the outcome, the exact ROI names
  written, the catalog label contract, and the catalog's licence and limitation
  text where recorded.
  `GET /api/v1/jobs/{id}/manifest` returns it for completed jobs.
- `rtseg_client.py`, a standard-library Python client and command-line tool,
  uploads series, submits jobs, waits, streams results to disk and verifies every
  package against its manifest and against the manifest the portal serves for the
  job. It never replays a job submission after an ambiguous failure, refuses
  redirects to another origin so proxy credentials stay with the portal, and
  rejects noncanonical or colliding member names. RTpipeline vendors the same file
  to import RTsegmentator results as a segmentation source.

### Distribution

- Citation metadata (`CITATION.cff`, `codemeta.json`, `.zenodo.json`), a
  documentation website built with MkDocs, and a generated model catalog page.
- The Apache-2.0 licence covers original RTsegmentator source code only. Model
  weights, runtimes and datasets are not distributed and remain under their own
  licences.
