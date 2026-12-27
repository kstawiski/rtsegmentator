# External model integration ledger

This ledger distinguishes automatic models from prompted tools and records whether a release can be reproduced. The records below describe historical integration runs. Current selection depends on runtime preflight, segmentation orientation evidence or separate report acceptance, and the enabled-model policy. Research use only; execution and geometry results do not establish clinical accuracy.


## Urinary and pelvic organs on T2 MRI (2026-12-25)

- `urinary_oars_t2_mr` uses the checkpoint of Zenodo record 17749634 with the
  plans and the label file of the publisher's repository. The plans in the
  repository are identical to the plans inside the checkpoint.
- The model ran through `run_task.py` on an RTX 2080 Ti with 11 GB on four 3-D T2
  series of the public collection Prostate-MRI-US-Biopsy (CC BY 4.0): 0001, 0002, 0003
  and 1106. Each run took less than three minutes. All four RTSTRUCT files passed the
  round trip and the orientation audit, with 8, 8, 9 and 9 non-empty structures.
- The label file of the publisher calls label 6 the bladder neck and label 7 the
  trigone. The publisher's script `prepare_data/merge_masks.py`, which writes the
  training labels, uses the opposite order. In all test images, label 7 lay
  at the bladder outlet against the prostate, and label 6 lay behind and above it.
  RTsegmentator therefore exports label 6 as `Bladder_Trigone` and label 7 as
  `Bladder_Neck`. Label 10, their common part, belongs to both.
- The publisher's label map gives each voxel one label. Labels 6, 7 and 10 are therefore
  cut out of the bladder (label 1), and the urethra (label 3) is cut out of the
  prostate (label 2). RTsegmentator exports whole organs: `Bladder` is labels 1, 6, 7
  and 10, and `Prostate` is labels 2 and 3. The smaller structures overlap them.
- In these four series, labels 6, 7 and 10 were strips of the bladder wall at the
  outlet, 0.8 to 4.8 mL together. Without them, the outline of the bladder followed
  the inner side of the wall there.
- The bladder of TotalSegmentator `total_mr` served as a comparison within 5 mm of these
  strips. Label 1 alone missed 0.16 to 2.37 mL of it, and the whole `Bladder` missed
  0.00 to 0.31 mL. The Dice coefficient of the full organ hardly changed (0.73 to 0.89
  with both definitions), because `total_mr` follows the inner side of the wall. In
  series 0001 it also leaves out a part of the lumen.
- The prostate contours published with the images served as a comparison for
  `Prostate`. The Dice coefficient was 0.90, 0.88 and 0.83 without the urethra and 0.91,
  0.90 and 0.84 with it (series 0001, 0002 and 0003). Series 1106 has missing slices,
  so the comparison with its published contour is not reliable and is left out here.
- At most 7 percent of label 7 and 3 percent of label 10 lay inside the published
  prostate contours, so the bladder neck is not a part of `Prostate`. The ureters lay
  outside the outline of the bladder.
- The ureters and the urethra below the prostate were small or missing where the
  image did not cover them. On a PROSTATEx series with 3 mm slices, the model
  found only a part of the bladder.
- The publisher matches the image intensities to an unpublished reference image
  before training and interpolates the urethra afterwards. RTsegmentator does neither.

## Input-storage correction (2026-10-15)

Stored DICOM orientation previously reached array-based models unchanged, so prone and feet-first series gave those models differently stored arrays than standard head-first-supine series. A synthetic matrix (fake lateral model) reversed a lateral label for HFP and FFS storage in every plane. Most public test fixtures converted from NIfTI are stored R,A,S or L,A,I, while the internal clinical fixtures are L,P,S.

The poor LNCTVSeg and HNLNL results on the public head-and-neck example (LNCTVSeg Dice **0.187551, 0.228038, 0.017221, 0.029241, 0, 0** for labels 1–6; HNLNL sided levels on both sides) were first attributed to this storage difference. GPU re-runs on 2026-10-15 showed otherwise: with the contract feeding L,P,S the LNCTVSeg result was unchanged. The cause was nnU-Net's mirror test-time augmentation, which averages left/right-flipped predictions of side-specific structures. Without mirroring, LNCTVSeg reached Dice **0.860, 0.858, 0.861, 0.896, 0.879, 0.888** on the full volume and passed the laterality audit; HNLNL 2D placed 14 of 22 sided components on the wrong side with mirroring and 1 of 17 without. Both now run without mirror augmentation. Fixture provenance remains the [authors' example at the pinned source revision](https://github.com/Luoxd1996/LNCTVSeg/tree/1aa9284327eb663407baec16491c9b161fccdf28/eni_examples); this development-cohort case cannot establish independent accuracy.

A shared lossless input contract now supplies standard HFS storage for the acquisition plane: axial LPS, coronal LIP, sagittal PIR. Oblique images follow the closest-axis rule without resampling. Standard HFS arrays, affines and NIfTI files are left untouched. Both RTSTRUCT writers invert the storage transform against the original DICOM grid; prompt coordinates follow the image transform. Existing physical round-trip thresholds remain unchanged. There is no separate LNCTVSeg or HNLNL orientation shim. MRAnnotator's documented LAS input and LNQ's physical atlas requirements remain in place.

Models trained on other storage keep it explicitly. MRAnnotator receives L,A,S. The MONAI whole-brain UNesT bundle (`monai_whole_brain_unest_mr`, no Orientationd in its pipeline) receives R,A,S: with L,P,S input 55 of 61 left/right pairs were mirrored on the MNI152 template, and with R,A,S input a real T1 brain had 0 of 63 pairs swapped (H100, 2026-10-16). Since 2026-12-26 this task is not offered, because it also needs an alignment to a template. Labels are mapped back to the original grid exactly. The three vertebra models of Spinal-Multiple-Myeloma-SEG also receive R,A,S since 2026-12-26.

Exposure includes nnU-Net v1/v2 and other stored-array runners, their crop/fusion pipelines and prompted tools. Tasks with internal canonicalisation or registration retain that processing. The [operations inventory](https://github.com/kstawiski/rtsegmentator/blob/main/docs/OPERATIONS.md#shared-input-orientation) describes all route families, inactive entries and the manager GPU matrix. Earlier outputs from non-HFS storage produced by exposed tasks should be regenerated. GPU storage-variant checks (HFS, HFP, FFS, FFP re-exports and the original series) gave identical physical predictions for CADS head-and-neck OARs and LTRC lung lobes (Dice 1.0, laterality passed in every variant) and for LNCTVSeg (Dice ≥ 0.9997). Software geometry evidence and local drafting do not establish clinical or manuscript readiness.

## Brain models brought in line with their publishers (2026-12-26)

An audit compared the brain runners with the code of each publisher. The faults below are in every release from 1.0.0 to 1.2.0. "Old" is the runner before the repair, "new" the runner after it. Every run went through `run_task.py`, from DICOM to an RTSTRUCT that the converter checked against the source series. All images are public.

### MARS brainstem (`mars_brainstem_t1_mr`)

- The [publisher's pipeline](https://github.com/miac-research/MARS-brainstem/blob/ef51c7b4cc655dde5b75fb82fed2634c0608708e/nnunet/pipeline_nnunet.py) turns every image to RAS or LAS storage first. nnU-Net v1 does not do this itself. The runner gave the model the array of the series, so sagittal and coronal series arrived with exchanged axes.
- The runner now turns the image to RAS (`input_axcodes` in `catalog/nnunet-v1.json`) and puts the labels back on the voxels of the series.
- Test: 6 heads of the [SynthStrip dataset v1.5](https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/) (3 FSM, 3 IXI; CC BY 4.0, the IXI part CC BY-SA 4.0), one of each group also as axial, coronal and sagittal series. The reference is the FreeSurfer brainstem label of the dataset, an automatic contour. It is compared with the three structures together.
- Dice in the four sagittal series, old / new: 0.80 / 0.85, 0.80 / 0.83, 0.69 / 0.85 and 0.48 / 0.84. In the last two series the old runner found no medulla oblongata at all. Mean of all 10 series: 0.78 / 0.84.
- With the new runner the axial, coronal and sagittal series of one head give the same three structures (Dice 1.00). With the old runner the mesencephalon of the sagittal series agreed with the other two only to 0.35 to 0.51.
- Axial series were not affected. In the four coronal series the old result was already close to the new one (0.84 to 0.86 against 0.83 to 0.85).

### RANO 2.0 assist on one T1 after contrast (`rano2_assist_t1c_mr`)

- The model was trained on heads in atlas space, and its program neither resamples nor turns the image by itself. The publisher's instructions say that the option `reg` must be on for an image that is not registered. The runner switched it off (`--no-reg`), so the network received the image with the voxel size and axis order of the series.
- The runner now switches it on (`--reg`). The program registers the brain to the SRI24 atlas of the model folder with ANTs and brings the labels back to the series itself.
- Main test: 8 patients of [UPENN-GBM](https://www.cancerimagingarchive.net/collection/upenn-gbm/) (CC BY 4.0), the first by number with a T1 after contrast and a [segmentation corrected by a radiologist](https://zenodo.org/records/8345959) (CC BY 4.0). These series are axial with voxels of about 1 mm. The model may have seen some of these patients in training. The registration makes little difference here. Mean Dice old / new: enhancing tumour 0.883 / 0.871, oedema 0.763 / 0.757, tumour core 0.930 / 0.924.
- Three of these heads (numbers 00019, 00032 and 00048) were also turned into an axial series with 5 mm slices and into a sagittal series. **On 5 mm slices the old contours were wrong.** In head 00032 most of the tumour was labelled as a resection cavity. Mean Dice old / new:

| Series | Enhancing tumour | Oedema | Tumour core |
| --- | --- | --- | --- |
| Axial, 5 mm slices | 0.51 / 0.83 (lowest 0.16 / 0.74) | 0.31 / 0.80 (0.13 / 0.72) | 0.51 / 0.88 (0.12 / 0.76) |
| Sagittal, 1 mm | 0.88 / 0.90 (0.83 / 0.87) | 0.86 / 0.88 (0.82 / 0.86) | 0.91 / 0.93 (0.85 / 0.89) |

- Four series of [ReMIND](https://www.cancerimagingarchive.net/collection/remind/) (CC BY 4.0) with other geometry served as a check by eye, because their reference contours mean something else. In a sagittal series with voxels of 0.5 x 0.5 x 0.7 mm the old runner outlined 19 mL of a large resection cavity and the new one 34 mL, which fills the cavity.

### SynthSeg 1.0 on CT (`synthseg_v1_brain`): no longer offered

- For CT the [publisher asks for the flag `--ct`](https://github.com/BBillot/SynthSeg/blob/master/README.md), which clips the image to 0 to 80 HU. The runner did not set it, so air and bone took up the whole intensity range of the network input. We tested a runner that sets the flag.
- Test: CT and T1 MRI of the same head for 6 patients of [SynthRAD2023](https://zenodo.org/records/7260705) (CC BY-NC 4.0), the first two of each centre. The reference is the SynthSeg result on the MRI, so the numbers show agreement between CT and MRI and not accuracy.
- The old runner produced almost nothing usable on CT. In five patients it returned 1 to 4 of 31 structures. The mean Dice of all structures above 1 mL was 0.00 in these five and 0.49 in the sixth.
- With the flag the means are 0.80, 0.83, 0.77 and 0.67 in four patients and 0.35 and 0.32 in the two patients of centre B. The mean of the six rose from 0.08 to 0.62. No structure lay on the wrong side.
- **Also with the flag, SynthSeg missed large parts of the brain on CT.** Both patients of centre B lost the cerebellum and several deep nuclei, and one patient of centre C lost most of the cerebellum. The portal therefore offers the task for MRI only since 1.3.0. **Do not use contours that an earlier version made with it on CT.**
- The result on MRI does not change.

### FastSurferVINN on thick slices and in long images (`fastsurfervinn_t1_mr`)

- By default [FastSurfer](https://github.com/Deep-MI/FastSurfer) first makes the image isotropic at its smallest voxel size, and at 1 mm if that size is above 0.95 mm. The runner switched this off (`--vox_size any`), so the network received thick slices as they were. The runner now uses the default (`--vox_size min`) and puts the labels back on the voxels of the series.
- FastSurfer handles only 256 mm in each direction. At 1 mm it cuts the image to its middle 256 mm (`--image_size auto`). With `--image_size fov` it keeps the image, but the deep layers of each view model still see only the first 256 mm of their plane, counted from the right, upper and posterior edge ([`interpol1`](https://github.com/Deep-MI/FastSurfer/blob/cdfccea89e6c2bdbd6a2abb3f033f2e618a54538/FastSurferCNN/models/networks.py), crop position `top_left`).
- The runner uses `--image_size fov`. If an image is longer than 256 mm, it first cuts a window of 256 mm from the middle. If the brain comes closer than 20 mm to a cut, the window moves to the middle of the brain and the model runs again. The brain is the largest connected group of labels. If there are no labels, or if no window holds the whole brain after five runs, the task stops with a message.
- Test: 3 heads of the SynthStrip dataset (FSM, 1 mm voxels), as stored and as axial series with 3 mm and 5 mm slices. The reference is the FreeSurfer segmentation of the dataset, an automatic contour, with the parts of the cortex joined.

| Series | Structures found, old / new | Mean Dice, old / new |
| --- | --- | --- |
| 1 mm isotropic | 95 / 95 | 0.85 / 0.85, every voxel the same |
| 3 mm slices | 51 to 55 / 95 | 0.13 / 0.83 |
| 5 mm slices | 29 to 33 / 95 | 0.09 / 0.80 |

- **On thick slices the old contours were not usable.** A clinical axial T1 with 5 mm slices (UPENN-GBM-00094, no reference) showed the same by eye: 13 structures with the old runner, 94 with the new one. This series ran before `--image_size fov` was added.
- `auto` and `fov` were compared on the same nine series, none longer than 256 mm. The rule was written down before the results: `fov` is taken if its mean Dice is not lower by more than 0.01 and a long image keeps all 95 structures. Mean Dice `auto` / `fov`: 0.849 / 0.849 at 1 mm (every voxel the same), 0.818 / 0.830 with 3 mm slices, 0.788 / 0.796 with 5 mm slices, 0.818 / 0.825 over all nine. Every run found 95 structures.
- Long images: one of the heads (1 mm) was placed in a larger field of view, with air added. The rule, written down before the results: 95 structures, a mean Dice of at least 0.835, no part of the brain cut off, and the same result in every voxel for images that are not longer than 256 mm. Every run found 95 structures, so their number does not show the fault. "Brain without contour" counts only the part of the cerebrum, cerebellum and brainstem that lies beyond the first 256 mm. The images with 130 mm of air and with the head further to the left were added after the first results, because the other images hardly showed the fault. The rule stayed the same.

| Image | Mean Dice, `fov` only / window | Brain without contour, `fov` only / window | Runs of the model |
| --- | --- | --- | --- |
| 330 mm sagittal, skin 5 mm under the upper edge | 0.845 / 0.845 | no brain there | 2 |
| 330 mm sagittal, 80 mm of air above the head | 0.845 / 0.845 | no brain there | 1 |
| 330 mm sagittal, 130 mm of air above the head | 0.802 / 0.845 | 90 / 9 of 143 mL | 2 |
| Cube of 320 mm, head in the middle | 0.845 / 0.845 | no brain there | 1 |
| Cube of 320 mm, head 45 mm further to the front | 0.844 / 0.845 | 4 / 3 of 53 mL | 2 |
| Cube of 320 mm, head 45 mm further to the left | 0.844 / 0.846 | 14 / 4 of 54 mL | 2 |

- With 130 mm of air above the head, `fov` alone lost most of the lower cerebellum and of the lower brainstem. In the other directions the loss was smaller. The few mL that remain with the window are the usual difference from the reference (49 of 1258 mL in the head as stored). With `auto`, the first image in the table lost 35 mL at the top of the cerebrum.
- One head as stored and with 3 mm slices gave the same result in every voxel as before the window was added.
- Releases 1.0.0 to 1.2.0 have the same fault in long images. Their runner gave the same numbers as `fov` alone in the two cubes in which it was tested (head in the middle and further to the front).
- All long images were made from one head. A real T1 series longer than 256 mm and long images with voxels smaller than 1 mm were not tested.
- The publisher asks for voxels of 0.7 to 1 mm and slices of at most 1.5 mm. The catalogue now says so.

### HD-CTBET (`hd_ctbet_ct`): five folds measured and not added

- By default the [publisher](https://github.com/CAAI/HD-CTBET) averages five models with mirroring (`-mode accurate -tta 1`). RTsegmentator uses one model without mirroring (`-mode fast -tta 0`), which the publisher offers for computers without a graphics card.
- Test: the CTs of the same 6 patients of SynthRAD2023. The reference is HD-BET on the T1 MRI of the same head. The mean Dice was 0.974 both ways, and the volume changed by at most 6 mL. A run took 2 to 4.5 minutes instead of about 1 minute, and the download would grow from 361 MB to 1.8 GB.
- The runner therefore stays as it is.

### MATTO enhancing tumour (`matto_gbm_enhancing_t1ce_mr`): registration measured and not added

- The [publisher's program](https://github.com/MATTO-GBM-TRANSCAN/Segmentation/tree/faace05ef907d83b70d298d12a679b989cb2f5a0) registers the image to the BraTS atlas (rigid, ANTs), extracts the brain there, takes the 0.1 and 99.9 percentiles of the whole atlas image and brings the labels back. RTsegmentator extracts the brain in the series itself and takes the percentiles inside the brain. nnU-Net v2 then resamples to 1 mm by itself.
- Both ways were compared on the same UPENN-GBM series as above. Dice of the enhancing tumour, RTsegmentator / publisher's way: 0.878 / 0.881 in the 8 main series, 0.901 / 0.905 on 5 mm slices and 0.905 / 0.894 in sagittal series. The largest loss in one series was 0.008.
- The runner therefore stays as it is.

## Preparation of the images as the publishers do it (2026-12-26)

A comparison of the model programs with the code and the instructions of each publisher found steps that RTsegmentator left out or did in another way. A valid RTSTRUCT did not show these faults. All of them are in versions 1.0.0 to 1.2.0. We ran the old and the new program through `run_task.py` on a data centre GPU with 47 GB, from DICOM to RTSTRUCT, on public images. We wrote down the cases and the rule before the first result: a repair is taken if the mean Dice is not worse by more than 0.02 and no structure is on the wrong side.

### Vertebrae on CT, Spinal-Multiple-Myeloma-SEG

`myeloma_spine_verse20_early_ct`, `myeloma_spine_verse20_stable_ct` and `myeloma_spine_verse20_mm_ct` need the image in R,A,S storage, as the [publisher writes](https://zenodo.org/records/18598645). RTsegmentator gave them its standard storage. For an axial series this is a mirror image in two directions, which changes nothing, because nnU-Net averages the results of all mirrored images. For a sagittal or a coronal series the axes have another order, and the models marked the wrong vertebrae or almost nothing. The three tasks now receive R,A,S and the labels return to the original image.

Test: the reference contours of [VerSe20](https://github.com/anjany/verse) (CC BY-SA 4.0) from patients that the models did not see in training.

| Mean Dice over the vertebrae | Before | After |
| --- | --- | --- |
| Axial series sub-gl017, final model | 0.943 | 0.943 |
| Sagittal series sub-verse572, final model | 0.083 | 0.877 |
| Sagittal series sub-verse558, final model | 0.027 | 0.917 |
| Sagittal series sub-verse647, final model | 0.079 | 0.909 |
| Sagittal series sub-verse572, early model | 0.008 | 0.909 |
| Sagittal series sub-verse572, stable model | 0.001 | 0.942 |

Two larger sagittal series, sub-verse607 (512 × 1524 pixels, 157 slices) and sub-verse649 (512 × 1346 pixels, 162 slices), passed our limit of 32 GB of memory before they had a result. They are not in the table.

### CERR head and neck nodule on MR

`cerr_mr_hn_nodule_smit` gave the stored MR intensities to the network. The publisher runs `preprocess.py` first, which scales each image between percentiles 1 and 99 of its positive voxels. RTsegmentator now runs the same program. The [example of the publisher](https://github.com/cerr/pyCERR-Notebooks/blob/main/03_autosegmentation/MR_HN_Nodule_SMIT_demo.ipynb) asks for an axial T2 image, and the description now says so.

Test: the first ten patients of [HNTS-MRG 2024](https://doi.org/10.5281/zenodo.11199559) (CC BY-NC 4.0) with an involved node on the T2 image before radiotherapy. The mean Dice with the involved nodes was 0.020 before and 0.497 after the repair (0.60, 0.43, 0.84, 0.27, 0.13, 0.37, 0.87, 0.68, 0.00 and 0.77). Before the repair, seven of ten contours or empty results did not touch a node. After it one did not: the model marked 2.5 mL on the left side of the neck, and the nodes of 2.0 mL were on the right. The contours follow the nodes rather than the primary tumour: with both together as the reference, the mean Dice was 0.354.

### Lung tumour on CT, LungTumorMask

`lungtumormask_ct` used our own copy of the image preparation. It scaled each lung by its own mean and spread, while the publisher scales the whole CT first. It also cut the lungs at other limits, padded the image on one side only, closed gaps with a square instead of a disk of radius 1, and deleted every voxel outside the lung mask, which the publisher's command does only with the option `--lung-filter`. RTsegmentator now calls the functions of the publisher's `dataprocessing.py`. Given the same files, the original program with MONAI 0.8 and ours drew the same volumes on the three cases that we compared (lung_005, lung_006 and lung_014).

Test: the first ten labelled cases of [Medical Segmentation Decathlon](http://medicaldecathlon.com/) Task06 (CC BY-SA 4.0).

| Dice, lung_ | 001 | 003 | 004 | 005 | 006 | 009 | 010 | 014 | 015 | 016 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Before | 0.29 | 0.36 | 0.48 | 0.66 | 0.66 | 0.33 | 0.77 | 0.79 | 0.73 | 0.54 | 0.561 |
| After | 0.52 | 0.44 | 0.68 | 0.52 | 0.00 | 0.82 | 0.81 | 0.53 | 0.74 | 0.75 | 0.582 |

Seven cases became better and three worse. In lung_006 the model now misses the tumour of 4.2 mL and marks 21.5 mL of the chest wall. In lung_005 and lung_014 the contour is almost three times as large as the reference. The publisher's program does the same in these cases, so they are errors of the model. The result is a list of candidates that a physician has to check, not a target volume.

### Names of the pelvic bones, MRAnnotator

`mrannotator_pelvis_prostate_mr` called class 1 "FemoralHeads" and class 2 "Ilium". The [class table of the publisher](https://github.com/lzl199704/MRAnnotator#readme) says "upper_femora" and "pelvis". On a public axial T2 series ([TCGA-READ](https://doi.org/10.7937/K9/TCIA.2016.F7PPNPNU), CC BY 3.0) class 1 reached from the femoral head into the shaft, and class 2 held the ischium and the acetabulum as well as the ilium. The names are now `Femora_Upper` and `Bone_Pelvic`. The contours did not change.

### Names of the CERR head and neck organs on CT

`cerr_ct_hn_smit` numbered its 16 structures, because the repository of the model does not name them. The publisher names them in a [notebook](https://github.com/cerr/pyCERR-Notebooks/blob/main/03_autosegmentation/autosegment_CT_HN_SMIT.ipynb). We compared each class with the reference contours of the first five cases of [HaN-Seg](https://doi.org/10.5281/zenodo.7442914) (CC BY-NC-ND 4.0) and looked at the pictures. Left was left in every pair of every case.

- Twelve names of the publisher fit. Mean Dice with the reference: brainstem 0.80, left and right parotid gland 0.78 and 0.76, left and right submandibular gland 0.78 and 0.71, mandible 0.84, oral cavity 0.83. HaN-Seg has no masseter, no brachial plexus and no whole larynx. For these five the pictures and the side fit.
- Class 13 is the thyroid gland (Dice 0.78), not the thyroid cartilage.
- Classes 9 and 10 are the medial pterygoid muscles, not the lateral ones. On two of the cases the `head_muscles` model of TotalSegmentator agreed with a Dice of 0.80 to 0.84, against 0.04 or less for the lateral muscles.
- Class 8 fills the spinal canal, not only the cord (Dice with the cord 0.33). It is called `SpinalCanal`.

The publisher trained the model on planning CT in head-first supine position and warns of poorer results on diagnostic CT and in other positions. The description now says so.

### CERR rectal tumour on MR

pyCERR keeps the largest part of the mask of `cerr_mr_rectum_gtv_smit` and fills its holes. RTsegmentator exported the mask as it came from the network. It now does what pyCERR does. The description asks for an axial oblique T2 image, as the publisher does.

We found no public T2 series with a reference contour of a rectal tumour. We looked at three axial T2 series of one patient of [TCGA-READ](https://doi.org/10.7937/K9/TCIA.2016.F7PPNPNU) (CC BY 3.0). On the pelvic series without fat suppression the old mask had 25.1 mL, with parts in the wall of the rectum, in other bowel loops and in the penis. Only the part of 15.4 mL in the rectum remained. Two series with fat suppression, one of the pelvis and one of the upper abdomen, gave a false contour before and after the repair. The model does not refuse such an image.

### Lymphoma models on CT

Two steps differed from the publishers.

- **Part of the CT:** `isrt_ct_resunet`, `isrt_ct_segresnet`, `isrt_ct_swinunetr` and `pediatric_thoracic_lymphoma` got only a box around the lungs, with 32 pixels and 16 slices around it. The publishers have no such step. Lymphoma in the neck or below the lungs could not be drawn there. The four tasks now get the whole CT and no longer need the lung model of Raidionics.
- **Voxel size of the ISRT models:** the networks learned from images with voxels of 1 × 1 × 2.5 mm, as the [README of the publisher](https://github.com/xtie97/ISRT-CTV-AutoSeg) says under "Preprocessing". RTsegmentator gave them the voxels of the CT. The publisher's own program now resamples the CT and brings the result back to it.

The networks now also get axial slices when the series is sagittal or coronal. One CT, stored as an axial and as a sagittal series, gave a Dice of 0.97 between both results of `isrt_ct_resunet`. An ISRT task stops with a message if one of its three model files is missing.

**Test with lymphoma contours.** We used the first three CTs of a [public set of children with lymphoma](https://doi.org/10.5281/zenodo.7075320) (CC BY 4.0). Radiology residents contoured the lymphoma, not a target volume. The table gives the part of this lymphoma that lies inside the contour of the ISRT model.

| Lymphoma inside the contour, before / after | Case 001 (48 mL) | Case 002 (378 mL) | Case 003 (148 mL) |
| --- | --- | --- | --- |
| `isrt_ct_resunet` | 0.66 / 0.98 | 0.09 / 0.82 | 0.15 / 0.98 |
| `isrt_ct_segresnet` | 0.73 / 0.99 | 0.22 / 0.82 | 0.01 / 0.98 |
| `isrt_ct_swinunetr` | 0.65 / 0.98 | 0.10 / 0.85 | 0.05 / 0.98 |

In case 001 the whole CT without the right voxel size gave only 0.62 for `isrt_ct_resunet`, so the voxel size was the main fault. The contours became larger, for example from 92 to 275 mL in this case. A CTV is larger than the visible lymphoma, and we have no reference to say how large it should be.

**Test with thick slices.** On a CT with slices of 5 mm ([Mediastinal-Lymph-Node-SEG](https://doi.org/10.7937/qvaz-ja09), CC BY 4.0, case 0002) the old contours were wrong. They included 169 mL (`isrt_ct_resunet`), 1018 mL (`isrt_ct_segresnet`) and 165 mL (`isrt_ct_swinunetr`) of breast tissue. The new contours lie in the mediastinum and the hila only.

**Graphics memory.** The publisher's program calculates 8 windows of the image at once. This needed more than 24 GiB for `isrt_ct_swinunetr`. RTsegmentator now calculates 4 at once. On the first test patient of [LCTSC](https://doi.org/10.7937/K9/TCIA.2017.3R3FVZ08) (CC BY 3.0) this changed 10 of 217,322 voxels for `isrt_ct_resunet` and 3 of 225,110 for `isrt_ct_segresnet`, from rounding. The highest use in 14 runs was 14.3 GiB (`isrt_ct_resunet`), 13.9 GiB (`isrt_ct_segresnet`) and 14.4 GiB (`isrt_ct_swinunetr`). A card with 16 GB is enough for a CT like these, with up to 425 slices. One run took 3 to 9 minutes.

**`pediatric_thoracic_lymphoma`:** the model learned from these 30 CTs, so its Dice here is higher than in a new patient. The test only compares the two programs. The Dice before / after was 0.884 / 0.885, 0.934 / 0.933, 0.938 / 0.938 in cases 001 to 003. A run with the whole CT took 8 to 11 minutes instead of 6 to 8 minutes, and 2.6 GiB of graphics memory.

### Heart on cine MR, M&Ms Challenge

`mnms_cardiac_cine_mr` ran only the five 3D networks of the release. The [publisher](https://zenodo.org/records/4288464) averages them with five 2D networks from the same archive. RTsegmentator now runs both and joins them with `nnUNet_ensemble`. The description asks for short-axis cine MRI. An installation from an earlier version has to download the archive (2.3 GB) again, because it holds only the 3D part.

Test: the end-diastolic image of the first ten test patients of ACDC (patients 101 to 110, from a [public copy](https://huggingface.co/datasets/YongchengYAO/ACDC), CC BY-NC-SA 4.0).

| Mean Dice | Before | After |
| --- | --- | --- |
| Cavity of the left ventricle | 0.939 | 0.947 |
| Myocardium | 0.818 | 0.829 |
| Right ventricle | 0.860 | 0.900 |
| All three | 0.872 | 0.892 |

Eight patients became better, one stayed the same and one became worse (0.879 to 0.861).

### CERR lung organs at risk on CT

pyCERR brings every slice to 512 × 512 pixels before `cerr_ct_lung_oar_mrrn` and keeps only the largest part of each organ afterwards. RTsegmentator left out both steps. It had also switched the network to evaluation mode, which the publisher's program does not do. All three points now follow the publisher. A second run gave the same contours. The description asks for axial planning CT in head-first supine position.

Test: the first six test patients of [LCTSC](https://doi.org/10.7937/K9/TCIA.2017.3R3FVZ08) (CC BY 3.0), which have reference contours of five organs.

| Mean Dice | Before | Publisher's steps, evaluation mode | After |
| --- | --- | --- | --- |
| Left lung | 0.952 | 0.953 | 0.954 |
| Right lung | 0.956 | 0.956 | 0.955 |
| Heart | 0.931 | 0.931 | 0.932 |
| Esophagus | 0.726 | 0.683 | 0.741 |
| Spinal cord | 0.712 | 0.723 | 0.778 |
| All five | 0.856 | 0.849 | 0.872 |

In evaluation mode the esophagus was broken in two of the six patients, and only its largest part stayed. For the first two patients we also cut the CT to 400 × 400 pixels: mean Dice 0.844 before and 0.862 after.

## TotalSegmentator 3 (2026-12-25)

RTsegmentator stays on TotalSegmentator 2.18.0, the newest version on PyPI. The authors list the GitHub tag `v3.0.1` (commit `f3f68e2eaedaad338ef34465c4a60c786b3b6b6c`) as an [intermediate release that was never on PyPI](https://github.com/wasserth/TotalSegmentator/blob/bc73e9042d1fa6d7764b89dc9fc3d108eb8b0b5b/CHANGELOG.md). Its MR model (datasets 870 and 871) is not in their development branch for version 3.1 (commit `bc73e9042d1fa6d7764b89dc9fc3d108eb8b0b5b`), which has another one (dataset 865). Version 2.18.0 has no option to run either.

We ran the three versions through `run_task.py` on a GeForce RTX 2080 Ti with one public pelvic CT and 14 public MR series: eight of the abdomen ([CHAOS](https://doi.org/10.5281/zenodo.3431873), CC BY-NC-SA 4.0), three of the lumbar spine ([SPIDER](https://doi.org/10.5281/zenodo.10159290), CC BY 4.0) and three of the pelvis (Imaging Data Commons, [CC-Tumor-Heterogeneity](https://doi.org/10.7937/erz5-qz59) and [CPTAC-UCEC](https://doi.org/10.7937/k9/tcia.2018.3r3juisw), CC BY).

| Mean Dice against the published contours | 2.18.0 | 3.0.1 | 3.1 development |
| --- | --- | --- | --- |
| Liver, kidneys and spleen, 4 T1 series | 0.850 | 0.851 | 0.865 |
| Liver, kidneys and spleen, 4 T2 series | 0.892 | 0.914 | 0.918 |
| Intervertebral discs, 3 lumbar series | 0.630 | 0.629 | no such structure |

- **CT:** `total_v3` of 2.18.0 and `total` of 3.0.1 are the same model. With the same resampling of the image, 271 of 3.3 million segmented voxels differed. Version 3 resamples with order 3 instead of 1. With that default, the Dice between the two versions was at least 0.97 for every structure above 1 mL.
- **MR of the pelvis:** in all three series, every version drew part of the uterus or tumour as bladder or colon. The two newer models covered more of the gluteus maximus.
- **MR of the spine:** `vertebrae` of the present `total_mr` holds the vertebral bodies only. The model for 3.1 draws each vertebra with its arch under its own name (mean Dice 0.885 for all vertebrae together).

Before a switch to version 3.1:

1. Wait until it is on PyPI. It needs Python 3.11 and nnU-Net 2.9. The container has Python 3.10.
2. `total` and `total_mr` become other models with other structures (119 and 73), and `total_v3` disappears. Keep the names of the portal on their present models: `total` runs `total_v2`, `total_v3` runs `total_5parts_LEGACY`, and `total_mr` runs `total_v2_mr`. Give the new models new names. `target_engine/models.py` and the check for a sixth lumbar vertebra in `app.py` depend on these names.
3. The new weights are `.safetensors` files. `local_runtime.py` deletes a weight folder without a `.pth` file as an incomplete download.
4. `thigh_shoulder_muscles`, `thigh_shoulder_muscles_mr`, `aortic_dissection` and `renal_arteries` no longer need a licence key. Update the lists in `portal_compute.py` and `colab_backend.py`.

## Prompted models (2026-12-26)

### nnInteractive v2.0

`nninteractive_v2_prompted` runs the v2.0 weights with nninteractive 2.9.0. The publisher [names v2.0 as the default model](https://github.com/MIC-DKFZ/nnInteractive). `nninteractive_v1_prompted` keeps its program, its weights and its results, so older requests still work.

- Program: tag `v2.9.0`, commit `cb2c0874f71690bb6fa5f6ccf20f1f8e1e062863`, Apache-2.0. It needs blosc2 4.15 or later.
- Weights: Hugging Face revision `363751c68475583a239472aa9fbcf1dc3e8b2ff7`, 410,830,829 bytes, SHA-256 `72d0ab9e82da353b590aab0983d2f172bcec3de7f7d74f9ea3479a1d5c08442a`, CC BY-NC-SA 4.0 (non-commercial).
- Prompts are the same as for v1.0: positive and negative points, or a box on one axial slice.
- The publisher withdrew v2.1 one day after its release. It is not used here.

We compared v1.0 (program 2.5.1) and v2.0 (program 2.9.0) on 2026-12-26 with identical prompts. Every prompt ran through `run_task.py` on a GeForce RTX 2080 Ti with 11 GB, from DICOM to an RTSTRUCT that the converter checked against the source grid. The runner then predicted once, after the last prompt; v2.0 now predicts after each prompt (see below). The table shows the Dice against the published contour as v1.0 / v2.0. For v1.0 it comes from the mask of the model, for v2.0 from the RTSTRUCT.

| Structure | One point | Second point on the error of v1.0 | Second point on the error of v2.0 | Box | Mean |
| --- | --- | --- | --- | --- | --- |
| Liver, CT | 0.00 / 0.00 | 0.81 / 0.94 | 0.11 / 0.94 | 0.82 / 0.84 | 0.44 / 0.68 |
| Gallbladder, CT | 0.81 / 0.90 | 0.84 / 0.90 | 0.81 / 0.86 | 0.86 / 0.87 | 0.83 / 0.88 |
| Mediastinal lymph-node mass, CT | 0.49 / 0.48 | 0.57 / 0.72 | 0.57 / 0.72 | 0.50 / 0.54 | 0.53 / 0.61 |
| Prostate, T2 MR | 0.61 / 0.88 | 0.81 / 0.91 | 0.78 / 0.90 | 0.82 / 0.88 | 0.75 / 0.89 |
| Peripheral zone of the prostate, T2 MR | 0.32 / 0.37 | 0.22 / 0.68 | 0.17 / 0.49 | 0.36 / 0.64 | 0.26 / 0.54 |
| Prostate lesion, T2 MR | 0.10 / 0.09 | 0.36 / 0.31 | 0.33 / 0.38 | 0.15 / 0.19 | 0.24 / 0.24 |
| Mean of the six | | | | | 0.51 / 0.64 |

Each structure comes from one public case, so the table is a technical comparison and says nothing about clinical accuracy. The images are from [Pediatric-CT-SEG](https://doi.org/10.7937/TCIA.X0H0-1706), [Mediastinal-Lymph-Node-SEG](https://doi.org/10.7937/QVAZ-JA09), [Prostate-MRI-US-Biopsy](https://doi.org/10.7937/TCIA.2020.A61IOC1A) and [QIN-PROSTATE-Repeatability](https://doi.org/10.7937/K9/TCIA.2018.MR1CKGND), all CC BY 4.0.

- **v2.0 was not better with every prompt.** With one point in the lymph-node mass and with two of the four prompts in the lesion it was slightly worse.
- **A single point is not enough for a large organ.** We set 26 single points in the livers of two public CT series, directly with the models. v1.0 reached a Dice of 0.8 with 10 of them and v2.0 with 14. None of the 5 points within 5 mm of a contrast-filled vessel reached it. Often the model drew only a vessel or a small part.
- **A single point can also select too much.** One point in the 2 mL lesion gave 30 mL with v1.0 and 41 mL with v2.0. One point in the 6 mL reference of the peripheral zone gave 30 mL and 24 mL.

#### Axis order of v2.0

The runner gives v2.0 the image as slice, row, column, like the example of the publisher. v1.0 keeps the order column, row, slice, so its results stay the same.

We chose the order for v2.0 with a separate test on 2026-12-26: 32 structures from 20 public cases, 16 on CT and 16 on MR, that we had not used before. Each structure got one point, a point with a correction, and a box. The prompts were the same in both orders. We had fixed the rule before the test: the publisher's order is used if its mean Dice is higher and no group is more than 0.05 lower.

| Group | Structures | Column, row, slice | Slice, row, column | Difference |
| --- | --- | --- | --- | --- |
| Large organs | 8 | 0.842 | 0.866 | +0.024 |
| Small organs | 8 | 0.723 | 0.773 | +0.050 |
| Lymph nodes | 8 | 0.790 | 0.789 | -0.001 |
| Lesions | 8 | 0.594 | 0.606 | +0.012 |
| All | 32 | 0.737 | 0.759 | +0.021 |

- The difference had a standard deviation of 0.05 over the structures and ranged from -0.08 to +0.16. The 95% bootstrap interval of its mean, drawn over cases, was 0.005 to 0.038. So the gain is small. 16 structures gained more than 0.01 and 4 lost more than 0.01.
- An added point often made a good result worse. In the chosen order the Dice fell by more than 0.1 with 7 of 27 negative and 3 of 37 positive corrections. In one liver it fell from 0.96 to 0.00 after a negative point and to 0.14 after a second positive point. The runner then predicted once, after the last point. The next section describes the repair.
- The publisher trained the model on many public data sets. We did not check whether these cases were among them.
- The images are from Pediatric-CT-SEG, Mediastinal-Lymph-Node-SEG, [Colorectal-Liver-Metastases](https://doi.org/10.7937/QXK2-QG03), [HCC-TACE-Seg](https://doi.org/10.7937/TCIA.5FNA-0924), [Vestibular-Schwannoma-SEG](https://doi.org/10.7937/TCIA.9YTJ-5Q73) and Prostate-MRI-US-Biopsy (CC BY 4.0), [C4KC-KiTS](https://doi.org/10.7937/TCIA.2019.IX49E8NX) (CC BY 3.0), [CHAOS](https://doi.org/10.5281/zenodo.3431873) (CC BY-NC-SA 4.0), [HNTS-MRG 2024](https://doi.org/10.5281/zenodo.11199559) (CC BY-NC 4.0) and [TotalSegmentator MRI](https://doi.org/10.5281/zenodo.14710732) (CC BY-NC-SA 2.0).

#### One prediction for each prompt

`nninteractive_v2_prompted` now predicts after each prompt, in the order box, positive points, negative points. Each prompt corrects the mask of the prompts before it, as in the publisher's interactive program. Before, the runner predicted once, after the last prompt. The program centres a prediction on the last prompt, so a negative point beside the structure moved the only prediction away from it.

We compared both ways on 2026-12-26 with the 32 structures of the axis-order test, directly with the models on a data centre GPU with 47 GB. We had fixed the rule before the test, for each version on its own: one prediction for each prompt is used if the mean Dice with more than one prompt is not lower. The table shows the mean Dice over the 32 structures.

| Prompts | v2.0, one prediction | v2.0, one for each prompt | v1.0, one prediction | v1.0, one for each prompt |
| --- | --- | --- | --- | --- |
| Point and a correction on the error | 0.743 | 0.807 | 0.646 | 0.655 |
| Point and one negative point | 0.731 | 0.758 | 0.604 | 0.609 |
| Point and two negative points | 0.740 | 0.764 | 0.659 | 0.610 |
| Box and one negative point | 0.781 | 0.790 | 0.713 | 0.731 |
| Mean | 0.749 | 0.780 | 0.656 | 0.651 |

- **v2.0 predicts after each prompt.** The Dice fell by more than 0.1 below the result of the first prompt with 15 of 160 added prompts before and with none after the repair. The largest fall is now 0.04.
- The mean gain of v2.0 comes mostly from one liver, where the Dice rose from 0.25 to 0.96. Without it the gain is 0.009. The 95% bootstrap interval of the mean difference, drawn over cases, was -0.018 to 0.082. 17 structures gained more than 0.01 and 3 lost more than 0.01.
- If the first prompt selects the wrong object, a negative point may not repair it. In one lesion a single point gave a Dice of 0.02 and a negative point left it at 0.03. The old way reached 0.72 there. Use a box in such a case.
- **v1.0 keeps one prediction after the last prompt,** because its mean was not higher the other way.
- A smaller check of v2.0 went through `run_task.py`, from DICOM to RTSTRUCT: six structures of four CT and MR series, each with a point or a box and one negative point. All 12 prompts gave a contour with the new runner. The old runner gave none for one of them. The mean Dice was 0.62 before and 0.61 after the repair.
- With one prompt nothing changes. Program 2.5.1 of v1.0 places some of its prediction windows at random, so v1.0 can give different masks for the same prompt. With 7 of 32 boxes and 1 of 32 points two equal runs differed, once by 0.20 in Dice. Program 2.9.0 of v2.0 uses a fixed seed. Its Dice changed by at most 0.007 when we started the program again.

#### Acceptance of v2.0

The orientation audit passed on 2026-12-26 on a public CT (liver, Dice 0.94) and a public MR (prostate, Dice 0.90), with the final axis order. PET was not tested. The records are `models/validation/nninteractive_v2_prompted.json` and `models/orientation-validation/nninteractive_v2_prompted.json`. A server offers the task only when both records are in its own model folder.

### Medical-SAM3 stays on checkpoint 5

`medical_sam3_3d_prompted` keeps `checkpoint_3D.pt` (checkpoint 5) and its program. The publisher now names `checkpoint_3D_checkpoint8.pt` (checkpoint 8) and removed checkpoint 5 from the main page as superseded. The pinned revision still offers checkpoint 5 with the same size and SHA-256.

We compared both on 2026-12-26 with 17 structures from nine public series. Each structure got the same box and the same text, and every run went through `run_task.py` from DICOM to the checked RTSTRUCT. The model fills eight slices around the box, so the Dice was taken in these slices. We had fixed the rule before the test: checkpoint 8 is used only if no result is lost, the mean Dice is not lower and no group is more than 0.05 lower.

| Group | Structures | Checkpoint 5 | Checkpoint 8 | Difference |
| --- | --- | --- | --- | --- |
| Liver, spleen and kidneys, CT | 6 | 0.882 | 0.963 | +0.082 |
| Gallbladder and pancreas, CT | 4 | 0.700 | 0.703 | +0.004 |
| Liver metastases and mediastinal lymph nodes, CT | 4 | 0.570 | 0.438 | -0.132 |
| Prostate, T2 MR | 3 | 0.958 | 0.957 | -0.001 |
| All | 17 | 0.779 | 0.777 | -0.002 |

- **Checkpoint 8 was better in large organs and worse in lesions and nodes.** In one lymph-node mass the Dice fell from 0.76 to 0.32, in one kidney it rose from 0.65 to 0.96. By the rule, checkpoint 5 stays.
- All 34 runs gave an RTSTRUCT. Checkpoint 5 needed 7.2 GB of graphics memory and checkpoint 8 needed 6.3 GB. Both needed about 15 GB of main memory.
- Checkpoint 8 ran with program commit `b610242cf814016191403986f2f58483b4d707fc` and the publisher's image size of 504. Checkpoint 5 uses 1008.
- `checkpoint_2D_ConMoAE_B5.pt` (December 2026) works on single slices and takes text only. It does not replace the 3D model.
- The images are from Pediatric-CT-SEG, Colorectal-Liver-Metastases, Mediastinal-Lymph-Node-SEG, Prostate-MRI-US-Biopsy and QIN-PROSTATE-Repeatability, all CC BY 4.0. We did not check whether the publisher trained on them.

### Repairs after an audit of the prompted models

An outside audit on 2026-12-26 compared our runners with the publishers' programs. The faults below were in our runners, not in the models. For each one we ran the old and the repaired runner through `run_task.py`, from DICOM to RTSTRUCT, on a data centre GPU with 47 GB. Both got the same public images with reference contours and the same prompts: a box 2 pixels wider than the reference on the slice with its largest area, or one click at the most central point of this slice. We had fixed the rule before the runs: a repair is used if every structure that had a result keeps one and the mean Dice is not lower by more than 0.02.

These are technical comparisons on a few cases. They say nothing about clinical accuracy.

#### MedSAM2: contours in the wrong place, and the program of another checkpoint

`medsam2_ct_lesion_prompted` had two faults.

1. It gave a contour in the wrong place for every CT that is not 512 x 512. The runner converted the points and the box to the size that the model uses, and the publisher's program then converted them again. The runner now gives the program the coordinates of the source image.
2. The runner followed the publisher's program for another checkpoint. Our checkpoint, `medsam2_FLARE25_RECIST_baseline.pt`, belongs to `medsam2_infer_CT_lesion_npz_recist.py`. This program first turns the prompt into a contour of its slice. It then propagates this contour, not the prompt, in both directions and keeps all parts of the result. Our runner propagated the prompt and kept only the largest part, so it could delete the lesion at the prompt and keep another structure. The runner now does the same as the publisher's program, also when it resizes the slices.

| CT | Prompts | Before | First repair | Both repairs |
| --- | --- | --- | --- | --- |
| 768 x 768, four tumours | 8 | 0.00 | 0.79 | 0.78 |
| Cut to 400 x 352, four lesions and nodes | 8 | 0.01 | 0.60 | 0.61 |
| 512 x 512, one liver metastasis | 2 | 0.62 | 0.62, the same contours | 0.63 |

The numbers are the mean Dice.

- **Before the first repair, 15 of the 16 contours on images of another size did not touch the target at all.** The job ended without a warning. Delete such contours from earlier versions and run the task again.
- With both repairs the Dice of these 16 prompts was 0.32 to 0.95.
- We compared three ways to treat the parts of the result on 48 prompts: the 18 of the table, and a box and a click for five further liver metastases and ten further lymph nodes. We had written the rule before the runs: all parts stay, as in the publisher's program, unless the mean Dice with only the part at the prompt is higher by more than 0.02. It was 0.714 with all parts, 0.713 with the part at the prompt and 0.713 with the largest part. So all parts stay, and you must check for contours elsewhere.
- We also ran the publisher's program itself on one CT of 768 x 768 and one of 512 x 512, with a box and with five points. Our runner gave exactly the same voxels.
- In the further prompts the mean Dice was 0.88 in the metastases and 0.66 in the lymph nodes. In the nodes a box (0.72) was better than a click (0.60).
- The 768 x 768 series are two CTs of [CPTAC-CCRCC](https://doi.org/10.7937/K9/TCIA.2018.OBLAMN27) with the [tumour contours of its annotations](https://doi.org/10.7937/SKQ4-QX48) (both CC BY 4.0). The others are from Colorectal-Liver-Metastases and Mediastinal-Lymph-Node-SEG.

#### Medical-SAM2: frames scaled twice, and the wrong part kept

`medical_sam2_prompted_ct` had two faults, and it resized the frames with another filter than the publisher's program (now the same).

1. The runner scaled the frames to 0 to 1 and normalized them. The publisher's program did the same again, so the model saw an almost uniform image. The program now gets frames from 0 to 255, as in the publisher's data loader.
2. The runner kept only the largest connected part of the result. After the first repair the model often drew the right organ and also a larger wrong part, so the right one was deleted. The runner now keeps the part at the prompt: the parts under the positive points, or the part with the most voxels inside the box. Voxels that touch with an edge or a corner belong together. If the model draws nothing there, the task stops with a message.

The table shows the mean Dice over 28 prompts, a box and a click for each of 14 structures on six public CT series (Pediatric-CT-SEG, Colorectal-Liver-Metastases, Mediastinal-Lymph-Node-SEG).

| Prompts | Before | First repair only | First repair, all parts kept | Both repairs | Both repairs and the publisher's filter (now) |
| --- | --- | --- | --- | --- | --- |
| Box, 10 organs | 0.41 | 0.45 | 0.53 | 0.81 | 0.81 |
| Click, 10 organs | 0.10 | 0.41 | 0.40 | 0.44 | 0.41 |
| Box, 4 tumours and lymph nodes | 0.30 | 0.14 | 0.17 | 0.32 | 0.34 |
| Click, 4 tumours and lymph nodes | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 |
| All 28 | 0.23 | 0.33 | 0.36 | 0.49 | 0.49 |

- The publisher's program keeps all parts. Our rule was to use the way with the highest mean Dice, or the publisher's way if the difference was at most 0.005. We wrote this rule before the runs that compare the parts, but after we had seen 24 of the 56 runs of the first repair.
- **Use a box around one organ.** With both repairs and the filter, 3 of 14 boxes and 10 of 14 clicks still have a Dice below 0.5. With a click the model often draws much of the body.
- **Do not use it for tumours or lymph nodes.** The best of these eight prompts reached 0.77, the other seven at most 0.36.
- MedSAM2 is another model. The program of its checkpoint keeps all parts, and our runner does the same.

#### SAT3D: did not start, and prepared the image differently

`sat3d_prompted` stopped with an error when its program came from `rtseg-models`. The publisher renamed a function on 2026-09-14, and our runner still looked for the old name. The runner now works with both versions.

It also prepared the image differently from the publisher. The program now gets the image in RAS order, a CT clipped to -1000 to 1000 HU, and the whole cube of 128 voxels normalized with the mean and standard deviation of its voxels above zero. Before, the runner used the order of the DICOM file, did not clip, and normalized only the voxels above zero.

We gave the old and the new preparation one click in each of 18 structures. The old runner got the repair of the name, because it does not start without it. The Dice is measured inside the cube.

| Structures | Mean Dice before | Mean Dice after |
| --- | --- | --- |
| CT, 4 tumours and lymph nodes | 0.36 | 0.43 |
| CT, 10 organs | 0.25 | 0.37 |
| MR, 3 prostates and a prostate lesion | 0.05 | 0.08 |
| All 18 | 0.23 | 0.32 |

- 10 structures gained more than 0.02 and 3 lost more than 0.02. One kidney fell from 0.57 to 0.16.
- **The results stay weak with one click.** 13 of 18 had a Dice below 0.5. The publisher trained the model on tumours, so organs are outside its purpose. We did not test more clicks.
- The cube lies around the middle of the positive points. If they are far apart, a point can lie outside it. The model then saw only the other points, or only a negative one. The job now stops and asks for points closer together or for one job for each structure.
- The images are from Pediatric-CT-SEG, Colorectal-Liver-Metastases, Mediastinal-Lymph-Node-SEG, Prostate-MRI-US-Biopsy and QIN-PROSTATE-Repeatability. PET was not tested.
- **`sat3d_prompted` now takes CT only.** A mean Dice of 0.08 on MR is not useful, and PET was not tested. The runner itself still prepares all three as the publisher does.

#### MedSAM ViT-B: another grey scale

`medsam_vit_b_box_2d` took the grey scale from percentiles of the boxed slice. The runner now does the same as the publisher's `pre_CT_MR.py`. On CT it uses the window from -160 to 240 HU. On MR and PET it uses the 0.5th and 99.5th percentile of the voxels above zero in the whole volume, and zero stays zero. After the resize to 1024 x 1024 the slice is scaled to 0 to 1 again. The result is calculated as in `MedSAM_Inference.py`: first the probabilities, then their enlargement to the size of the image. The modality comes from the DICOM series.

One box in each of 18 structures, Dice on the slice of the box:

| Structures | Mean Dice before | Mean Dice after |
| --- | --- | --- |
| CT, 4 tumours and lymph nodes | 0.74 | 0.84 |
| CT, 10 organs | 0.94 | 0.94 |
| MR, 3 prostates and a prostate lesion | 0.90 | 0.89 |
| All 18 | 0.89 | 0.91 |

5 structures gained more than 0.02 and 2 lost more than 0.02. One pancreas fell from 0.89 to 0.76. The images are the same as for SAT3D. PET was not tested.

We also ran the publisher's `MedSAM_Inference.py` itself on one slice of each of two CTs. Its contour and ours differed in 2 of 834 voxels in one slice and in no voxel in the other.

#### MedLSAM: the normalization of an older checkpoint

`medlsam_structseg_han_oars` normalized each slice with the mean and standard deviation of SAM. The publisher's program does this for the first MedSAM checkpoint. We install the newer one, which was trained on slices from 0 to 1, so the runner now gives it slices from 0 to 1.

We ran both ways on eight public head and neck CTs with reference contours: the first five cases of [HaN-Seg](https://doi.org/10.5281/zenodo.7442914) (CC BY-NC-ND 4.0, 11 structures) and cases 4 to 6 of the StructSeg set that the publisher supplies. The runner takes its examples from cases 1 to 3 of this set. We had fixed the rule before the runs: the way with the higher mean Dice is used. The mean rose from 0.35 to 0.41, and it rose in each of the eight cases.

| Structure | HaN-Seg, before | HaN-Seg, after | StructSeg, before | StructSeg, after |
| --- | --- | --- | --- | --- |
| Brainstem | 0.65 | 0.66 | 0.66 | 0.66 |
| Eyes, left / right | 0.59 / 0.63 | 0.71 / 0.68 | 0.61 / 0.59 | 0.70 / 0.71 |
| Parotids, left / right | 0.43 / 0.32 | 0.63 / 0.60 | 0.48 / 0.37 | 0.64 / 0.56 |
| Mandible | 0.09 | 0.30 | 0.04 / 0.18 | 0.42 / 0.37 |
| Spinal cord | 0.03 | 0.07 | 0.16 | 0.17 |
| Optic nerves, left / right | 0.20 / 0.18 | 0.17 / 0.17 | 0.25 / 0.28 | 0.24 / 0.20 |
| Chiasm | 0.18 | 0.14 | 0.32 | 0.25 |
| Pituitary | 0.16 | 0.17 | 0.34 | 0.33 |
| Lenses, left / right | no reference | no reference | 0.25 / 0.25 | 0.05 / 0.01 |
| Temporal lobes, left / right | no reference | no reference | 0.66 / 0.70 | 0.57 / 0.56 |
| Inner ears, left / right | no reference | no reference | 0.64 / 0.41 | 0.49 / 0.43 |
| Middle ears, left / right | no reference | no reference | 0.61 / 0.52 | 0.79 / 0.73 |
| TMJs, left / right | no reference | no reference | 0.34 / 0.26 | 0.49 / 0.40 |

- **The task is no longer offered.** The spinal cord and the mandible were clearly wrong in all eight CTs. Lenses, optic nerves, chiasm and pituitary were poor too. Versions 1.0.0 to 1.2.0 offered this model with even lower values: do not use its earlier contours.
- The runner gives MedSAM one box for each organ on all its slices. The publisher calls this Whole-Patch Localization. One box fits the mandible and the spinal cord badly, because their place changes from slice to slice. The [publication](https://arxiv.org/abs/2306.14752) reports the same: 0.12 for the spinal cord and 0.23 / 0.26 for the mandible with one box, and 0.35 and 0.67 / 0.66 with several boxes along the patient.
- We also tried several boxes for each organ on the first two HaN-Seg CTs. The mandible rose from 0.34 to 0.68 and from 0.27 to 0.60, but the spinal cord only from 0.06 to 0.26 and from 0.08 to 0.23. Optic nerves, chiasm and pituitary did not change. The task therefore stays off, and the runner keeps one box for each organ.

### Other prompted models

We compared every pin with the publisher's pages on 2026-12-26.

| Model | Result |
| --- | --- |
| MedSAM, MedSAM2, Medical-SAM2, SAM-Med2D, SAM-Med3D, SegVol, SAT3D, PAM, MedLSAM, NV-Segment-CTMR, NV-Reason-CT | The pin is the newest version. |
| NV-Segment-CT (VISTA3D) | The weights are the newest. Later program commits do not change inference. |
| UniverSeg | One later commit changes only the README. |
| BiomedParse v2 | The weights are unchanged. A later commit removes a dependency and adds training code. The weights need an account, so we did not test it. |
| VoxTell | v1.1 is the newest model. Program release 0.1.2 repairs a leak of graphics memory after errors and needs less main memory. The pin moved to it (commit `ebeec23a5d10d003b39dac64548e5f7b824a9588`). On 2026-12-26 the old and the new program gave the same contours for five prompts of the embedding bank on two CT and one MR series (Dice between them at least 0.9994). Other free text was not repeated. |

## NVIDIA NV-Segment automatic tasks (2026-10-15)

Four automatic tasks are integrated behind separate installation, acceptance and orientation gates. Acceptance and orientation markers are kept in the model bundle, not in this repository. The existing `vista3d_prompted_ct` source, runner and acceptance remain unchanged.

| Task | Input | Foreground labels | Scope |
|---|---|---:|---|
| `nv_segment_ct_auto` | CT | 117 | NV-Segment-CT automatic selection |
| `nv_segment_ctmr_ct_body` | CT | 117 | NV-Segment-CTMR `CT_BODY` |
| `nv_segment_ctmr_mri_body` | MR | 50 | NV-Segment-CTMR `MRI_BODY`, TotalSegmentator-MRI classes |
| `nv_segment_ctmr_mri_brain` | T1 MR | 132 | NV-Segment-CTMR `MRI_BRAIN`, LUMIR regions |

The publisher's automatic CT selection excludes 15 of 132 CT classes, including the solid-tumour heads: IDs 2, 16, 18, 20, 21, 23–27 and 128–132. Renal cyst labels use “Lesion candidate”. This mode does not generate automatic tumour targets. Brain's stated 133 classes include background; label 255 is a foreground region and is preserved. All exported labels use uint16 and retain the publisher's sparse IDs.

**Provenance and licences.** [NV-Segment-CT](https://huggingface.co/nvidia/NV-Segment-CT/tree/afb51518689f71e6abb367ee6301b2cd0225c66a) uses the NVIDIA Open Model License. Its checkpoint revision is `afb51518689f71e6abb367ee6301b2cd0225c66a`; `weights/vista3d/NV-Segment-CT/model.pt` is 871,970,895 bytes, SHA-256 `c92bab26d00b4a5d89fa8a383900cdeb88302fd318e5e816df0bbec7106d9a1b`. The [source](https://github.com/NVIDIA-Medtech/NV-Segment-CTMR/tree/f9f5f51b589e5dc9c23c453cf5138398e4084056) is pinned to `f9f5f51b589e5dc9c23c453cf5138398e4084056` under `sources/NV-Segment-CTMR/NV-Segment-CT`.

[NV-Segment-CTMR](https://huggingface.co/nvidia/NV-Segment-CTMR/tree/4fb8b4a6b2532be9f1c449a3726fe5440ab4213a) uses checkpoint revision `4fb8b4a6b2532be9f1c449a3726fe5440ab4213a`. `weights/vista3d/NV-Segment-CTMR/model.pt` is 871,950,375 bytes, SHA-256 `6c6d86a48a7a9d377ddb41d663d487cfedd6456df3b828ecd931e5cba5e71f99`. The [source](https://github.com/NVIDIA-Medtech/NV-Segment-CTMR/tree/cb921f5c58837c0f42a713855d68b32af88e1cdd) is pinned separately to `cb921f5c58837c0f42a713855d68b32af88e1cdd` under `sources/NV-Segment-CTMR-cb921f5c/NV-Segment-CTMR`. Code is Apache-2.0. The [weight licence, section 3.3](https://huggingface.co/nvidia/NV-Segment-CTMR/blob/4fb8b4a6b2532be9f1c449a3726fe5440ab4213a/LICENSE) restricts use to noncommercial research or evaluation, with the stated NVIDIA/affiliate exception. CTMR weights do not use the CT Open Model licence. Source-file and label-map hashes for all modes are recorded in `nv_segment_manifest.json` and checked before inference.

**Runtime and brain preprocessing.** Segmentation uses `envs/lnq` (prepared with Python 3.11.14, PyTorch 2.13.0+cu130 and MONAI 1.6.0). The brain pipeline also needs `runtime-envs/nv-segment` (NumPy 1.26.4, SciPy 1.15.3, antspyx 0.6.1, Surfa 0.6.3 and pymedio 0.2.14), with its recorded package lock and lnq package linkage. These prepared runtime versions are provenance, not a claim of Pascal support. No packages or checkpoints are downloaded during a job.

Brain mode runs SynthStrip internally, then the publisher's N4/intensity-normalization and affine registration to the LUMIR template. It inverts the transform with nearest-neighbour labels and restores the exact original grid. Repairs are applied only to a job copy: MONAI point conversion, NaN background 0, strict checkpoint loading, uint16 export and exact inverse-grid dimensions. The output writer rejects noninteger, unknown or empty labels and grid mismatches.

SynthStrip 1.8 is extracted under `runtime-homes/nv-segment/synthstrip-1.8`; Docker is not needed for inference. Image digest: `sha256:ebbc177221194371f16362513ace68312a22922bb581bdfa618ac7ff9c1d2c06`. The standard checkpoint SHA-256 is `37417f802196186441aae3e7f385d94f8a98c64a88acaeaa2723af995c653e33`; the script SHA-256 is `fa18eb301568dc7c99bd9f69805545a7ce6d68e3fa3e1775c68053c9069cc4a1`. The [publisher](https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/#code) offers weights under MIT or CC BY 4.0; cite [Hoopes et al., NeuroImage 260 (2022), 119474](https://doi.org/10.1016/j.neuroimage.2022.119474).

**MRI sequence scope.** MRI_BODY selects the publisher's 50 TotalSegmentator-MRI classes. Sequence and field of view affect output; this integration establishes no sequence-specific performance. For brain, the [pinned model card](https://huggingface.co/nvidia/NV-Segment-CTMR/blob/4fb8b4a6b2532be9f1c449a3726fe5440ab4213a/README.md) specifies standard T1, while the [pinned source documentation](https://github.com/NVIDIA-Medtech/NV-Segment-CTMR/blob/cb921f5c58837c0f42a713855d68b32af88e1cdd/NV-Segment-CTMR/docs/README.md) also names T2 and FLAIR. The configured audit uses T1 only. Non-T1 brain acceptance remains unresolved.

**GPU acceptance (2026-10-15).** All four tasks passed the orientation audit and acceptance on public fixtures on an NVIDIA H100 (sm_90), and the validation sweep on a Quadro P6000 (Pascal sm_61, 24 GiB). RTSTRUCT ROI sets were identical on the two GPUs. The existing point-prompted `vista3d_prompted_ct` also passed on the P6000 with a point placed on the spleen of the public MSD spleen fixture.

| Task | Public fixture | H100 inference | RTSTRUCT ROIs | P6000 job (upload to RTSTRUCT) |
|---|---|---:|---:|---:|
| `nv_segment_ct_auto` | MSD lung_053 | 10.6 s | 100 | 498 s |
| `nv_segment_ct_auto` | KiTS19 case00000 | 16.4 s | 68 | — |
| `nv_segment_ctmr_ct_body` | KiTS19 case00000 | 13.0 s | 69 | 661 s |
| `nv_segment_ctmr_mri_body` | TotalSegmentator-MRI s0052 | 8.4 s | 21 | 81 s |
| `nv_segment_ctmr_mri_brain` | OpenNeuro ds002168 T1 | 4.9 s | 132 regions | 229 s |

Peak H100 memory reached 21.3 GiB (CT automatic, KiTS19). Agreement with TotalSegmentator `total` on the H100 (Dice; model agreement, not accuracy): NV-Segment-CT automatic gave liver 0.98, spleen 0.97, kidneys 0.95–0.96, aorta 0.93–0.94, pancreas 0.91–0.94 and whole lungs 0.91–0.98 on both CT fixtures. CTMR `CT_BODY` was similar except pancreas 0.35 on the chest CT, where the pancreas is only partly in the field of view. CTMR `MRI_BODY` against the TotalSegmentator-MRI s0052 reference labels gave liver 0.92, left/right lung 0.89/0.93 and spleen 0.77. Left/right placement of paired organs and of all brain hemisphere pairs was correct.

Small spurious labels occur: on the chest CT, NV-Segment-CT drew left/right femur (277/1,068 voxels) and hip (4/327 voxels) labels, and `MRI_BODY` drew a 489-voxel brain label in a torso MRI. Review every contour in its anatomical context. These technical results do not establish clinical or manuscript readiness.

**Orientation fixtures and acceptance.** The configured public DICOM fixtures are MSD lung for CT automatic, KiTS19 case00000 for CTMR CT body, TotalSegmentator-MRI s0052 for MRI body, and the existing `hippunfold-ds002168-T1w/dicom` fixture for brain. The latter contains 256 DICOM files and derives from the public [OpenNeuro ds002168 dataset](https://openneuro.org/datasets/ds002168); the publisher's separate brain NIfTI example is not used as a substitute for a DICOM round trip. The audit checks execution, source-grid conversion, physical contour round trips and model identity. It does not assess segmentation accuracy. See [operations](https://github.com/kstawiski/rtsegmentator/blob/main/docs/OPERATIONS.md) for marker generation and local/remote activation.

## NVIDIA NV-Reason-CT draft reports (2026-10-15)

Task `nv_reason_ct_report` produces JSON, Markdown and HTML for diagnostic chest/abdomen CT; it does not produce RTSTRUCTs. [Publisher and license](https://huggingface.co/nvidia/NV-Reason-CT): OpenMDW-1.1, revision `386b93e034983f6c1fc841a43833a1b6a0cd9c13`. The checkpoint SHA-256 is `655c15e59dfa1957f7d5f475b1702d689fb7107160f21256028391bb5f6e6ba5` (10,644,167,648 bytes).

Technical acceptance of this version on an H100 (2026-10-15, fast coverage): a chest report for public MSD lung CT with `total` segmentation; an abdomen report for public KiTS19 case 00000 in a report-only job, using the segmentation-guided crop after the publisher's lung-based crop fell back; no AI text for a pelvic CT without a supported region; and HTTP 400 for a CT series tagged as CBCT. Both generated reports' crops contained 100% of the segmented regional organs. Fast coverage took 156–270 s, model loading 19–23 s and warm-cache generation 57–64 s for about 400 tokens; a chest job took about 7 minutes. Peak model-process allocation was 11.2 GiB; plan for about 12 GiB, and the worker requires 14 GiB free before loading. A mixed job (`total` on a local Pascal GPU, report routed over SSH to an H100 worker) also completed in a production-like deployment. Greedy decoding is deterministic within one process but not bit-identical across processes, so repeated runs can word a report differently.

Known limitations:

- Without anatomical gating, the model describes organs outside the field of view. It can generate confident findings from unreadable input. Coverage masks can also be wrong.
- On public KiTS19 case 00000, it described a 7.8 mL (about 2.6 cm) renal tumour as a hypodensity “too small to characterize”. Segmentation checks do not validate diagnostic findings.
- CBCT is refused. A negative CBCT header check does not establish diagnostic image quality.
- Use an sm_80-class or newer CUDA GPU. A 24 GiB Pascal GPU could not run the model: bf16 SDPA exhausted memory, fp16 failed in cuDNN conv3d, and disabling cuDNN also exhausted memory. Per-task SSH routing supports a separate compatible worker.

TotalSegmentator `total --fast` (3 mm) is the default coverage mode, without an ROI subset; `RTSEG_NV_REASON_CT_COVERAGE_MODE=full` restores full resolution. On three test series (chest, abdomen, pelvis), fast and full coverage gave identical region decisions and per-organ statuses; fast took 140–270 s and full 223–378 s on the H100. Report availability uses `validation/nv_reason_ct_report.json`, independently of segmentation orientation markers. Radiologist review is required; technical acceptance and local drafting do not establish clinical or manuscript readiness.

## Spinal Cord Toolbox 7.4 (2026-12-26)

- The runner and the download catalog use SCT 7.4 of 5 December 2026, in `runtime-homes/sct/sct_7.4`. SCT 7.3
  can stay installed beside it.
- Four tasks have a new model. `sct_spinalcord` uses version 4.0 of the contrast-agnostic model.
  `sct_lesion_ms` uses release r20260703. `sct_sc_canal_t2` uses the SCT task `canal`, release r20260406, which
  accepts all MRI contrasts. `sct_spine` uses the models r20260730 of TotalSpineSeg 20261119, with the same labels.
  `sct_spinalcord` and `sct_lesion_ms` also need the detector `sc-crop` r20261113, which crops the image to the
  spinal cord.
- The other tasks keep their models. You can copy these model folders from
  `runtime-homes/sct/sct_7.3/data/deepseg_models` instead of downloading them again.
- SCT 7.4 installs `ultralytics` for the detector, which has the licence AGPL-3.0.
- `sct_lesion_ms_mp2rage` stays blocked. SCT asks for an image that is cropped around the spinal cord (30 mm in the
  axial plane, 5 mm along the slices). SCT 7.4 crops the image itself only for `spinalcord` and `lesion_ms`, and
  RTsegmentator does not make this crop either.
- The acceptance results of 2026-08-13 below are from SCT 7.3. An installation needs a new acceptance test with 7.4.

### Comparison of SCT 7.3 and 7.4 (2026-12-26)

Both versions ran through `run_task.py` on a data centre GPU with 47 GB. The images come from the public
[SCT test data](https://github.com/spinalcordtoolbox/sct_testing_data) (MIT licence) and
[SCT course data](https://github.com/spinalcordtoolbox/sct_tutorial_data) (public, without a stated licence). Nine
prostate MR images without a spinal cord were added: PCAMPMRI-00001 from TCIA (CC BY 4.0) and eight cases of
[MSD Task05_Prostate](http://medicaldecathlon.com/) (CC BY-SA 4.0). These are few images. They show that the
models work and where the versions differ, not how accurate they are.

| Task | Images | Result with 7.4 against 7.3 |
| --- | ---: | --- |
| `sct_spinalcord` | 11 | Dice between the versions 0.88 to 0.98. Against the four reference masks of the example data 7.4 was better each time: 0.987, 0.962, 0.950 and 0.924 (7.3: 0.980, 0.951, 0.946 and 0.865) |
| `sct_sc_canal_t2` | 5 | T2: Dice 0.97 to 0.98. T1: 26.7 mL instead of 11.4 mL, because 7.3 drew only the spinal cord. T2*: 14.5 instead of 17.3 mL |
| `sct_lesion_ms` | 4 | One image with MS: the same lesions, 0.73 instead of 0.60 mL (Dice 0.85). Two images without lesions: empty in both. One image with an artificial lesion: 6 voxels in 7.3, empty in 7.4 |
| `sct_spine` | 3 | Two neck images: the same 20 and 22 structures. One lumbar image: **7.3 named every vertebra two levels too low** |
| `sct_rootlets` | 2 | Identical, with the same level names |
| `sct_graymatter` | 2 | Dice at least 0.9997 |
| `sct_lesion_sci_t2`, `sct_lesion_ms_axial_t2` | 2 each | Dice at least 0.9998. In the image without a lesion both versions drew only the spinal cord |
| `sct_sc_lumbar_t2`, `sct_sc_epi` | 1 each | Identical |
| `sct_gm_sc_7t_t2star`, `sct_gm_wm_exvivo_t2` | 1 each | Identical. There is no public 7 T or ex vivo example, so these were 3 T images of living persons |

- **Vertebral levels.** The publisher marks the disc T9/T10 in the lumbar example. SCT 7.4 named this disc correctly,
  SCT 7.3 named it T11/T12. The image shows neither C2 nor the sacrum. Check the level names of `sct_spine` in such
  images with both versions.
- **Rootlets.** In a complete neck image the levels C2 to T1 matched the vertebrae. In a small image of 55 mm both
  versions named the rootlets one level higher than the publisher's manual mask. Check the level names in small images.
- **Images without a spinal cord.** In seven of the nine prostate images `sct_spinalcord` stopped with "No spinal cord
  detected" in SCT 7.4, which the portal reports as an empty result. In the other two it drew a false spinal cord (0.22 and
  0.02 mL). SCT 7.3 did this in one of the nine (0.04 mL). `sct_sc_canal_t2` drew a false canal in PCAMPMRI-00001 with
  both versions (7.4: 1.17 mL, 7.3: 0.43 mL).
- **EPI.** The outline of `sct_sc_epi` covered only a part of the spinal cord with both versions. The input was the mean
  of a series without motion correction.
- **Graphics memory.** `sct_spinalcord` needed up to 8.6 GiB with 7.4 (7.3: 3.3 GiB) and `sct_sc_canal_t2` up to 6.7 GiB
  (7.3: 2.6 GiB). `sct_gm_wm_exvivo_t2` needed more than 16 GiB for slices of 320 x 320 pixels with both versions, and
  we stopped it. The result in the table is from a small image.

### Acceptance with SCT 7.3 (2026-08-13)

- The official SCT 7.3 runtime and all 15 requested catalog-task checkpoint sets are installed.
- Fourteen single-series tasks are represented in `catalog/sct.json`. The T1+T2
  tumor/edema/cavity task is visible but blocked by its registered two-series input contract.
- `sct_spinalcord` passed H100 inference, non-empty RTSTRUCT conversion, source-SOP
  validation, model-specific DICOM identity, and patient-space orientation audit.
  The other installed tasks remain acceptance-gated until suitable sequence-specific
  public fixtures produce non-empty predictions; installation is not presented as proof.
- The complete runtime is a checksum-protected read-only SquashFS image on NFS at
  `runtime-homes/sct/sct-7.3.squashfs`, mounted at `runtime-homes/sct/sct_7.3`.
  The 17 GB worker-local staging tree was removed after mounted-runtime validation.

## GOUHFI 2.0 (2026-08-13)

- Official tag 2.0.0 source and both public Zenodo model archives were downloaded
  directly to NFS and matched the publisher's MD5 values. Each task uses all five folds.
- `gouhfi_v2_brain_mr` emitted all 35 released labels; its strictly validated
  RTSTRUCT has 35 non-empty ROIs and references 78 images from the selected series.
- `gouhfi_v2_dkt_mr` emitted all 62 bilateral DKT labels; its strictly validated
  RTSTRUCT has 62 non-empty ROIs and references 67 selected-series images.
- The portal path applies brain extraction and the official LIA/intensity conformation,
  runs official inference and postprocessing, restores results to native DICOM geometry,
  and applies the model-specific DICOM identity fields. Both orientation audits passed.
  This is a research model, not a clinically approved contouring system.
- The catalog now uses the source of release 2.0.1 (2026-12-26). The programs that
  the portal runs and both model archives are the same as in release 2.0.0.
- `gouhfi_v2_brain_mr` ran with this source on 2026-12-26 on a T1 MRI of the head
  (UPENN-GBM-00001, The Cancer Imaging Archive, CC BY 4.0): all 35 structures on 135
  images, in the right place, left and right correct. `gouhfi_v2_dkt_mr` was not repeated.

## SIAM v3 (2026-08-13)

- The current SIAM source and official `pred_DS108_LcsfP_Ano` five-fold archive
  are installed on NFS; the 5.1 GB archive matches Zenodo MD5
  `0c3ca6d0730a3dcb924e079af04474c3`.
- `siam_v3_head_mr_ct` ran all five folds on the H100 and produced all 17
  checkpoint labels. The 4,704,902-byte RTSTRUCT contains 17 non-empty ROIs,
  references 91 selected-series images, carries model-specific DICOM identity,
  and passed patient-space orientation validation.
- SIAM accepts MRI contrasts and CT, but the acceptance fixture was T1 MRI.
  Its anomaly output is retained as `Anomaly_Candidate`; it is not presented as
  a definitive tumour, lesion diagnosis, GTV or CTV.
- Repeated on 2026-12-26 with nnU-Net 2.8.1 on a T1 MRI of the head (UPENN-GBM-00001,
  The Cancer Imaging Archive, CC BY 4.0): all 17 structures in the right place, Dice at
  least 0.999 against nnU-Net 2.8.0.
- SIAM v0.4 (2026-12-15) is another product with 11 models, about 370 labels and
  20.4 GB of weights. The publisher states no licence for these weights, so the
  portal keeps the v0.3 model.

## FastSurferVINN (2026-08-13)

- The source of FastSurfer 2.5.4 and all three VINN view checkpoints are installed
  on NFS. The shared CUDA runtime needs only a small NFS-hosted `h5py` overlay.
- FastSurfer 2.6.1 of 11 November 2026 has the same checkpoints, label table and licence. Its code needs
  Python 3.12 and its package needs PyTorch 2.14, but the shared runtime has Python 3.11. The version stays at 2.5.4
  until FastSurfer has its own environment. Version 2.6.1 also removes labels outside the brain mask and corrects the
  side of separate white-matter islands, so its contours can differ.
- `fastsurfervinn_t1_mr` ran axial, coronal and sagittal inference on the H100,
  emitted 95 non-empty cortical/subcortical labels, and produced a 1,704,354-byte
  RTSTRUCT referencing 77 selected-series images.
- The wrapper requests native orientation, converts the upstream MGZ result to
  NIfTI without changing its affine, and nearest-neighbour restores labels to the
  original DICOM grid. Model-specific identity and strict orientation audits passed.
- The model expects a whole-head T1-weighted MRI. Outputs are research anatomy
  labels and do not define glioma, metastasis, GTV or CTV boundaries.

## TractSeg 2.10 (2026-08-13)

- Official source and all nine public pretrained archives are installed and
  checksum-indexed on NFS (1.3 GB total).
- The released peaks fixture ran successfully through the official CUDA path:
  all 72 tract channels were non-empty with 237,552 foreground voxels.
- The portal entry remains disabled with status
  `requires_diffusion_peaks_or_dwi_gradients`. TractSeg requires a 9-channel
  CSD/bedpostX peaks NIfTI, or raw 4D DWI plus matching b-values and b-vectors.
  A selected scalar 3D DICOM series cannot satisfy that contract, so no false
  RTSTRUCT acceptance is claimed.

## BraTS Toolkit legacy ensemble (2026-08-13)

- Official source commit `86e7fa89b48e965b6c23151931f88e074930f75e` is
  installed on NFS. All legacy image artifacts are stored under
  `images/brats-toolkit`; model preflight requires every one before reporting
  the family installed.
- The MIC-DKFZ image is an intact 2018 CUDA 9/PyTorch 0.4 environment. Its
  embedded CUDA kernels cannot execute on the H100, although the runtime sees
  the device. A documented compatibility patch maps its released checkpoint to
  CPU and makes the otherwise read-only `/params` tree writable through an NFS
  bind mount.
- Released fold-0 inference on `Brats18_TCIA10_639_1` passed. Output shape and
  affine exactly matched the 240x240x155 source, with labels 1, 2 and 4 all
  non-empty (103,221; 79,248; and 1,009 voxels respectively). Output SHA-256 is
  `ca13836cbeda6fff78546985dabf62fc9f0b37b75c5e6af381b8a1661d642150`.
- This is not selectable: all toolkit algorithms require skull-stripped,
  co-registered FLAIR, T1, T1c and T2 NIfTI inputs in SRI-24 space. The portal
  currently selects one DICOM series, so silently substituting or guessing the
  other channels would be unsafe.

## CEREBRUM-7T and DeepBrainSeg (2026-08-13)

- CEREBRUM-7T source and its included 14.9 MB HDF5 checkpoint are installed and
  checksum-indexed. The published inference performs voxelwise z-scoring using
  training-cohort mean and standard-deviation volumes, but those two volumes are
  absent from the repository/release. The model is therefore visible with the
  precise `missing_voxelwise_training_normalization` blocker; invented scalar
  normalization is not accepted as reproduction.
- The catalog's stale `mobarakol/DeepBrainSeg` URL was corrected to the actual
  `koriavinash1/DeepBrainSeg` upstream. Source, BraTS fixtures and all four 0.0.1
  checkpoints are on NFS; all four state dictionaries load successfully in the
  current PyTorch runtime. It remains input-contract blocked because inference
  requires registered T1, T1ce, T2 and FLAIR volumes plus a brain mask.

| Release | Input | Download state | Execution state |
|---|---|---|---|
| HNLNL 2D+3D ensemble | H&N planning CT | Complete 2D+3D five-fold release downloaded | **MIRROR TTA REMOVED (2026-10-15); re-validation required:** nnU-Net mirror test-time augmentation mixed left and right levels (laterality audit above), so predictions now use `--disable_tta`. Earlier: found and isolated a 516-slice 1.5-mm planning H&N CT. The exact portal branch was smoke-tested through all ten folds, probability-level 2D+3D averaging, published component postprocessing, RTSTRUCT serialization and cleanup. All 20 classes were nonempty and the strictly valid 20-ROI RTSTRUCT references 125 source images; the multi-gigabyte temporary probabilities were removed afterward. The exact numeric label order was recovered from `LevelNameList` in the paper's Europe PMC `DataSheet_2.zip` supplement: Ia, bilateral Ib/II/III/IVa/IVb/V, VIa/VIb/VIIa, and bilateral VIIb/VIII. |
| Choi TMLI | whole-body/planning CT | Existing five-fold Zenodo release; voxel-space geometry contract and anatomical review workflow | **GEOMETRY AND ONTOLOGY UNCONFIRMED (2026-10-15):** released training metadata use dummy 1 mm spacing and 219–275 × 512 × 512 arrays; the paper reports mean 1.113 × 1.113 mm pixels and 5 mm slices. The previous true-spacing input introduced about fivefold cranio-caudal scale mismatch. The runner now resamples HU at the paper scale, pads to at least 512 × 512, tests eight explicit LPS-axis flip variants, supplies a dummy identity-LPS/1 mm header, and restores labels to the original CT grid. GPU screening on an internal whole-body CT (2026-10-15; 2.7–11 min per fold after the geometry fix, previously 34–57 min) found no coherent variant: best mean inter-fold Dice 0.291 (variant 000) and 0.250 (110), and the five-fold ensemble failed the coherence screen. The intensity offset (+1024) matches the released intensity statistics. Default variant stays `unconfirmed`; the label map is not sent for clinical review while predictions are incoherent. The review sheet starts with component-based anatomical summaries and generates a reviewer CSV. Task remains disabled. See [geometry and review workflow](https://github.com/kstawiski/rtsegmentator/blob/main/docs/CHOI_LABEL_REVIEW.md). |
| CL-Net 235-class checkpoint | CT | Existing archive matches the current public release; no download repeated | **NODAL CHECKPOINTS ABSENT (2026-10-15):** [HF API](https://huggingface.co/api/models/legendchilli/clNet?blobs=true) revision `a18539d2a8473c0eca1b4e6160523b1de12c65f3`, `ckpt.zip` 985,573,570 bytes (939.916 MiB), SHA-256 `d6ab11b67236eb647e8f84c2daebbe33eb242693b9e49da85de706e42ec63c0d`. All seven decoder `bpr_scores.json` maps contain no LN labels; Task1007/Task1008 checkpoints remain absent. Source configuration includes 33 named nodal BPR entries and decoder index ranges, but no matching public nodal weight package. The 986 MB listing is the same archive, not a newer nodal release. |
| ISRT CT-only (ResUNet, SegResNet, SwinUNETR) | planning CT | All 9 weights downloaded; all three ensembles portal-integrated | **PASS:** each three-checkpoint ensemble produced a nonempty mask and valid RTSTRUCT: ResUNet 152,010 foreground voxels/112 referenced images; SegResNet 38,659/114; SwinUNETR 236,098/128 |
| ISRT PET fusion variants | registered planning CT + PET1, optionally PET2 | All 36 weights downloaded; four PET1-only ablation ensembles portal-integrated | **TECHNICAL PASS, DOMAIN WARNING:** same-Frame-of-Reference CT/PSMA-PET with BQML converted to SUVbw×1000. PET1 early/deform (48,177 voxels), early/rigid (13,996), late/deform (21,746), and late/rigid (29,898) each produced a valid one-ROI RTSTRUCT. The fixture lacks a distinct planning CT, so the AC CT was supplied for both CT channels; it is also outside the pediatric Hodgkin/FDG domain. The PET1+PET2 releases remain input-blocked because no longitudinal PET2 is available |
| Pediatric thoracic lymphoma | contrast CT | Full nnU-Net v1 export downloaded, MD5 verified, extracted, and portal-integrated | **PASS:** nonempty mask; valid one-ROI RTSTRUCT references 192 source images. Tested source is low-dose AC CT rather than pediatric contrast CT, so protocol warning is shown |
| SegRap 2023 Task 2 | paired noncontrast + contrast H&N CT | All five folds downloaded | **TECHNICAL PASS, INPUT WARNING:** the wrapper was repaired to use TotalSegmentator 2.17 for body cropping (upstream silently continued after its pinned TotalSegmentator failed). All five folds produced GTVp 34,720 and GTVnd 536 voxels; valid 2-ROI RTSTRUCT/56 refs. Only one appropriate planning H&N CT was available, so it was deliberately duplicated into native and contrast channels; this validates execution/geometry but not paired-contrast clinical performance |
| UWLAIR HNTS-MRG | pre/mid-RT T2 MRI | Full 28.5 GB, 20-model Dropbox ensemble downloaded, integrity-tested, and extracted | **PASS:** public HNTS-MRG24 patient 101. Pre-RT produced GTVp 3,529 and GTVn 21,767 voxels; valid 2-ROI RTSTRUCT/33 refs. Mid-RT produced GTVn 15,327 voxels; valid 1-ROI RTSTRUCT/29 refs. The single-series pre-RT 10-model ensemble is portal-integrated as `uwlair_hntsmrg_pre_t2`; a portal job completed with GTVp/GTVn RTSTRUCT and HTTP download. The source fixture is NIfTI-only, so RTSTRUCT geometry was validated against explicitly synthetic, geometry-faithful MR DICOM references. Mid-RT remains validation-only because it requires paired pre-RT image/mask registration inputs, not one selected series |
| WltyBY HNTS-MRG | T2 MRI | Source cloned; all five Task 1 and all five Task 2 weights downloaded and reconstructed into runnable nnU-Net exports | **PASS:** public HNTS-MRG24 patient 101. Task 1 produced GTVp 3,252 and GTVn 21,322 voxels; valid 2-ROI RTSTRUCT/32 refs. Task 2 (mid-RT T2 + registered pre-RT T2 + registered pre-RT mask) produced GTVn 13,311 voxels; valid 1-ROI RTSTRUCT/27 refs. RTSTRUCT geometry was tested against synthetic, geometry-faithful MR DICOM references because the public source is NIfTI/MHA only |
| elitap HNTS-MRG | T2 MRI | Source cloned; pre-RT and mid-RT checkpoints downloaded | **PASS:** pre-RT produced GTVp 2,982 and GTVn 22,897 voxels (valid 2-ROI RTSTRUCT/33 refs); mid-RT produced GTVn 13,738 voxels (valid 1-ROI RTSTRUCT/27 refs). The repository omitted the checkpoint's required `3d_fullres_oversample_4c` plan, recovered exactly from checkpoint metadata. Geometry was tested against synthetic DICOM references because the public fixture is NIfTI/MHA only |
| STU-Net HNTS-MRG | T2 MRI | Both Task 1 B and S release checkpoints downloaded and deserialized successfully | **REPRODUCTION BLOCKED BY RELEASE PACKAGING:** repository contains only raw nnU-Net-v1 training checkpoints. It omits task plans/properties, preprocessing configuration, inference wrapper, fold/export metadata, and a compatible trained-model directory; these cannot be recovered from either checkpoint. The generic STU-Net repository supplies architecture code but not the HNTS task preprocessing. Running with invented plans would not validate the released models and was intentionally rejected |
| lnq-segmenter inguinal-v1 | CT | Complete, checksum verified; portal-integrated fold 0 | **PASS:** complete 702-slice CT produced 494 candidate voxels (max probability 0.999660). Valid one-ROI RTSTRUCT references 35 source images. |
| lnq-segmenter abdominopelvic-v1 | CT | Complete, checksum verified; portal-integrated fold 0 | **PASS:** complete 702-slice CT produced 106 candidate voxels (max probability 0.997274). Valid one-ROI RTSTRUCT references 16 source images. |
| lnq-segmenter axillary-v1 | CT | Complete, checksum verified; portal-integrated fold 0 | **PASS:** complete 702-slice CT produced 704 candidate voxels (max probability 0.999568) and a strictly valid one-ROI RTSTRUCT. This demonstrates that the prior empty five-fold result was ensemble/fixture-sensitive rather than a broken checkpoint. |
| lnq-segmenter mediastinal-v1 | CT | Complete, checksum verified | **PASS:** five-fold inference on a geometry-preserving thoracic crop found 92 candidate voxels; restored full geometry and produced a valid one-ROI RTSTRUCT with 14 contour-image references |
| Bouget CT_Lungs / UNet-SW32 / AGUNet / AGUNet-APG | contrast CT | Source, exact 1.0 GB archive and isolated Python 3.7/TensorFlow 1.14 environment installed | CT_Lungs executes; UNet-SW32 and AGUNet each produced valid RTSTRUCTs (65 and 128 referenced images). APG executes with explicit zero priors and produced a valid RTSTRUCT (38 refs), but clinically meaningful priors cannot be generated because that model is unreleased. Upstream automatic CT_Lungs handoff also has a filename bug (`pred_` vs `labels_`) |
| Raidionics Bouget deployment | contrast CT | Lungs + lymph-node ONNX weights downloaded and portal-integrated | **PASS:** nonempty mask; valid one-ROI RTSTRUCT references 127 source images from the 702-slice DICOM CT. Repeated on 2026-12-26 with raidionicsseg 1.5.2 on the public CT MED_LYMPH_001 (every third slice): 11.9 mL, Dice 0.95 against raidionicsseg 1.3.0 |
| LNQ2023 probabilistic atlas | CT | Five-fold archive installed; H100 acceptance passed 2026-10-22 | The public archive (3,870,838,958 bytes, SHA-256 `ae0735e8444179deb51114dbf3fc469c854758f06849d69747985bbbaa3fecba`) is installed at `weights/lnq-atlas-20261015/` with five `checkpoint_best.pth` files, six atlas images, plans and `provenance.json`. Folds 0–4 passed strict CPU loading with no missing or unexpected keys (fold 0 `75ab8a6070b73abc6779cafed9104b9ca00326440a48ef792afd1196322cd127`, fold 1 `4a7a66e2770c317e2b1f34a149f4d0ea1a3831159d164b0808fa36bd02030c72`, fold 2 `bfb9c0c3eb48ec899cbeaf765e02bb91db9a7f8bfcbc5827fd78e4b20ff3124e`, fold 3 `5a02b9f2aec78571e6a348bd518899c60b921e30355d2a6a89d244cc5df3f0c9`, fold 4 `9d927c4a1be964ca3023804ccecaa70882be7f596e4d9be8ec464898802a2523`). `run_lnq_atlas.py` keeps registration, foreground-probability averaging and the published post-processing, then resamples onto the original CT. It requires nnU-Net 2.2.1 and dynamic-network-architectures 0.2 in `runtime-envs/lnq-atlas-ref`, and TotalSegmentator 1.5.7 with pinned task-256 weights, checkpoint pickle and plans pickle, and refuses to download them. The task is routed to the H100 through `REMOTE_GPU_TASKS`. An acceptance marker recorded on the H100 does not enable the task on a P6000 (compute capability 6.1). H100 acceptance passed on 2026-10-22 on a public CT (MSD Task06 lung_053): two production runs and the released predictor gave identical masks (17,234 voxels). No remaining candidate completes with no RTSTRUCT. Code licence CC BY-NC-ND 4.0. Archive weight terms are not stated. Owner accepted these terms on 2026-10-22. Engelson et al., MELBA 2024, sections 4.1–4.3 and Tables 2 and 4, on the 100-patient, 861-node test set: the ablation (threshold 0.2, no minimum-diameter filter) had Dice 0.6033 and found 57% of reference nodes, versus 27% with CT-only training. The challenge submission (threshold 0.3, 5 mm minimum diameter) had Dice 0.5690 and ASSD 6.8976 mm on that same test set. The installed adapter uses the submission settings. |
| CompAI LNQ Model 7 | thoracic CT | GitLab source and exact 249 MB LFS checkpoint downloaded; Apache-2.0 | **PASS; PORTAL ENABLED:** release-specific lung normalization and Model 7 checkpoint produced 494 candidate voxels in standalone validation. The exact portal branch was then smoke-tested on the 735-slice CT: TotalSegmentator lung cropping, custom nnU-Net preprocessing, inference, full-geometry restoration and strict RTSTRUCT conversion all passed, yielding one ROI with 76 source-image references. PyTorch 2.6 release-checkpoint loading is handled explicitly and temporary data are cleaned. |
| DBDMP LNQ | CT | Source and 298 MB Google Drive checkpoint downloaded | **PASS; PORTAL ENABLED:** deeper inspection found that public `crop2lung` assigns z/y/x voxel indices directly as an x/y/z physical origin—twice and without spacing/direction. The repaired geometry-preserving implementation on the 735-slice whole-body CT produced 44,550 raw foreground voxels, of which 44,524 met the release intensity gate and 44,271 survived official component refinement. The strictly valid RTSTRUCT has one ROI and 64 referenced CT images. PyTorch 2.6 checkpoint loading was also made explicit for this trusted release. The checkpoint names an unavailable trainer (`nnUNetTrainer_LNQ4Tversky3`), so the compatible VNetv2 implementation is selected from its documented inference export. |
| WCODE-PIA LNQ | CT | Source cloned | Weights are distributed through Baidu; download/access remains blocked outside that service |
| LN-Seg-FM variants | H&N CT | Source plus 4.5 GB Google Drive weights for original nnU-Net, ResEnc-M, ResEnc-L, and SwinUNETR downloaded | **PASS:** all four fold-0 automatic checkpoints ran on the 516-slice planning H&N CT and produced nonempty visible-node masks: original 2,649, ResEnc-M 5,881, ResEnc-L 2,561, and SwinUNETR 4,033 voxels. Each produced a valid one-ROI RTSTRUCT referencing respectively 51, 61, 60, and 89 source images. All four are portal-integrated; visible job (private job identifier withheld) completed and returned four downloadable RTSTRUCTs. The Swin release required its documented nnU-Net 2.5.1/MonAI 1.3.0 runtime, isolated from the shared environment. **2026-12-26, 1.3.0:** the downloads of `rtseg-models` ran on the public LNCTVSeg example CT, which covers head, neck and chest (200 slices of 3 mm). Original nnU-Net 16.5 mL, ResEnc-M 16.2 mL, ResEnc-L 20.7 mL, SwinUNETR 18.3 mL; the Dice values between the models are 0.86 to 0.96. All four outline the same nodes on both sides of the neck. ResEnc-L also marks the left eye (1.6 mL) and a spot on the right chest wall (1.5 mL), SwinUNETR the same spot (1.4 mL). Remove contours outside the neck. SwinUNETR needs `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` with PyTorch 2.6 and later, which `run_task.py` sets. These are visible-node candidate contours, not named elective neck levels |
| PAM | CT/MR/PET + user prompt | Source plus both public checkpoints downloaded; portal-integrated | **PASS:** interactive DICOM slice viewer supplies a positive point or 2D box. On HNTS-MRG24 T2 MR, PAM propagated 83,487 foreground voxels over 51 slices. A geometry bug in the upstream tutorial was corrected by restoring origin and direction, and the resulting one-ROI RTSTRUCT passed strict validation. A portal job completed and is downloadable. |
| BiomedParse v2 | supported text target on CT/MR/PET | Runner and offline contracts implemented | Weights available; per-device GPU acceptance and final bundle installation required |
| SAT3D | CT + 3D prompt | Source plus model and critic checkpoints downloaded | **PASS; PORTAL ENABLED:** repaired the public release's stale `build_sam3D_swin` alias (the publisher repaired it later, see "Repairs after an audit of the prompted models"), isolated its optional `timm`/`torchvision` dependency issue, and added prompt-centred 128³ inference with positive/negative point support. A T2 H&N MRI WebUI job produced 25,017 foreground voxels across 27 slices and a strictly valid one-ROI RTSTRUCT with 27 referenced source images. Requires at least one positive 3D point. Since 2026-12-26 the task takes CT only (see "Repairs after an audit of the prompted models"). |
| SAM-Med2D | CT/MR/PET slices + box/point prompts | Source plus 2.56 GB official checkpoint downloaded; portal-integrated | **PASS, SLICE-WISE:** fixed the upstream eager torchvision/NMS dependency and PyTorch 2.6+ checkpoint-loading incompatibility. A box on MR slice 41 produced 1,720 foreground pixels and a valid one-ROI/one-referenced-image RTSTRUCT. A portal job completed. The portal explicitly states that users must prompt every desired slice; no unvalidated 3D propagation is implied. |

## Local modality fixtures

A private secondary fixture pool was used only after DICOM-level modality, anatomy, geometry, and Frame of Reference checks. The available MR fixture was pelvic T1 and the PET fixture was whole-body PET. They establish MR/PET ingestion and inspection, but are not valid substitutes for head-and-neck T2 MRI or for a model requiring registered planning CT plus PET. Public HNTS-MRG24 patient 101 supplies appropriate pre/mid-treatment T2 MRI in NIfTI/MHA form. Multi-series and multi-modality uploads remain separated into explicit series selections; registration-dependent models require compatible Frame of Reference/geometry or a deliberate registration workflow.

## RTSTRUCT acceptance gate

Every automatic output must satisfy all of the following:

1. prediction shape and affine match the geometry-preserving model input;
2. every nonzero label has an explicit clinical/research ROI name;
3. the result is DICOM RT Structure Set Storage;
4. the output contains at least one nonempty ROI and contour set;
5. every referenced SOP Instance UID belongs to the selected source DICOM series.

An empty candidate-detection mask is reported as “no candidates detected”; contours are never fabricated merely to create a file.

Both RTSTRUCT converters now position polygons on each referenced DICOM slice using its own position, orientation and row/column spacing, in the inference reader's GDCM order. This corrects rt-utils' unequal-spacing swap and uniform-stack assumption. The tested non-square outputs previously failed the physical geometry gate. A square-pixel gapped fixture passed the old affine-based gate despite a 1.600000 mm source-plane error; the new gate checks the acquired planes directly. The Dice, plane-distance and bounding-box thresholds remain unchanged. TotalSegmentator uses the same converter. Synthetic orientation and overlap tests cover this change; they do not assess model accuracy.

The two shared converters report nonempty labels with no valid polygon by ROI name and voxel count. A mixed export missing such a label is refused; when no contourable structures remain, the portal reports a model-level empty result. SCT empty masks complete through the standard no-structures path. HD-CTBET's writable directory mirror keeps training logs outside its read-only bundle. SegVol rejects combined point and box prompts through its catalog contract and shared HTTP validation.
# Additional catalog integrations (2026-08-10)

- The nine CADS `cads-model-open_v1.0.0` checkpoints (tasks 551–559) are
  installed under the CC BY-SA 4.0 model license and exposed as separately
  selectable CT tasks. Together they contain 167 fixed labels spanning organs,
  vertebrae, vessels, bones and muscles, ribs, RT OARs, brain tissues,
  head-and-neck OARs and body regions. Tasks 557 and 558 retain their official
  prerequisite inference/postprocessing (553, and 552+553 respectively). Every
  checkpoint passed DICOM-to-GPU-inference-to-RTSTRUCT validation on abdominal,
  thoracic or head CT; outputs contained 6–22 non-empty ROIs and referenced
  only the selected source series. Archive hashes are recorded in
  `models/manifests/cads-open.json`, with exact RTSTRUCT hashes and counts in
  `models/validation/cads_open_*.json`.
- Nine CADS research-weight tasks, `cads_research_551_organs` through
  `cads_research_559_body_regions`, use the same datasets and the same
  `predict_images.py -license research` entry point. Weights are CC BY-NC-SA
  4.0 (non-commercial, share-alike). Code is Apache-2.0. Owner accepted these
  terms on 2026-10-22. The CADS README says research-weight performance is
  “nearly identical to the reference model in the reported evaluation.”
  `cads/LICENSE_MODEL` says: “Our comparative evaluation showed that its
  performance is nearly identical to that of the reference model across the
  reported test subsets.” The same files say open-weight performance may be
  degraded for some detailed head-and-neck organ-at-risk structures. Research and open
  `dataset.json` labels match. The research catalogue keeps the dataset.json
  spacing (`right psoas major`, `white matter`, and the other spaced names in
  tasks 556 and 557). Research and open `checkpoint_final.pth` files differ in
  bytes and in tensor hashes. `plans.json` is not byte-identical. Task 557
  `3d_fullres` patch size differs (research `[160, 192, 192]`, open
  `[128, 192, 192]`). Tasks 557 and 558 still run their published dependency
  tasks under the research licence. The portal refuses any other licence and
  refuses to download a missing checkpoint. H100 acceptance passed for all nine
  tasks on 2026-10-22 on public fixtures. Weights: `weights/cads/research/Dataset55x_*`.
- Both official CLIP-Driven UniversalModel checkpoints are installed and
  selectable: U-Net and Swin UNETR. The U-Net produced all 32 released organ,
  tumor and cyst ROIs; Swin UNETR produced 28 non-empty ROIs on the same
  abdominal CT. Both referenced all 167 source images and passed strict
  RTSTRUCT validation. The release's MONAI 0.9 inversion restores arrays to the
  original voxel grid but leaves a stale 1.5-mm RAS affine; the runner replaces
  that header with the original model-input affine after direct-order spatial
  verification against CADS (liver Dice 0.9765). Exact provenance and evidence
  are in `models/manifests/universal-model.json` and
  `models/validation/universal_model_*.json`.
- All four official MRAnnotator fold-0 checkpoints are installed and enabled:
  abdomen (8 labels), shoulder/knee (10), pelvis/prostate (4), and spine (22).
  Each completed DICOM-to-GPU-inference-to-RTSTRUCT validation after the
  release-required LAS reorientation and restoration to source geometry. The
  pelvic test used an official Medical Segmentation Decathlon T2 prostate case;
  the shoulder/knee acceptance exercised the shoulder portion of that combined
  checkpoint. Provenance and exact output hashes are recorded in
  `models/manifests/mrannotator.json` and
  `models/validation/mrannotator_*.json`.
- All four PYCAD Model Zoo releases are installed and enabled: vertebrae CT,
  skull CT, cardiac MRI and knee-joint MRI. Each official fold-0 checkpoint
  produced a nonempty, strictly valid RTSTRUCT. The cardiac release documents
  its classes only as `h1`/`h2`/`h3`, so the portal preserves those names and
  warns that the anatomical ontology is unavailable. The knee test proves
  execution and geometry on an out-of-domain MRI fixture, not knee accuracy.
  Archive and output hashes are in `models/manifests/pycad-model-zoo.json` and
  `models/validation/pycad_*.json`.
- The official standalone SynthSeg v1 checkpoint is installed and enabled as
  `synthseg_v1_brain`. It produced all 31 released non-background brain labels
  on the TemplateFlow MNI152 T1 template and a strictly valid RTSTRUCT with 80
  referenced images. SynthSeg emits a canonical 1-mm segmentation, so the
  runner restores it to the selected DICOM geometry with nearest-neighbour
  resampling before contour conversion. Its exact TensorFlow 2.2/CUDA 10.1
  environment is incompatible with the H100's CUDA 12 stack and is therefore
  explicitly CPU-isolated with eight threads. Provenance is in
  `models/manifests/synthseg.json`.
- The MARS brainstem five-fold nnU-Net release is installed and enabled for
  whole-brain T1 MRI without contrast agent. Its three label identities—mesencephalon, pons and
  medulla oblongata—were verified from the upstream volume-extraction script,
  and all three were nonempty in a strictly valid RTSTRUCT. The companion
  MARS-WMH five-fold archive and source are also installed, but remain disabled
  because the official pipeline requires separate FLAIR and T1 series plus
  registration of T1 into FLAIR space; duplicating one selected series would
  not satisfy that contract. Checksums and provenance are recorded in
  `models/manifests/mars-brain-models.json`.

- `lungmask_r231`, `lungmask_ltrc_lobes`, and
  `lungmask_ltrc_lobes_r231` are installed from the official v0.0 release,
  checksum-verified, and enabled. All three completed DICOM-to-RTSTRUCT
  acceptance tests on thoracic CT. The strict validator reported respectively
  2, 5, and 5 non-empty ROIs, with all contour image references belonging to
  the source DICOM series. Exact hashes and result sizes are recorded in
  `models/manifests/lungmask.json`.
- `mrsegmentator` and `mrsegmentator_body_comp` are installed with the
  upstream checksum-aware downloader and enabled. The base model produced 21
  non-empty ROIs on thoracic CT. The MRI-only body-composition release was
  tested on an in-domain upper-abdominal/thoracic MRI fixture from the official
  TotalSegmentator MRI dataset and produced five non-empty tissue ROIs. Both
  outputs passed strict RTSTRUCT geometry/reference validation; provenance and
  result sizes are in `models/manifests/mrsegmentator.json`.
- `totalspineseg` is installed from both official `r20260730` model archives
  and enabled. The two-stage pipeline produced 16 non-empty, anatomically
  labelled spine/cord/canal ROIs on cervical T2 MRI and a strictly valid
  RTSTRUCT referencing 69 source images. This was
  measured with version 20260807. The shared runtime now installs 20261119, which
  uses the same models and no longer needs `auglab` and Kornia. Both versions gave the
  same result on 2026-12-26 on a sagittal T2 MRI of the thoracic spine (CMB-CRC
  MSB-03808, The Cancer Imaging Archive, CC BY 4.0): 33 structures from C6 to the
  disc L1/L2, Dice at least 0.998. One of them is a wrong speck below 0.1 mL named
  Sacrum at the lower image edge. Archive hashes and the acceptance results are recorded in `models/manifests/totalspineseg.json`.
- All ten exposed MOOSE clinical-CT groups are installed from the official
  release registry and enabled: body, cardiac, digestive, lungs, muscles,
  organs, peripheral bones, ribs, vertebrae, and body composition. Every group
  produced a non-empty, strictly valid RTSTRUCT; together the tests exercised
  117 output ROIs. The body-composition pipeline also uses the upstream fast
  vertebra model as its localization dependency. Per-task results and
  checkpoint-tree hashes are recorded in `models/manifests/moose.json`.
- These MOOSE results were measured with moosez 3.2.2. The portal now uses
  moosez 4.0.1 with the same model files. **Version 3.2.2 exchanged left and right
  in `moose_clin_ct_lungs`.** Lung lobes that this task made with moosez 3.2.2 carry
  the name of the other side. Run the task again from the images and do not use the
  old structures. On 2026-12-26 the nine other groups were compared on a public CT
  (CMB-CRC MSB-03725, The Cancer Imaging Archive, CC BY 4.0). They keep their sides,
  with a mean Dice from 0.90 to 0.97 between the versions.
- Virtual GPUs do not support the expandable memory segments that nnU-Net 2.9.0 turns
  on. `run_moose.py` turns them off unless `PYTORCH_CUDA_ALLOC_CONF` or
  `PYTORCH_ALLOC_CONF` is set. With this setting all ten groups and `dentalsegmentator`
  ran to the end on a virtual data centre GPU with 47 GB on 2026-12-26. Each of the ten
  groups used at most 3.3 GiB of its memory.
- `lion_fdg_pet_lesions` ran on 2026-12-26 on an FDG PET of a patient with lung cancer
  (ACRIN-NSCLC-FDG-PET-131, The Cancer Imaging Archive, CC BY 3.0). It marked one
  region of 174 mL with high uptake in the right lung. The RTSTRUCT references 21
  source images and passed strict validation. nnU-Net 2.8.1 and 2.8.0 gave the same
  result (Dice 1.0).
- The BAMF LiTS and Cervix-Cancer-CBCT-Segmentator nnU-Net v2 archives were
  downloaded from Zenodo, verified against both published MD5 values and local
  SHA-256 hashes, and run as full five-fold ensembles. BAMF produced seven
  non-empty RTSTRUCT ROIs on abdominal CT. The cervix release produced all four
  checkpoint labels and a valid RTSTRUCT on pelvic CT; this proves execution
  and geometry only, because an appropriate public CBCT acceptance fixture was
  not supplied by the release. Exact upstream label strings are retained (the
  ambiguous `CP` and `tumsomething` names are not silently reinterpreted).
- `mrisegmentator` 0.4.2 and its official five-fold Box checkpoint are
  installed and portal-integrated. The publisher made it for
  [T1-weighted abdominal MRI](https://github.com/rsummers11/MRISegmenter). On the 208-slice MRI fixture it produced
  16 non-empty structures from its 62-class label map; the RTSTRUCT references
  all 208 source images and passed strict validation. The upstream CLI help
  currently says 68 structures, but its distributed `dataset.json` contains
  62 foreground labels, so the portal reports the checkpoint-owned value.
  Repeated on 2026-12-26 with nnU-Net 2.8.1 on an abdominal VIBE MRI (CPTAC-CCRCC
  C3N-01808, The Cancer Imaging Archive, CC BY 4.0): 53 structures on 104 images,
  left and right correct, Dice at least 0.99 against nnU-Net 2.8.0.
- `vibesegmentator` dataset 100 is installed from all three official release
  archives/folds and runs through an explicit offline model root. Its 72-class
  output produced 33 non-empty ROIs on the 208-slice MRI fixture. The resulting
  37,750,432-byte RTSTRUCT references all source images and passed strict
  validation. Source commit, checkpoint-tree hash, and output hash are recorded
  in `models/manifests/vibesegmentator.json`. This was measured with TPTBox 0.7.6.
  The shared runtime now installs TPTBox 1.1.1. Both versions gave the same result on
  2026-12-26 on an abdominal VIBE MRI (CPTAC-CCRCC C3N-01808, The Cancer Imaging
  Archive, CC BY 4.0): 43 structures on 104 images, left and right correct, Dice at
  least 0.99.
- `dentalsegmentator` is installed through the MOOSE-compatible distribution
  of the public DentalSegmentator checkpoint. All five checkpoint-owned labels
  (upper skull, mandible, upper/lower teeth and mandibular canal) were nonempty
  on the head CT fixture. Its 2,930,026-byte RTSTRUCT references 126 source
  images and passed strict validation.
  On 2026-12-26 moosez 4.0.1 was tested on a head and neck CT (TCGA-THCA, The Cancer
  Imaging Archive, CC BY 3.0). On an image cropped to the jaws all five structures were
  in the right place, with a mean Dice of 0.93 against moosez 3.2.2. **Do not use the task
  on a CT that shows the shoulders.** On the full image of 500 mm, 83 of 258 mL
  of the upper skull were shoulder bones and couch, and parts of the clavicle were
  named teeth and mandible. The full image took 20 minutes on a shared data centre
  GPU, the cropped one 83 seconds.
- The legacy nnU-Net v1 `Task004_Hippocampus` five-fold 3D-full-resolution
  ensemble is installed from the checksum-verified public model-zoo archive.
  It was tested on an official Medical Segmentation Decathlon T1 MRI converted
  to geometry-faithful research DICOM and produced both anterior and posterior
  hippocampal ROIs in a valid RTSTRUCT.
- The legacy nnU-Net v1 `Task006_Lung` five-fold 3D-full-resolution ensemble
  is installed from the checksum-verified public model-zoo archive. The full
  portal branch was tested on official MSD training CT `lung_053`, converted
  to a 252-slice CT DICOM series with signed HU storage. It produced one
  non-empty lung-tumor ROI, referenced 77 source images, and passed strict
  RTSTRUCT validation. The temporary 5.0 GB model and 9.2 GB fixture archives
  were removed after their checksums and the retained artifacts were recorded.
- The legacy nnU-Net v1 `Task002_Heart` five-fold 3D-full-resolution ensemble
  is installed from the checksum-verified public model-zoo archive. On official
  MSD cardiac MRI `la_007`, converted to a 130-slice research DICOM series, it
  produced one left-atrium ROI and a strictly valid 159,588-byte RTSTRUCT that
  references 76 source images.
- The legacy nnU-Net v1 `Task009_Spleen` five-fold 3D-full-resolution ensemble
  is installed from the checksum-verified public model-zoo archive. Official
  MSD CT `spleen_19` produced one non-empty spleen ROI and a strictly valid
  71,702-byte RTSTRUCT referencing 18 source images.
- The legacy nnU-Net v1 `Task003_Liver` five-fold 3D-full-resolution ensemble
  is installed from the checksum-verified public model-zoo archive. On a
  167-slice abdominal CT fixture it produced a non-empty liver ROI and a
  strictly valid 872,904-byte RTSTRUCT referencing 110 source images. The
  checkpoint's tumor label was empty on this non-tumor-specific fixture and
  was not fabricated.
- The legacy nnU-Net v1 `Task007_Pancreas` five-fold 3D-full-resolution
  ensemble is installed from the checksum-verified public model-zoo archive.
  On the abdominal CT fixture it produced a non-empty pancreas ROI and a
  strictly valid 217,706-byte RTSTRUCT referencing 57 source images. The tumor
  label was empty on this fixture and was not fabricated.
- The legacy nnU-Net v1 `Task008_HepaticVessel` five-fold 3D-full-resolution
  ensemble is installed from the checksum-verified public model-zoo archive.
  It produced a non-empty hepatic-vessel ROI and a strictly valid RTSTRUCT on
  the abdominal CT fixture. The tumor label was empty and was not fabricated.
- The legacy nnU-Net v1 `Task027_ACDC` five-fold 3D-full-resolution ensemble
  is installed from the checksum-verified public model-zoo archive. A cardiac
  MRI technical fixture produced all three checkpoint labels and a strictly
  valid 1,173,466-byte RTSTRUCT. The fixture is not an ACDC short-axis cine
  case, so the portal retains the model's sequence-domain warning.
- The legacy nnU-Net v1 `Task024_Promise` five-fold 3D-full-resolution
  ensemble is installed from the checksum-verified public model-zoo archive.
  It completed the full portal path and produced a structurally valid prostate
  RTSTRUCT on a whole-torso MRI fixture. This is an execution/geometry test
  only: the fixture is not PROMISE12 prostate T2 MRI, and the portal explicitly
  preserves that sequence requirement.
- The legacy nnU-Net v1 `Task055_SegTHOR` five-fold 3D-full-resolution
  ensemble is installed from the checksum-verified public model-zoo archive.
  On a 179-slice thoracic CT it produced all four checkpoint labels (esophagus,
  heart, trachea and aorta) and a strictly valid 1,037,898-byte RTSTRUCT that
  references all source images.
- The legacy nnU-Net v1 `Task017_AbdominalOrganSegmentation` BTCV five-fold
  3D-full-resolution ensemble is installed from the checksum-verified public
  model-zoo archive. Its exact 13-label ordering comes from the official
  nnU-Net dataset-conversion source. It produced 12 non-empty ROIs and a
  strictly valid 2,726,606-byte RTSTRUCT referencing all 167 source images;
  only the gallbladder label was empty on this fixture.
- The distinct legacy nnU-Net v1 `Task029_LITS` five-fold 3D-full-resolution
  ensemble is installed from its own checksum-verified public archive. It
  produced a non-empty liver ROI and a strictly valid RTSTRUCT referencing 110
  source images. Its tumor label was empty on this fixture and was not
  fabricated; it remains a separate task from `Task003_Liver`.
- The legacy nnU-Net v1 KiTS archive is installed under its actual upstream
  identifier, `Task048_KiTS_clean` (older catalogs and the conversion script
  call the dataset Task040). On public KiTS19 `case_00000`, both the kidney and
  kidney-tumor labels were non-empty. The resulting 1,421,284-byte RTSTRUCT
  references the complete 611-image source series, contains contours on 264
  images, and passed strict validation. This test also exposed and fixed the
  research NIfTI-to-DICOM helper's handling of files whose stored slice axis is
  not axis 2; it now canonicalizes from the NIfTI affine before export.
- The legacy nnU-Net v1 `Task010_Colon` five-fold 3D-full-resolution ensemble
  is installed from the checksum-verified public model-zoo archive. On public
  Medical Segmentation Decathlon CT `colon_053`, it produced a non-empty colon
  tumor ROI and a strictly valid 45,168-byte RTSTRUCT referencing the complete
  137-image source series, with contours on eight images.
- The MONAI bundles below are pinned to the versions that Hugging Face served
  on 2026-12-26. Their weights have the same SHA-256 checksums as the versions
  tested in August 2026, and their label lists and licenses did not change.
  Eleven bundles have a new version with changes in metadata, type hints or
  configs. The test results below come from the versions named with them.
- On 2026-12-26 five bundles ran through `run_task.py` after a normal download
  with `model_download.py`, on public images from TCIA (CC BY 4.0): CT
  CRLM-CT-1042 (148 slices), prostate T2 MR PCAMPMRI-00001 (30 slices) and
  brain T1 MR UPENN-GBM-00001 (192 slices). The runs used PyTorch 2.6.0 on an
  11 GB card, whole brain PyTorch 2.13.0 on a 47 GB card. Two runs of the same
  version can differ by a few voxels. A test with one image shows that the model
  works, not how accurate it is.
- The MONAI Model Zoo `spleen_ct_segmentation` bundle version 0.6.2 is
  installed with its weights, training/evaluation configs,
  metadata and license. The portal executes the bundle-owned preprocessing,
  sliding-window inference and inverse transforms through MONAI 1.6.0. On MSD
  `spleen_19`, version 0.6.1 produced a non-empty spleen ROI and a strictly valid
  69,122-byte RTSTRUCT referencing the complete 51-image source series, with
  contours on 18 images.
- The MONAI Model Zoo `multi_organ_segmentation` DiNTS bundle version 0.0.7
  is installed with its model, architecture-search code, configs and metadata.
  This version stores the same architecture-search code as tensors, so PyTorch loads
  it with `weights_only=True` and the earlier override is gone. It has its own
  folder, `multi_organ_segmentation-0.0.7`, because the file of version 0.0.6
  does not load this way. Version 0.0.6 produced six non-empty ROIs
  (artery, portal vein, liver, spleen, stomach and pancreas) and a strictly
  valid 1,240,254-byte RTSTRUCT on the abdominal CT fixture. Gallbladder was
  empty on this fixture and was not fabricated. **2026-12-26:** on CRLM-CT-1042
  versions 0.0.7 and 0.0.6 gave the same contours for all seven organs (liver
  1874 mL, spleen 213 mL, pancreas 52 mL). A repeated run of 0.0.7 differed by
  at most 17 voxels in an organ, and a run with PyTorch 2.13.0 by at most 21.
  All organs were on the correct side. The gallbladder was only a spot of 0.4 mL.
  The peak of graphics memory was 10.5 GiB, so an 11 GB card is just enough.
- The MONAI Model Zoo `pancreas_ct_dints_segmentation` bundle version 0.5.4
  is installed in `pancreas_ct_dints_segmentation-0.5.4` for the same reason. On
  the abdominal CT fixture version 0.5.2 produced non-empty pancreas and pancreatic-tumor
  ROIs and a strictly valid 244,048-byte RTSTRUCT with contours on 59 of the
  167 source images. This proves execution and geometry; target accuracy still
  requires pancreas-protocol local validation. **2026-12-26:** on CRLM-CT-1042
  versions 0.5.4 and 0.5.2 differed by 3 to 5 of 83,768 voxels, and two runs of
  0.5.4 by 2. The pancreas (92 mL) was in the correct place, the tumor label was empty.
  The multi-organ bundle drew only 52 mL of the same pancreas. The peak of
  graphics memory was 10.5 GiB.
- The MONAI Model Zoo `pediatric_abdominal_ct_segmentation` DynUNet bundle
  version 0.4.9 is installed with its training/inference configuration.
  Version 0.4.6 produced all three labels (liver, spleen and
  pancreas) and a strictly valid 1,248,946-byte RTSTRUCT on the abdominal CT
  fixture. This is an execution/geometry test on an adult scan, not pediatric
  performance validation; the portal preserves the pediatric domain warning.
- The MONAI Model Zoo `renalStructures_UNEST_segmentation` bundle version
  0.2.9 is installed. With version 0.2.7 on public KiTS19 `case_00000`, all three renal
  substructures—cortex, medulla and pelvicalyceal system—were non-empty. Its
  strictly valid 4,768,052-byte RTSTRUCT references the complete 611-image
  source series and contains contours on 352 images. **2026-12-26:** on
  CRLM-CT-1042 versions 0.2.9 and 0.2.7 gave the same contours (cortex 277 mL,
  medulla 68 mL, pelvicalyceal system 35 mL, both kidneys). The network code
  differs only in type hints and spelling. The peak of graphics memory was 6.3 GiB.
- The complete MONAI `renalStructures_CECT_segmentation` bundle version 0.2.4
  is also retained and checksum-recorded, but remains disabled. Inspection of
  its actual inference config proves that it requires co-registered arterial,
  venous and excretory CT volumes as three channels; the current one-series
  portal contract cannot satisfy that requirement without fabricating phases.
- The MONAI Model Zoo `swin_unetr_btcv_segmentation` bundle version 0.6.0 is
  installed. The publisher removed the obsolete `SwinUNETR.img_size` constructor
  argument from its config; for an older installed bundle the job-local config
  removes it. The CPU-postprocessing flag also moves
  the multi-channel inversion to CPU (see the decision table below). Before this
  CPU change, all 13 checkpoint labels were non-empty on the abdominal CT
  fixture, producing a strictly valid 3,272,662-byte
  RTSTRUCT with the complete 167-image source series referenced.
- The MONAI Model Zoo `wholeBody_ct_segmentation` bundle version 0.2.9 is
  installed with both official 1.5 mm and 3 mm checkpoints. Full-resolution
  inference completed but its 105-channel softmax exceeded the 48 GB GPU; the
  bundle-provided low-resolution checkpoint completed the uncropped 735-slice
  whole-body CT. Version 0.2.7 produced 102 non-empty ROIs and a strictly valid
  18,842,824-byte RTSTRUCT. Only face and gallbladder were empty and were not
  fabricated. Label names are loaded directly from bundle metadata.
- The MONAI Model Zoo `ventricular_short_axis_3label` bundle version 0.3.5 is
  installed with both its state-dict and TorchScript checkpoints. On the
  130-slice MSD cardiac MRI fixture it produced all three checkpoint labels
  (LV pool, myocardium and RV pool). The 1,974,990-byte RTSTRUCT references
  all source images and passed strict validation.
- The MONAI Model Zoo `wholeBrainSeg_Large_UNEST_segmentation` bundle version
  0.2.8 is installed. Its metadata defines 132 foreground labels (not 133
  foreground structures). With version 0.2.7 a cropped MSD hippocampus T1 technical fixture
  produced 38 non-empty ROIs and a strictly valid 121,882-byte RTSTRUCT. This
  proves bundle execution and DICOM geometry only; full-brain anatomical
  performance remains subject to an in-domain, full-field-of-view validation.
  **2026-12-26:** on the whole head of UPENN-GBM-00001 versions 0.2.8 and 0.2.7
  gave the same 132 ROIs. Two runs of 0.2.8 differed from 0.2.7 by 8 and 436 of
  1,662,208 voxels, and from each other by 430. The network output of both versions for eight image blocks was
  identical bit by bit. Inside the brain the regions were plausible and on the
  correct side. 22% of all labelled voxels lay in the air around the head, in
  126 of the 132 ROIs. The model needed 15.2 GiB of graphics memory and stopped
  with "out of memory" on an 11 GB card.
  **The task is therefore not offered.** The publisher asks for a head that is
  aligned to the MNI305 template, and the runner does not do this. We tested an
  affine alignment (SimpleITK, mutual information, template from
  [TemplateFlow](https://www.templateflow.org/)) outside the runner on this head and on one head each of the
  OpenNeuro datasets [ds002168](https://openneuro.org/datasets/ds002168),
  [ds000030](https://openneuro.org/datasets/ds000030) and
  [ds000114](https://openneuro.org/datasets/ds000114). Before the test we set the limit for each head
  to less than 1% of the labelled voxels outside the head. The share fell from 21.8, 57.3, 43.7 and
  81.7% to 0.06, 0.04, 0.01 and 3.2%, so the last head missed the limit. Its
  remaining labels were small islands in the background noise. After the alignment no left/right pair was
  exchanged in any of the four heads.
- The MONAI Model Zoo `prostate_mri_anatomy` bundle version 0.3.7 is installed
  and enabled. Its actual metadata confirms a single-channel MRI contract and
  two foreground zones. With version 0.3.6 both central gland and peripheral zone were non-empty
  on a 208-slice whole-torso MRI technical fixture, producing a strictly valid
  2,000,172-byte RTSTRUCT. This is an execution/geometry test, not validation
  against the model's Prostate158 3T T2 acquisition domain. **2026-12-26: the
  central gland was wrong** on PCAMPMRI-00001 with version 0.3.7. Version 0.3.6
  has the same weights and the same config. The peripheral zone was correct
  (8.5 mL). The central gland (32.5 mL) was a region beside the left hip bone
  and a thin line around the peripheral zone. There are two causes. First, the publisher
  asks for slices without the outer 20% on each side, and the runner does not
  crop them. Second, the config maps the labels back with linear interpolation,
  which writes label 1 (central gland) around label 2 (peripheral zone). Version
  1.2.0 of RTsegmentator has the same fault. **The runner now makes the
  publisher's crop and maps the labels back with nearest-neighbour
  interpolation.** The same image gives a correct central gland (26.8 mL) and
  peripheral zone (10.3 mL). We also compared both runners on the 32 labelled
  cases of [MSD Task05_Prostate](http://medicaldecathlon.com/) (CC BY-SA 4.0). The table shows the mean
  Dice coefficient. The reference has the transition zone, which is not exactly the
  central gland of the model, and two cases have none (Dice 0).

  | Runner | Central gland | Peripheral zone | Whole prostate | Central gland outside the prostate |
  | --- | ---: | ---: | ---: | ---: |
  | Before | 0.775 | 0.674 | 0.874 | 14.6% |
  | Now | 0.809 | 0.670 | 0.894 | 10.5% |

  In one case (`prostate_07`) the old runner put the central gland outside the
  prostate (Dice 0.007, now 0.743). In the other 29 cases with a transition zone the
  mean rose from 0.855 to 0.867. A fixed square of 108 mm instead of the 20% crop
  gave the same central gland (0.809). All images were axial.
- The complete MONAI `brats_mri_segmentation` bundle version 0.5.5 is retained
  and checksum-recorded but disabled. Its config and metadata require four
  co-registered inputs in exact T1c, T1, T2 and FLAIR order. The current portal
  selects one DICOM series, so enabling it would require fabricating or
  misidentifying channels.
- HD-BET 2.0.1 and its automatically distributed release-2.0.0 checkpoint are
  installed with the runtime home and weights redirected to the NFS model
  bundle. On an 82-slice head-and-neck T2 MRI fixture it produced a non-empty
  brain mask and a strictly valid 370,834-byte RTSTRUCT. The contour references
  28 source images; no geometry or image outside the selected series is used.
  Repeated on 2026-12-26 with nnU-Net 2.8.1 on a T1 MRI of the head (UPENN-GBM-00001,
  The Cancer Imaging Archive, CC BY 4.0): a brain mask of 1,381 mL in the right place,
  the same as with nnU-Net 2.8.0 (Dice 1.0).
- HD-CTBET 1.1 is installed from upstream commit `78da973b` with its official
  fold-0 CT checkpoint. Upstream's exporter compared a 3-D array directly to a
  three-element target shape and failed with a broadcasting error; the retained
  one-line patch compares `seg_old_size.shape`, with the exact patch and hashes
  recorded in `models/manifests/hd-ctbet.json`. On a 142-slice head CT it
  produced a non-empty brain ROI and a strictly valid 598,312-byte RTSTRUCT
  referencing 92 source images.
- LungTumorMask v1.3.1 is installed from upstream commit `d1bca4b8` with the
  released `dc_student.pth` checkpoint stored on NFS. Its 2021 MONAI imports
  are no longer available, so the compatibility runner preserves the released
  49,117,073-parameter network (all 52 checkpoint tensors match) and delegates
  lung localization to the installed lungmask R231 model. On the 179-slice
  thoracic CT fixture it produced a non-empty lung-tumor candidate ROI and a
  strictly valid 84,664-byte RTSTRUCT with contours referencing 45 source
  images. This proves execution and geometry, not tumor accuracy on the
  technical fixture.
- TrackRAD Track'n'Treat source and its checksum-verified 468 MB averaged
  MedSAM2 checkpoint are installed on NFS. It remains deliberately disabled:
  upstream inference requires sagittal 2D cine-MRI plus an explicit first-frame
  target mask and returns a temporal MHA mask sequence, whereas the portal's
  current contract is a static DICOM series producing RTSTRUCT.
- MedSAM2 source and all six public WangLab checkpoints are stored on NFS. The
  FLARE25 RECIST CT-lesion checkpoint loads strictly and is portal-integrated
  for a positive/negative point set or 2-D box on one axial seed slice. On the
  released FLARE23 public fixture, box propagation scored Dice 0.9098 and
  single-point propagation scored Dice 0.9073. The exact DICOM branch on MSD
  lung case 53 produced a one-ROI RTSTRUCT referencing 92 source images with
  zero physical bounding-box delta. The model is restricted to research and
  education use, and every propagated lesion contour requires review. These
  images were 512 x 512. The fault with other sizes was found and repaired on
  2026-12-26 (see "Repairs after an audit of the prompted models").
- The separate ImprintLab Medical-SAM2 release (Apache-2.0 in its licence file, GPL in its README) and its official 38.9M-
  parameter tiny checkpoint are also installed. All 468 checkpoint tensors
  load strictly. Box propagation ran on the public FLARE lesion technical
  fixture (Dice 0.4613, explicitly out of its BTCV domain), and the complete
  DICOM branch produced a one-ROI RTSTRUCT referencing 73 source images with
  zero physical bounding-box delta. This Dice comes from the runner with the
  faults that were repaired on 2026-12-26. The model picker distinguishes it
  from the WangLab CT-lesion checkpoint.
- nnInteractive 2.5.1 source commit
  `bbe12fdccc876cb2d4e0a47133811e362608e000` and the official v1.0 fold-0
  checkpoint are installed on NFS. The checkpoint SHA-256 is
  `b3ac4421f85457bbd1aa0d87f5e67bcb7bc8e2ce6b824b6ac45077cc5d630ea9`
  and its model license is CC BY-NC-SA 4.0 (distinct from the Apache-2.0
  source license). A positive point on the public MNI T1 fixture produced a
  non-empty source-grid mask and a strictly valid, orientation-audited
  RTSTRUCT with model-specific DICOM identity. The portal supports positive
  and negative points and the checkpoint's required 2-D box interaction.
- VISTA3D/NV-Segment-CT source commit
  `f9f5f51b589e5dc9c23c453cf5138398e4084056` and Hugging Face revision
  `afb51518689f71e6abb367ee6301b2cd0225c66a` are installed on NFS. The
  871,970,895-byte checkpoint has SHA-256
  `c92bab26d00b4a5d89fa8a383900cdeb88302fd318e5e816df0bbec7106d9a1b`.
  A positive-point run on the public MSD spleen CT fixture produced a non-empty
  3-D mask and a one-ROI RTSTRUCT referencing 18 source images; strict
  orientation validation passed. The runner records and applies a one-line
  MONAI 1.6 tensor compatibility repair without modifying upstream source.
- VoxTell source commit `ebeec23a5d10d003b39dac64548e5f7b824a9588`
  (release 0.1.2; `8ef0332aec5d5dff925d6f6370386c00334b57ab` until December 2026)
  and Hugging Face revision `0809ac94c5ed594198bf4e85d63245cf222464d7`
  are installed on NFS with the official v1.1 checkpoint, its 14,194-label
  embedding bank, and the Qwen3-Embedding-4B fallback for unseen free text.
  The prompt `spleen` produced 101,225 foreground voxels on the public MSD
  fixture and a one-ROI RTSTRUCT referencing 19 source images. Direct
  source-grid conversion matched the ROI physical bounding box exactly.
- SegVol source commit `5768c9795794a327a2629ce7f137ab03d5ea8378`
  and Hugging Face revision `516701d5bef430604a13f5db7ce896149d075663`
  are installed on NFS. Its 723,726,667-byte checkpoint has SHA-256
  `500f2758a8f989339b2b2baf09a819169bc87549795193d3cfe505726ac0b399`.
  The exact released MONAI 0.9 architecture loads all 180,890,064 parameters;
  a documented one-line seed-range repair makes MONAI 0.9 compatible with
  NumPy 2 without changing model computation. Text-prompted `spleen` inference
  achieved Dice 0.9801 on the publisher's fixture. The same prompt on the MSD
  DICOM fixture produced a one-ROI RTSTRUCT referencing 18 source images with
  zero per-ROI physical bounding-box delta. Text, point and 3-D box prompts are
  exposed by the portable runner.
- UniverSeg source commit `833a0c34c65e38d675e21bd48ddec6797cc03259`
  and its sole official release checkpoint are installed on NFS. The
  4,748,449-byte OpenRAIL++-M research checkpoint has SHA-256
  `62c98c48c08bc05f84ed19187844d5eb7e6b7a48d2f690f2033fd8de04543884`;
  all 1,182,785 parameters load strictly. With 64 support image-mask pairs it
  achieved Dice 0.9101 for label 1 on the publisher-linked OASIS fixture. The
  model is visible but disabled because its class is defined by uploaded 2-D
  support images and masks, an input type the current portal does not accept.
  Reusing a fixed unrelated support set would not implement few-shot contouring.
- Both catalog checkpoint releases of HippUnfold are staged on NFS. The ADNI T1 archive
  is 2,452,807,680 bytes (SHA-256
  `55be492ccc65b4fd60bdd18dde2e63c0c5676060cb950b2bbbd2fd12ea57ebf8`)
  and contains all five nnU-Net-v1 folds. The Maguire T2 archive is
  1,138,683,578 bytes (SHA-256
  `ee4e28d246cb1acb86df6b99be50c66b9d762356385643092877a9723a552de7`)
  and contains all five nnU-Net-v2 folds. Both are visible as acceptance-pending
  until the matching development runtime produces native-space subfields and
  a strictly validated, orientation-audited RTSTRUCT. Limited-field T2 input
  may require a separately registered T1 series and must not be treated as a
  valid single-series case.
- HD-GLIO-AUTO source and checksum-verified v2 checkpoint are installed, and
  its published inference code confirms a
  mandatory native T1, post-contrast T1, T2 and FLAIR input set. The pipeline
  then performs HD-BET brain extraction and rigid registration before tumor
  inference. It remains visible but disabled until multi-series selection is
  implemented; supplying one series four times would be invalid.
- All twelve MATTO-GBM TRANSCAN archives match their published Zenodo MD5
  checksums and are extracted on NFS. The single-channel enhancing-tumor model
  is enabled with the publisher's HD-BET and 0.1/99.9-percentile preprocessing.
  Its five-fold best-checkpoint ensemble produced a non-empty enhancing-tumor
  ROI and a strictly valid 271,356-byte RTSTRUCT on the axial T1c fixture,
  referencing 44 source images. The other eleven models remain visible as an
  installed family while their FLAIR, SUV PET, derived-mask, atlas-orientation,
  or eyes-masking contracts are implemented and tested.
- MultiTalent V1 source commit
  `0bc7b2c32e31cb00008354f2420b65b85ef09578` and the complete official
  Zenodo Task100 archive are installed on NFS. The 4,634,439,232-byte archive
  matches publisher MD5 `a86617d4c71ef7b97d9eaf931df390cd` and contains
  standard U-Net and residual-encoder checkpoints for all five folds plus the
  all-data checkpoints. The release implements 47 independent, overlapping
  dataset-specific heads, not the newer repository branch's 117-class claim.
  The standard and residual all-data checkpoints have SHA-256
  `03851e77590fcd89b96320b666068971a484593ee948573feae6f88dc3c43fd0`
  and `506b91701e0957d10b67c0375275053a1f4364d3febe81289f34b5a1237bb775`.
  Both loaded and ran on the H100. Their overlap-preserving RTSTRUCTs contained
  47 and 44 non-empty ROIs respectively, referenced all 51 source CT images,
  had zero per-ROI physical bounding-box delta, and carry distinct model names
  in StructureSetLabel, StructureSetName and SeriesDescription. The Zenodo
  record is non-commercial and the constituent public datasets may impose
  additional terms.
- HECKTOR 2020 winning-solution source commit
  `5ebc6774d178139b52abebbe926b4cafabe3e29d` and all eight official PET/CT
  ensemble checkpoints are installed on NFS. The 696,677,684-byte Dropbox
  archive has SHA-256
  `1666bad2c4355bb059a1339e6fc605f65838da5bd931139030c24ccab52d02d7`.
  After removing the publisher's DataParallel `module.` prefix where present,
  every 310-tensor state dictionary loads strictly into the released
  `FastSmoothSENormDeepUNet_supervision_skip_no_drop` architecture. The family
  remains disabled because published inference requires registered PET and CT
  plus a patient-specific 144 mm physical head-and-neck bounding box. That
  bounding-box CSV is part of the HECKTOR challenge data, whose official page
  currently says access cannot be granted while hospital agreements are being
  extended. Guessing a crop or running a pelvic PET fixture would not prove
  valid inference.

## Source synchronization and interpretation of evidence

The source now includes cached catalogs, resumable uploads, per-task process-tree termination, read-only bundle mirrors, TotalSegmentator auxiliary-label filtering and the CPU prostate SBRT crop tool. Direct source-grid RTSTRUCT conversion and independent physical round-trip checks replace the earlier orientation workaround. See [operations](https://github.com/kstawiski/rtsegmentator/blob/main/docs/OPERATIONS.md) for limits and configuration.

The captured deployment returned 253 tasks, 182 enabled. These counts describe that installation; fresh installations must pass their own preflight and orientation gates. All model-specific warnings and numerical results above are retained. Private fixture/job identifiers and private artifact hashes are withheld without relabeling the associated measurements as public-fixture validation. Public fixture maps and external private override configuration are documented in [operations](https://github.com/kstawiski/rtsegmentator/blob/main/docs/OPERATIONS.md).

The dated SCT statements above describe successive historical states. Current task definitions are in `catalog/sct.json`, with additional recorded validation in `models/validation/`. Neither a copied marker nor this source synchronization establishes clinical or manuscript readiness.

## LNCTVSeg NPC grouped nodal CTVs (2026-10-15)

`lnctvseg_nnunet_v1` exports IDs 1–6 unchanged with the published names below. The checkpoint has eight output channels (background plus IDs 1–7); class 7 is undocumented by the authors and is not exported. It is never relabelled or merged into a named group. Raw predictions retain every class for audit. Every job records the omitted class 7 voxel count and volume in conversion notes, job details and the result ZIP. Execution remains gated on GPU acceptance with the current manifest digest.

The [pinned author repository](https://github.com/Luoxd1996/LNCTVSeg/tree/1aa9284327eb663407baec16491c9b161fccdf28) is GPL-3.0. The [author-distributed weights](https://drive.google.com/file/d/1Xcayh7jRnYngMu9MUMglYCmcHbHXsKqJ/view) have no separate licence in the archive or pinned repository. The [dataset, version 3](https://doi.org/10.6084/m9.figshare.26793622.v3), is CC BY 4.0. These are separate from the article licence. Citation: [Luo et al., Scientific Data 11, 1085 (2024)](https://doi.org/10.1038/s41597-024-03890-0).

The archive is 861,358,205 bytes, SHA-256 `7612f33556d163e26226bed7064c73212323d488d5c6010399307f778a40b246`. The manifest pins its inspected files. The nnU-Net metadata specifies `nnUNetTrainerV2`, `3d_fullres`, stage 1, one CT channel, a 48 × 192 × 192 patch and 3 × 1.1005859375 × 1.1005859375 mm spacing in array z/y/x order. Despite the CT input, the saved normalization is `nonCT`: per-case z-score over the cropped, resampled volume, without a nonzero mask or percentile clipping. Intensity properties are absent. The flat checkpoint was trained with fold `all`; inference stages a writable job-local `model/all` layout, links the immutable checkpoint, and copies metadata with local paths. No postprocessing file is supplied. Strict CPU loading passed in nnU-Net 1.7.1 / PyTorch 2.5.1 with no missing or unexpected keys.

| Published ID | RTSTRUCT ROI (GPU acceptance required) |
|---|---|
| 1 | LN CTV R II-III-Va |
| 2 | LN CTV L II-III-Va |
| 3 | LN CTV R IV-Vb |
| 4 | LN CTV L IV-Vb |
| 5 | LN CTV R Ib |
| 6 | LN CTV L Ib |

These are NPC-specific grouped elective nodal CTVs, not individual levels or visible-node masks. The numeric map comes from the pinned README and agrees with patient-space laterality of its example reference masks. The paper calls the lower-neck group IV+Vb+Vc in parts of the text; export names retain the repository's IV+Vb labels. Contouring follows the participating institutions' NPC conventions, including modified boundaries. Training data include contrast-enhanced and non-contrast CT. Grouped masks cannot recover their constituent levels.

SwinUNETR loads strictly in the existing MONAI 1.6.0 runtime: 159 tensors, one input channel, eight output channels and feature size 48. This does not identify the LNCTVSeg training image size, MONAI version, spacing, orientation or intensity transforms. The [linked 3D UX-Net code](https://github.com/MASILab/3DUX-Net/tree/14ea46b7b4c4980b46aba066aaaa24b1d9c1bb0d) uses 96³ windows and recommends MONAI 0.9.0, but supplies preprocessing only for FeTA, FLARE and AMOS. Those settings cannot be assigned to this checkpoint. SwinUNETR therefore remains informational. 3D UX-Net and RepUX-Net also remain informational: no release-matched implementation and LNCTVSeg preprocessing configuration are installed, and strict loading was not run. All three checkpoints have eight output channels; no heavy environment was added.

The public `lnctvseg-example-hn-ct/dicom` fixture contains 200 derived DICOM slices from the author-provided contrast-enhanced example, with full neck coverage. NIfTI→DICOM→NIfTI preserved every HU value and the affine exactly. The six reference components passed the body-midline laterality check; their volumes were 92.9898, 96.0721, 49.4617, 56.9312, 8.3018 and 7.3030 mL in label order. The case belongs to the development cohort. Its source hashes and licence are recorded in `models/manifests/lnctvseg-fixture.json` and the installed fixture's `SOURCE.md`.

A CPU smoke completed in **321.50 s** on a **287 × 203 × 85** voxel crop containing all six reference groups. The crop was selected using the reference bounding box plus margins; no input downsampling was used. Native release resampling and normalization were applied, with mirror augmentation disabled. The native folder predictor could not create multiprocessing semaphores on the worker, so the same v1 preprocessing, prediction and export functions ran serially. Same-ID Dice for labels 1–6 was **0.872640, 0.869314, 0.874993, 0.899687, 0.886700 and 0.899765** (mean **0.883850**). The prediction also contained **3,563 voxels / 19.1328 mL of undocumented class 7**. These cropped development-cohort overlaps do not resolve that class or establish full-volume performance.

The operator GPU audit runs every integrated LNCTVSeg task and HNLNL. It records same-ID Dice against the pinned reference, including the separate volume of omitted ID 7, from raw predictions. It retains predictions, checks the six-label RTSTRUCT round trip and patient-space laterality, and records elapsed time and sampled process VRAM. No GPU run or acceptance marker was produced during this implementation. Local loading and fixture results do not establish clinical or manuscript readiness.

### Additional nodal weight checks (2026-10-15)

- **Wen et al., Medical Physics 2024**, [doi:10.1002/mp.17330](https://doi.org/10.1002/mp.17330): the indexed article describes CMU-net for six pelvic elective regions (160 cases; 120 training, 40 testing). No trained checkpoint was identified in the DOI/title/author/model-name searches across GitHub, Zenodo and Hugging Face. The publisher page remained behind browser security verification, so the full text and supplements were not verified. The related open-access Wen pelvic-CTV paper is a different article and does not establish availability of this model.
- **Buhl et al., Radiotherapy and Oncology 2024**, [doi:10.1016/j.radonc.2024.110567](https://www.thegreenjournal.com/article/S0167-8140(24)03545-X/fulltext): accessible full text describes four nnU-Net v1 models, by laterality and internal-mammary extension to intercostal space 3 or 4. It links one 3.03 MB DOCX supplement, whose retrieval returned HTTP 403. No trained checkpoint was identified in the paper or author/DBCG searches across GitHub, Zenodo and Hugging Face. A future release would need the four checkpoint ensembles, exact class maps, preprocessing, postprocessing and a model licence.

These are bounded availability checks, not proof that no release exists elsewhere.

## MONAI postprocessing device decisions

Inspection of the catalog-selected inference configs on 2026-10-15 gives the following decisions. Channel counts include background. `postprocess_on_cpu: true` inserts `EnsureTyped(keys="pred", device="cpu")` immediately before inversion and sets `Invertd.device` to CPU in a job-local compatibility config. Softmax remains before inversion; argmax remains after it. Network/inferer devices and bundle files remain unchanged. YAML loading uses PyYAML in the worker environment.

| Catalog task | Channels | Postprocessing order relevant to inversion | CPU flag |
| --- | ---: | --- | --- |
| `monai_spleen_ct` | 2 | Softmax → inversion → argmax | On |
| `monai_multi_organ_ct` | 8 | Softmax → inversion → argmax | On |
| `monai_pancreas_dints_ct` | 3 | Softmax → inversion → argmax | On |
| `monai_pediatric_abdominal_ct` | 4 | Softmax → inversion → argmax | On |
| `monai_renal_unest_ct` | 4 | Softmax → inversion → argmax | On |
| `monai_swin_unetr_btcv_ct` | 14 | Softmax → inversion → argmax | On |
| `monai_whole_body_ct` | 105 | Softmax → argmax → nearest-neighbour inversion of one label channel | Off |
| `monai_ventricular_short_axis_mr` | 4 | Softmax → `Invertd` → argmax; preprocessing has no spatial transform to invert | Off |
| `monai_whole_brain_unest_mr` | 133 | Softmax → `Invertd` → argmax; preprocessing has no spatial transform to invert | Off |
| `monai_prostate_anatomy_mr` | 3 | Argmax → connected-component filtering → nearest-neighbour inversion of one label channel (set by the runner) | Off |

The six enabled pipelines invert interpolated multi-channel predictions on the original grid. Whole-body CT and prostate anatomy MRI already reduce them to one label channel before inversion. Cardiac MRI and whole-brain MRI perform loading, channel setup and intensity/type conversion without spatial resampling or orientation changes, so their `Invertd` calls do not perform spatial inversion. The change does not reduce inference or softmax memory. CPU inversion uses host RAM and may change numerical results or wall time; GPU off/on agreement remains to be measured with the [comparison script](https://github.com/kstawiski/rtsegmentator/blob/main/scripts/compare_monai_postprocessing.py) and [operations procedure](https://github.com/kstawiski/rtsegmentator/blob/main/docs/OPERATIONS.md#image-libraries-and-monai-inversion). Existing model-domain and acceptance restrictions still apply.

The container also installs Ubuntu Jammy `libxrender1`, which supplies the `libXrender.so.1` required by OpenCV in the CERR prostate runtime. This library addition requires an image rebuild.

BiomedParse v2 (`biomedparse_prompted`) uses the pinned upstream 3D inference method at `e02096c03af0d79c6994ffc2d60a49eeb0361e1f`. For a detected object, a single CT, MR or PET series and one documented target produce a prompt-named ROI and `.dcm.biomedparse.json` with slice existence scores, decisions and voxel count. No detected object is a valid empty result; the result package includes the explanatory note and excludes the model's prefixed sidecars. Supported targets are recorded in `catalog/biomedparse-prompts.json`, derived from the v2 README and verbatim 3D example prompts; the v1 `target_dist.json` is not used. Unsupported targets and multiple `[SEP]` prompts are rejected.

Code: Apache-2.0. Weights: CC BY-NC-SA 4.0, for research and development only, not clinical decisions. Owner accepted these terms on 2026-10-22. This task selects one target; it does not define an elective nodal atlas. Published v1 and BoltzFormer benchmark results are distinguished from the released v2 volumetric checkpoint in the catalogue card. See [the upstream v2 README](https://github.com/microsoft/BiomedParse/blob/e02096c03af0d79c6994ffc2d60a49eeb0361e1f/README.md), [Nature Methods](https://doi.org/10.1038/s41592-024-02499-w) and [BoltzFormer](https://arxiv.org/html/2503.02841v2). GPU memory use and model agreement remain unmeasured locally.


## CT input preparation

The following CT tasks share reconstruction-field fill preparation before their runners read the converted
job-local NIfTI. Source-series headers must all identify CT; MR and PET inputs to the same task IDs
bypass preparation. Border-connected values below −1500 HU must match a reconstruction-circle exterior.
The detector uses acquired slices only, array axis 2 under the orientation contract, including oblique
series. In each slice, only exterior voxels equal to that slice's most frequent exterior value become
−1024 HU; different low values and interior low regions remain. An input without recognised exterior fill is left byte-identical, with no NIfTI
write. The grid, affine, orientation sidecar, acquired DICOM series and export references remain unchanged.
The job log records the replaced voxel count, residual exterior voxels below −1500 HU and replacement value; a positive residual count emits a warning. `ct_padding.py` is required by preflight for
each task that preflight checks; the two TotalSegmentator tasks have no preflight entry. The declared task set is `CT_PADDING_TASKS` in that module.

| Task | Input consumer | Image-derived statistics reached after preparation |
| --- | --- | --- |
| `bamf_liver_lesions_ct` | `run_nnunet_v2.py`, `case_0000.nii.gz` | Unmasked mean and standard deviation after nonzero crop. |
| `lnctvseg_nnunet_v1` | `run_lnctvseg.py`, `case_0000.nii.gz` | `nonCT` mean and standard deviation after crop and resampling. |
| `medical_sam3_3d_prompted` | `run_medical_sam3.py`, `input.nii.gz` | Per-frame finite-pixel percentiles. |
| `medsam_vit_b_box_2d` | `run_medsam.py`, `input.nii.gz` | Minimum and maximum of the whole CT after the window from -160 to 240 HU, then of the resized slice. |
| `monai_whole_body_ct` | `monai.bundle run`, `input.nii.gz` | Nonzero-voxel mean and standard deviation, then image min/max. |
| `mrsegmentator` | `mrsegmentator`, `input.nii.gz` | Unmasked mean and standard deviation after nonzero crop. |
| `myeloma_spine_verse20_early_ct` | `run_nnunet_v2.py`, `case_0000.nii.gz` | Unmasked mean and standard deviation after nonzero crop. |
| `myeloma_spine_verse20_mm_ct` | `run_nnunet_v2.py`, `case_0000.nii.gz` | Unmasked mean and standard deviation after nonzero crop. |
| `myeloma_spine_verse20_stable_ct` | `run_nnunet_v2.py`, `case_0000.nii.gz` | Unmasked mean and standard deviation after nonzero crop. |
| `nninteractive_v1_prompted` | `run_nninteractive.py`, `input.nii.gz` | Mean and standard deviation within a nonzero-projection bounding box. |
| `nninteractive_v2_prompted` | `run_nninteractive.py`, `input.nii.gz` | Mean and standard deviation within a nonzero-projection bounding box. |
| `sam_med2d_prompted` | `run_sam_med2d.py`, `input.nii.gz` | Prompted-slice finite-pixel percentiles. |
| `segvol_prompted_ct` | `run_segvol.py`, `input.nii.gz` | Whole-image mean used to select foreground before selected-voxel statistics. |
| `siam_v3_head_mr_ct` | `SIAMpred.entry_point`, `case.nii.gz` | Unmasked mean and standard deviation after nonzero crop. |
| `teeth` | `TotalSegmentator`, `input.nii.gz` | Unmasked mean and standard deviation of a box 10 mm around the predicted teeth. In a small field of view the box can reach the fill. |
| `thigh_shoulder_muscles` | `TotalSegmentator`, `input.nii.gz` | Unmasked mean and standard deviation after nonzero crop; one model serves CT and MR. |
| `totalspineseg` | `totalspineseg`, `input.nii.gz` | Unmasked mean and standard deviation after nonzero crop, in both steps. |
| `voxtell_v1_1_text_prompted` | `run_voxtell.py`, `input.nii.gz` | Unmasked z-score after nonzero crop. |

Other CT tasks and all MR and PET tasks bypass this extension. The existing NV-Segment CT preparation
retains its base head-foot-axis detection and replacement of every recognised exterior voxel, with shared writing code. `pam_prompted` and `sam_med3d_turbo_prompted` remain
outside the declared set: PAM's window statistics depend on the guiding mask, while SAM-Med3D uses
positive-intensity crop voxels unless none exist. Neither conditional path guarantees exclusion of fill
for every supported input or prompt.

Segmentation tasks have no separate refusal for a mostly padded volume. Fully padded slices and unexplained
interior low values are not repaired. The separate NV-Reason-CT report HU refusal rules are unchanged.

Both shared RTSTRUCT writers check the saved frame, study, series, image instances and SOP classes against
the selected sources, require the top-level study to belong to the source series, require every non-empty structure to be represented, and check every contour vertex
against the acquired image extent using the accepted in-plane basis. Image SOP classes may match either
the source dataset or its file meta. Empty named inputs are reported in conversion notes and manifest notes,
including when every input reaching a converter is empty and no RTSTRUCT is created. Earlier task exits
may supply only model-level empty reporting. Stale final files and export sidecars are removed before
conversion. Writers stage outside the output directory on the same filesystem, validate the saved file,
write the export record and atomically publish the RTSTRUCT. Handled failures remove staging files and
sidecars. Task reruns clear their own output while preserving skipped completed tasks. Empty models'
RTSTRUCTs and orientation records are excluded from result packages, the tables and maps those runs wrote are kept, and the models are recorded as empty in the manifest.

These checks establish input handling only. GPU inference and technical acceptance for the changed release
remain required. Both GTRC tasks and BiomedParse require new acceptance markers because their source hashes change. These checks do not establish clinical performance.
