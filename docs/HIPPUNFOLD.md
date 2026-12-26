# HippUnfold local inference

The ADNI T1 task uses v1.5.3 with the bigbrain atlas. The Maguire T2 task uses
the v2 development image with multihist7. The collector accepts their final
`space-cropT1w` and `space-cropT2w` subfield maps, respectively. v1 omits the
`label-hipp` entity and v2 includes it. Each hemisphere is resampled with nearest
neighbour interpolation onto the model-input grid before combination. The
existing left/right label map is preserved. Missing or ambiguous hemispheres
stop conversion.

## Model files

`rtseg-models get hippunfold_adni_t1_subfields_mr` and
`rtseg-models get hippunfold_maguire_t2_subfields_mr` download these files and put them where the workflow opens
them. The folder in the table is below `runtime-homes/hippunfold-cache` in the model folder.

| Folder or file | Task | Source |
| --- | --- | --- |
| `model/trained_model.3d_fullres.Task301_ADNI_T1w_successful.nnUNetTrainer.tar` | T1 | [Zenodo 15297857](https://zenodo.org/records/15297857) |
| `model/Dataset001_HippUnfoldMag.nnUNetTrainer__nnUNetPlans__3d_fullres.tar.gz` | T2 | [Zenodo 18432751](https://zenodo.org/records/18432751) |
| `template/CITI168`, `template/upenn` | T1 and T2 | [OSF v8acf](https://osf.io/v8acf/) |
| `atlas/bigbrain` | T1 | [OSF v8acf](https://osf.io/v8acf/) |
| `atlases/tpl-multihist7` | T2 | [Zenodo 18451323](https://zenodo.org/records/18451323) |

The archives stay packed, because the workflow unpacks them for each job. RTsegmentator 1.2 put the two archives into
`weights/hippunfold`, where HippUnfold does not look. Move them to the `model` folder above instead of
downloading them again. Then you can delete `weights/hippunfold` and `sources/HippUnfold`.

`rtseg-models` verifies the size and the checksum. The runner checks only that the files exist and are not empty,
and names the missing one. For a Maguire archive in another place, pass
`--model-archive /path/to/the/archive.tar.gz` to `run_hippunfold.py`.

## Container images

- **T1:** `apptainer pull images/hippunfold/hippunfold-v1.5.3.sif docker://khanlab/hippunfold@sha256:b14d6593839d09de56c21c585df2c02fe78e045d53f445f9d52727dd766a408a`.
  This is the image with the tag `v1.5.3`.
- **T2:** RTsegmentator was tested with the image that had the tag `dev-v2.0.0` in August 2026. The publisher
  replaced it on 26 September 2026, so the tag now gives a different image. The tested image does not contain
  the conda environments of its workflow. They are in the folder `runtime-homes/hippunfold-v2-overlay-dir`, which has
  no download. For a new installation, use a copy of the tested image and of this folder. The manifest
  `models/manifests/hippunfold.json` has the checksum of the image.

HippUnfold 2.4.1 is the newest release. It contains both models, but the publisher has no container image for it, and
it no longer contains the bigbrain atlas that the T1 task uses.

## Offline workflow for T2

The cache, the archive and the v2 overlay are mounted read-only.
All derived outputs and Snakemake work files go under the job work directory.

The v2 image's `download_nnunet_model` rule uses `storage(model_dict["url"])`.
Setting the cache directory alone does not remove its HTTP dependency. Only
the HTTP storage plugin is bundled, so a filesystem URL is insufficient.
`hippunfold_offline.smk` uses documented
[Snakemake module rule exclusions](https://snakemake.readthedocs.io/en/stable/snakefiles/modularization.html#modules)
to import the bundled processing rules without model, template, or atlas
download/copy rules. The staged resources become ordinary external inputs;
the model archive is no longer a temporary output that Snakemake can delete.
An incomplete resource cache fails with a local missing-input error. No
container or bundled workflow files are modified.

This adapter targets the bundled v2 workflow and its rule names. Check it
again when updating the image. CPU regression tests cover collection,
resampling, missing outputs, and command construction. They do not establish
GPU inference success or clinical readiness.
