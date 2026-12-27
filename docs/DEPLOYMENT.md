# Deployment

The supported examples are a single GPU container and a portal connected to an SSH GPU worker. Keep uploads and outputs on controlled storage. Put the portal behind authenticated TLS; the code has no user authentication or API-key enforcement. Only the settings on the Admin page need a password.

To give the desktop app a GPU on another computer, use [your own compute server](compute-server.md). It needs no portal, model bundle or SSH, and it checks an access key.

## Single host with local GPU

Use `compose.yaml`. Supply a compatible NVIDIA driver/container runtime, a model bundle and isolated runtime environments. Mount models at `/models`, runtimes at `/runtimes`, persistent jobs at `/data`, and writable temporary files at `/scratch`. Model and runtime mounts are read-only. Preserve bundle symlinks and interpreter dependencies when transferring runtimes; copying a virtual environment alone may not make it relocatable. The command `rtseg-models` downloads the model files from their publishers, see [Model downloads](model-downloads.md).

```bash
cp .env.example .env
# Edit the bundle locations and ENABLED_EXTERNAL_MODELS.
docker compose build
docker compose up -d
curl -fsS http://localhost:8080/api/v1/health
curl -fsS http://localhost:8080/api/v1/models
```

The source Dockerfile is a generic CUDA image, not an export of a site-specific production image. The image installs the GL/X11/glib runtime libraries required by OpenCV and checks `cv2` and `rt_utils` imports during the build. Check the built image's drivers and model runtimes before use. See the model ledger for retained input and licensing restrictions.

## TLS proxy

The Compose file publishes port 8080 on `127.0.0.1`, so only the host itself can connect. If the proxy runs on another machine, set `PORTAL_BIND` to the host address that the proxy uses, and let only the proxy reach that port.

The proxy must send `X-Forwarded-For` and `X-Forwarded-Proto`. The portal accepts them only from the addresses in `FORWARDED_ALLOW_IPS`, by default `127.0.0.1`. If the proxy runs in another container or on another host, set this variable to the address from which the proxy connects to the portal. For a proxy on the Docker host and the portal in Compose, this is the gateway address of the Compose network. Separate several addresses or networks with commas. List only proxies, because a listed client can claim any address. Without the right address the administrator's cookie lacks the `Secure` attribute, and all users share one limit for wrong passwords.

## Portal and SSH GPU worker

Run `compose.remote-worker.yaml` on the GPU host. Supply `SSH_AUTHORIZED_KEY` from an external environment. The example publishes SSH on port 2222. Install the portal's private SSH key and known-hosts file outside the repository. Configure the portal account's SSH alias so ordinary `ssh worker@rtsegmentator-worker` and `scp` use the correct host, port and identity; there is no separate application port variable. Mount `config` alongside the private key and `known_hosts` in the portal account's SSH directory. For example:

```sshconfig
Host rtsegmentator-worker
    HostName gpu-worker.example.org
    User worker
    Port 2222
    IdentityFile ~/.ssh/rtsegmentator_worker
    UserKnownHostsFile ~/.ssh/known_hosts
    IdentitiesOnly yes
```

The alias applies to every SSH, SCP and rsync transfer. This avoids separate port settings drifting between those clients.

On the portal, set:

```text
WORKER_MODE=ssh
SEGMENTATION_WORKER=worker@rtsegmentator-worker
REMOTE_JOB_ROOT=/home/worker/jobs
REMOTE_PYTHON=/opt/rtsegmentator/venv/bin/python
REMOTE_RUNNER=/app/run_task.py
REMOTE_APP_ROOT=/app
REMOTE_MODEL_ROOT=/models
REMOTE_RUNTIME_ROOT=/runtimes
PORTAL_DATA=/data
```

Start a single application process with `uvicorn app:app --host 0.0.0.0 --port 8080 --workers 1`. Generic systemd and Supervisor examples are in `dicom-rt-portal.service` and `deploy/`. The container and these examples keep new files unreadable for other accounts on the host; if you start uvicorn yourself, run `umask 077` first. The worker receives only the selected series and required paired inputs/prompts. Configure writable scratch storage on the worker. Whole-job SSH mode and per-task SSH routing explicitly pass `REMOTE_SCRATCH_ROOT` as `RTSEG_SCRATCH_ROOT`, `REMOTE_NV_REASON_CT_CACHE` as `RTSEG_NV_REASON_CT_CACHE`, and `REMOTE_TOTALSEG_WEIGHTS_PATH` as `TOTALSEG_WEIGHTS_PATH` when set. They also pass application/model/runtime roots and the coverage mode. These settings do not require SSH `AcceptEnv`.

## Configuration

| Variable | Behavior |
|---|---|
| `WORKER_MODE` | Public default `local`; also accepts `ssh`, `colab`, `auto`. The desktop app sets `desktop`, which is not meant for servers |
| `PORTAL_DATA` | Job/upload root; default `data` beside `app.py`, container `/data` |
| `PORTAL_BIND` | Host address on which `compose.yaml` publishes port 8080; default `127.0.0.1` |
| `FORWARDED_ALLOW_IPS` | Addresses of proxies whose forwarded headers the portal accepts; default `127.0.0.1`. See [TLS proxy](#tls-proxy) |
| `PORTAL_CONFIG_DIR` | Folder of its own for the administrator password hash and the language model settings; default `<PORTAL_DATA>/.config`. Use a local disk if the data folder is a network share that ignores file permissions. In a container, mount the folder so that the settings survive a new container |
| `GUIDELINE_QUOTES_DIR` | Folder with your own [guideline quotation files](guideline-protocols.md#private-quotation-texts); default `guidelines/quotes`. The portal works without them |
| `TARGET_SHOW_QUOTES` | `1` shows these quotations on the Targets tab and in downloads; default `0` |
| `RTSEG_APP_ROOT` | Runner scripts and catalogs; defaults to the script directory, examples `/app` |
| `RTSEG_MODEL_ROOT` | Model assets; default `/models` |
| `RTSEG_RUNTIME_ROOT` | Isolated runtimes; runner fallback is the model root, examples explicitly `/runtimes` |
| `RTSEG_SCRATCH_ROOT` | Optional runner scratch; unset creates a per-job `rtseg-*` directory under system temp and removes it at exit. An unwritable setting falls back to short system temp. A writable path over 60 bytes retains scratch/cache placement but uses short system temp for `TMPDIR`/`TEMP`/`TMP`. Examples use `/scratch` |
| `RTSEG_DEVICE` | Device for the TotalSegmentator tasks: `gpu` (default), `mps` on an Apple silicon Mac, or `cpu` |
| `LOCAL_PYTHON` | Python interpreter that runs the models in local mode; default the portal's own |
| `PORTAL_PYTHON` | Python interpreter for the portal's own CPU scripts, such as the guideline target builder; default `LOCAL_PYTHON` |
| `ENABLED_EXTERNAL_MODELS` | Comma-separated external tasks allowed in local mode |
| `ENABLED_MODELS_FILE` | Additional task names, one per line; default `<PORTAL_DATA>/enabled-models.txt`; blank/comment lines ignored |
| `CATALOG_TTL_SECONDS` | Cache lifetime, default 600; enabled-file changes also trigger refresh |
| `PREFLIGHT_TIMEOUT_SECONDS` | Model preflight timeout, default 900 |
| `TASK_TIME_LIMIT_SECONDS` | Local/SSH task time limit, default 43200 |
| `TASK_STOP_GRACE_SECONDS` | Local process-tree termination grace, default 45. Windows ends a stopped task at once |
| `MAX_UPLOAD_BYTES` | Limit for one upload, both as sent and with all its ZIP archives unpacked, default 8589934592 bytes |
| `RETENTION_HOURS` | Job/upload retention, default 24. Retention leaves other folders in `PORTAL_DATA` alone |
| `RTSEG_ORIENTATION_VALIDATION` | Portal fallback marker directory; default `<RTSEG_MODEL_ROOT>/orientation-validation` |
| `RTSEG_CERR_MODERN_PYTHON` | Optional override of `<RTSEG_RUNTIME_ROOT>/envs/segmentation-modern/bin/python` |
| `RTSEG_CERR_PROSTATE_PYTHON` | Optional override of `<RTSEG_MODEL_ROOT>/runtime-homes/cerr/env6-prostate/bin/python` |

The [target settings](guideline-targets.md#configuration) limit guideline target builds and choose their Python environment. The [language model variables](language-model-layer.md#endpoint-and-data) apply until an administrator saves settings on the Admin page.

Check the actual catalog after deployment. A source manifest or historical validation record does not install a model, enable it, or establish clinical suitability.

## First administrator password

The Admin page holds the language model settings. Set its first password on the portal server, because the browser cannot set it. In the portal program folder, use the account and the Python that run the portal:

```bash
python portal_llm.py set-admin-password --data /data
```

Replace `/data` with the `PORTAL_DATA` folder. If the portal runs with `PORTAL_CONFIG_DIR`, give that folder with `--config-dir` instead of `--data`. With the Compose file, run:

```bash
docker compose exec rtsegmentator /opt/rtsegmentator/venv/bin/python portal_llm.py set-admin-password
```

The command asks for the password twice. The password needs at least 12 characters. The portal does not need a restart. See [Language model and Admin page](language-model-layer.md#portal-administration).

## Updates and rollback

Keep the preceding image and configuration until the replacement passes import, health, upload and synthetic geometry checks. Wait for active jobs and uploads to finish before recreation. Retain model/runtime checksums separately. If startup or verification fails, restore the previous image/configuration and inspect retained job state. Do not overwrite the model bundle while a job is using it.

### From 1.2.0 to 1.3.0

- Several models gave wrong contours in versions 1.0.0 to 1.2.0. The [changelog](https://github.com/kstawiski/rtsegmentator/blob/main/CHANGELOG.md) lists them under "Do not use these earlier results". Run those jobs again from the images.
- `monai_whole_brain_unest_mr` and `medlsam_structseg_han_oars` are no longer offered. `synthseg_v1_brain` now accepts only MRI, and `sat3d_prompted` only CT.
- Copy the new program files to every GPU worker together with the portal. The portal now compares the versions. If the worker has another version, the portal offers none of its models and says so in the model list.
- Update compute servers together with the apps. The app still accepts an older server, but the contours from that server can have the errors of its version.
- If a worker sends models to Colab, delete the old archives in `runtime-homes/colab-bundles` of its model folder. Version 1.3.0 makes new ones.
- If you retry a job from an earlier version, all its models run again. A job with a model that is no longer offered for its images cannot be retried. Start a new job without that model.
- Compare your Python environments with the [environment list](model-downloads.md#environments). It gives the program versions that we tested. `requirements-segmentation-modern.txt` has new versions, so rebuild `envs/segmentation-modern` from it. The new task `nninteractive_v2_prompted` needs its own folder `runtime-homes/nninteractive-2.9.0-site`.
- Install moosez 4.0.1 in the environment `envs/moose` before you use a MOOSE task. The tasks refuse version 3.
- Install Spinal Cord Toolbox 7.4 in `runtime-homes/sct/sct_7.4` before you use a `sct_*` task. The tasks no longer use version 7.3. If you set `RTSEG_SCT_ROOT`, change it to the new folder. The [model ledger](external-models.md) says which model folders you can copy from version 7.3.
- Move these files in the model folder, or download them again with `rtseg-models`:

    | Model | Old place | New place |
    | --- | --- | --- |
    | HD-BET, also for `gouhfi_v2_*` and `rano2_assist_t1c_mr` | `weights/hd-bet/release_2.0.0` | `runtime-homes/hd-bet/hd-bet_params/release_2.0.0` |
    | `monai_multi_organ_ct` and `monai_pancreas_dints_ct` | `weights/monai-bundles/multi_organ_segmentation` and `weights/monai-bundles/pancreas_ct_dints_segmentation` | Download both again. They are new versions in the folders `multi_organ_segmentation-0.0.7` and `pancreas_ct_dints_segmentation-0.5.4` |
    | `mnms_cardiac_cine_mr` | `weights/nnunet-v1/model-zoo/3d_fullres/Task114_heart_MNMs` | Download it again. The model now also needs `weights/nnunet-v1/model-zoo/2d/Task114_heart_MNMs` |
    | HippUnfold | `weights/hippunfold` | `runtime-homes/hippunfold-cache/model`, see [HippUnfold](HIPPUNFOLD.md) |
    | nnU-Net version 1 | `weights/nnunet-v1/model-zoo/nnUNet/CONFIGURATION` | `weights/nnunet-v1/model-zoo/CONFIGURATION` |

- `rtseg-models` never replaces files that are there. To use a newer model, delete or rename its old folder first. The [model list](model-downloads.md) gives the versions.
- Models that were installed by hand with only some of their folds are no longer ready. Install the missing folds.
- Renew the acceptance of these tasks on each GPU worker that runs them. The catalog keeps the tasks with a bound marker disabled until then:
    - Marker bound to source files that changed: `gtrc_fdg_petct_ttb`, `gtrc_psma_petct_ttb`, `biomedparse_prompted`, `nci_monai_prostate_lesion_bpmri`, `umambamtl_cspca_bpmri`.
    - New program or model version: all `moose_clin_ct_*`, `dentalsegmentator`, `lungmask_*`, `lungtumormask_ct`, `totalspineseg`, `vibesegmentator`, `gouhfi_v2_*`, all `sct_*`, `raidionics_mediastinal_lymphnodes`, `pediatric_thoracic_lymphoma`, `isrt_ct_*`, `monai_multi_organ_ct`, `monai_pancreas_dints_ct`, `monai_prostate_anatomy_mr`, `voxtell_v1_1_text_prompted`, and every task of the environment `envs/segmentation-modern` when you rebuild it.
    - Changed preparation of the images or of the result: `fastsurfervinn_t1_mr`, `rano2_assist_t1c_mr`, `mars_brainstem_t1_mr`, `myeloma_spine_verse20_*`, `cerr_mr_hn_nodule_smit`, `cerr_mr_rectum_gtv_smit`, `cerr_ct_hn_smit`, `cerr_ct_lung_oar_mrrn`, `mnms_cardiac_cine_mr`, `mrannotator_pelvis_prostate_mr`, `medsam2_ct_lesion_prompted`, `medical_sam2_prompted_ct`, `medsam_vit_b_box_2d`, `sat3d_prompted`.
    - New tasks: `urinary_oars_t2_mr`, `nninteractive_v2_prompted`.
- Repeat the orientation audit for tasks with left and right structures, `moose_clin_ct_lungs` first. The audit now also compares the sides. See [Operations](OPERATIONS.md).
- Scripts that read ROI names: two structures of the CADS brain models have new names. In `cads_open_557_brain_tissues`, `blood` is now `head_vessels` and `head_muscles` is now `rectus_eye_muscles`. In `cads_research_557_brain_tissues`, `blood` is now `head vessels` and `head muscles` is now `rectus eye muscles`, with spaces.
- More new ROI names: `cerr_ct_hn_smit` now names its 16 structures instead of `HN_Class_01` to `HN_Class_16`. In `mrannotator_pelvis_prostate_mr`, `FemoralHeads` is now `Femora_Upper` and `Ilium` is now `Bone_Pelvic`.
- The `isrt_ct_*` tasks and `pediatric_thoracic_lymphoma` no longer need the environment `envs/raidionics` or the lung model of Raidionics. The three `isrt_ct_*` tasks used up to 14.4 GiB of graphics memory in our tests. They need a graphics card with 16 GB.
- An upload through the API can now send up to 100 files in one request. The older requests still work.

### From 1.1.0 to 1.2.0

- Renew the acceptance markers of `gtrc_fdg_petct_ttb`, `gtrc_psma_petct_ttb`, `biomedparse_prompted`, `nci_monai_prostate_lesion_bpmri` and `umambamtl_cspca_bpmri` on each GPU worker that runs them. The markers are bound to source files that changed in this release. The catalog keeps these tasks disabled until the technical acceptance passes again.
- Copy the new program files to the SSH worker together with the portal. The conversion and the ISRT models run there.
- Install TotalSegmentator 2.18.0 and nnU-Net from `requirements-worker.txt` on each GPU worker. The page now preselects `total_v3`, and TotalSegmentator downloads its weights before the first job that uses it. On a worker without internet access, install them before the update with `totalseg_download_weights -t total_v3`.
- The portal now refuses a series that is not one volume, for example with two phases at the same slice positions. Scripts that sent such series get an error. Send each phase as its own series.
- `MAX_UPLOAD_BYTES` now also limits the unpacked size of all ZIP archives of one upload. Raise it if your users send larger archives.
- Keep `WORKER_MODE` as it is. The new value `desktop` is only for the [desktop app](desktop.md).
- The [changelog](https://github.com/kstawiski/rtsegmentator/blob/main/CHANGELOG.md) lists the earlier results to repeat.

### From 1.0.0 to 1.1.0

- Renew the acceptance markers of `gtrc_fdg_petct_ttb`, `gtrc_psma_petct_ttb` and `biomedparse_prompted` on each GPU worker that runs them. The markers are bound to source files that changed in this release. The catalog keeps these tasks disabled until the technical acceptance passes again. [BiomedParse](BIOMEDPARSE.md) gives the acceptance command. [GTRC-Net](GTRC_NET.md) describes what the acceptance must show, but the repository contains no script for it.
- `compose.yaml` publishes port 8080 only on `127.0.0.1` of the host. If other machines connected to the container directly, set `PORTAL_BIND` and put an authenticated [TLS proxy](#tls-proxy) in front.
- Target builds run on the portal host. If the portal was installed from `requirements.txt` alone, for example with an SSH worker, add the [packages of the builder](guideline-targets.md#configuration).
- If you store guideline quotations, replace the files together with the protocols. A file that does not match the installed protocol stops the guideline functions.

## Selected tasks on a separate SSH GPU

For a local portal whose GPU cannot run NV-Reason-CT, retain `WORKER_MODE=local` and set `REMOTE_GPU_TASKS=nv_reason_ct_report`. `auto` mode uses the same routing; local tasks retain their existing Colab fallback. Listed tasks always use SSH and do not enter local OOM fallback. Pure `ssh` mode still sends the whole job to its worker. The portable `colab` mode does not support this report task and keeps it disabled.

Use the existing `SEGMENTATION_WORKER`, `REMOTE_JOB_ROOT`, `REMOTE_PYTHON`, `REMOTE_RUNNER`, `REMOTE_APP_ROOT`, `REMOTE_MODEL_ROOT` and `REMOTE_RUNTIME_ROOT` settings above. Install the same application version and the isolated report runtime on the worker. Configure writable scratch with `REMOTE_SCRATCH_ROOT=/scratch`, an optional persistent cache with `REMOTE_NV_REASON_CT_CACHE=/scratch/nv-reason-ct-cache`, and, if needed, `REMOTE_TOTALSEG_WEIGHTS_PATH` for the worker's existing coverage weights. `RTSEG_NV_REASON_CT_COVERAGE_MODE` is forwarded explicitly over SSH. Other worker runtime configuration belongs in the worker environment.

The report transfer includes selected `input/`, paired `input_ct/` and `prompt.json` when present, plus finished RTSTRUCTs. Retrieval copies `output/report/` only for a routed report, then removes the remote job directory. Other routed tasks retrieve their named RTSTRUCT. Whole SSH jobs retrieve the complete output directory. The existing task time limit and remote runner stop apply; failed retrieval retains remote results for recovery. Files are copied into a hidden folder first and get their final names only after the whole copy succeeded. A routed task that finished on the worker without a result to copy fails, and its remote directory stays until the job is deleted or runs again. Local contour files survive report failure and retry.

Remote preflight runs during catalog refresh and is cached with the catalog. Local markers cannot enable a remote task. A failed remote check disables only routed tasks. Health reports remote reachability separately. Install and verify the remote report acceptance marker for the selected coverage mode before enabling the task.

The local container needs an SSH client, rsync, a private key and a verified known-hosts file. The Dockerfile supplies the clients. Keep credentials outside Git and mount the portal account's SSH directory read-only with an external Compose override:

```yaml
services:
  rtsegmentator:
    volumes:
      - ${RTSEG_SSH_CONFIG_DIR}:/root/.ssh:ro
```

The directory must contain the private key (mode 0600), `known_hosts`, and an SSH `config` entry resolving the worker alias, port and identity. Populate host keys through your normal verification process; do not disable host-key checking. The application uses batch SSH and does not prompt for passwords. Restart the portal after changing route configuration. Enabling remote routing does not itself install assets or bypass acceptance.
