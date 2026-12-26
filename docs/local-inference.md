# Local models in the desktop app

The desktop app can run TotalSegmentator on your own computer, and then no image leaves it. The models need a fast
graphics card or a Mac with an Apple processor. If your computer has neither, use a [compute server](compute-server.md) or
[Google Colab](colab.md).

RTsegmentator is research software. Check every contour before you use it.

## Set up the models

1. Open the Compute page. The app checks your computer and says whether it can run the models. If it cannot, the page
   gives the reason.
2. Choose **Set up local models**. The app downloads Python, PyTorch and TotalSegmentator, installs them in its own
   folder and tests them. You need no administrator rights.
3. Start a job. Each model downloads its weights the first time you use it, in up to six parts. If this is interrupted,
   start the job again. The parts that are complete stay.

You can cancel the setup at any time. Files that are already complete stay for a week, so the next attempt continues
from there. Nothing counts as installed until the test at the end has passed.

After an app update the page may say that newer model software is needed. Install it in the same way. The download is as
large as the first time, and the model weights stay.

## What your computer needs

| Computer | Can it run the models? |
|---|---|
| Windows or Linux with an Intel or AMD processor and an NVIDIA card | Yes, with 6 GB of graphics memory and 16 GB of memory. The card must be a GeForce GTX 10 series or newer. The driver must be version 528.33 (Windows) or 525.60.13 (Linux) or newer. |
| Mac with an Apple processor (M1 or newer) | Yes, with 16 GB of memory and macOS 14 or newer. |
| Windows or Linux with an Intel or AMD processor and no such card | Slowly. The app advises a compute server or Google Colab and offers a version for the processor under **Set up anyway**. |
| Windows with an ARM processor | Slowly, as above. PyTorch cannot use the graphics of these computers. |
| Mac with an Intel processor, Linux with an ARM processor | No. |

With several NVIDIA cards, the app uses the suitable one with the most memory. Long scans need more memory than short
ones. For a scan of about one metre, use a computer with 32 GB of memory. If a job runs out of memory, close other
programs, or run it on a compute server or Google Colab.

The setup needs this much space and download:

| Version | Download | Free space during setup | Used afterwards, without weights |
|---|---|---|---|
| Windows, NVIDIA GTX 16 or RTX 20 series and newer | 3.8 GB | 16.4 GB | about 6 GB |
| Windows, NVIDIA GTX 10 series | 3.3 GB | 15.1 GB | about 5 GB |
| Windows, processor only | 0.6 GB | 7.1 GB | 1.8 GB |
| Linux, NVIDIA GTX 16 or RTX 20 series and newer | 4.4 GB | 16.9 GB | 8.6 GB |
| Linux, NVIDIA GTX 10 series | 3.9 GB | 15.5 GB | about 8 GB |
| Linux, processor only | 0.7 GB | 7.2 GB | 2.7 GB |
| Mac | 0.4 GB | 6.1 GB | 1.8 GB |

The weights come on top. The whole-body CT model `total_v3` needs 1.8 GB for them, and the earlier version `total` 1.2 GB.

## How long it takes

The setup takes a few minutes on a fast connection. At 100 Mbit/s the largest download alone takes five to six minutes.

These times come from runs on GitHub's test computers, which have a very fast connection and no NVIDIA card. The
test is the model `body` on a small public CT of 122 × 101 × 30 voxels, including the download of its weights.

| Test computer | Setup | Model `body` |
|---|---|---|
| Mac, Apple GPU | 34–37 s | 80–90 s |
| Linux, processor only | 15–23 s | 54–82 s |
| Windows, processor only | 93–120 s | 76–79 s |
| Windows with an ARM processor | 115 s | 138 s |

A planning CT has many times more voxels. With an NVIDIA GeForce RTX 2080 Ti, the model `total_v3` took about two and a
half minutes for a CT of the pelvis with 178 slices (36 cm). It took nine minutes for 534 slices (107 cm). Expect much
longer on a processor. On a Mac the app never uses the processor for the models, because one step that took 0.6 s on the
test computer's Apple GPU took 74 s on its processor.

## Hospital networks

The setup and the first use of a model need these addresses:

- `files.pythonhosted.org` and `download-r2.pytorch.org` for the packages
- `releases.astral.sh`, `github.com` and `release-assets.githubusercontent.com` for Python and the model weights

The app uses the proxy settings and the certificates of your computer. A network that inspects encrypted traffic works
when your IT department has added its certificate to the computer. A proxy that asks for a user name and password does
not work.

The app checks every package against a checksum that is part of the app. It sends no information about you, your
computer or your images, and the usage statistics of TotalSegmentator are switched off.

## Files

Everything is in the folder `runtime` in the app's data folder.

| Name | Content |
|---|---|
| `env` | Python, PyTorch and TotalSegmentator |
| `weights` | Model weights |
| `totalsegmentator` | Settings of TotalSegmentator |
| `install.log` | Record of the last setup |
| `downloads`, `cache`, `tmp` | Used during the setup only |

The app does not change another Python on your computer, the search path or the Windows registry. Removing the local
models on the Compute page deletes all of these files, including the weights. Your jobs and results stay.

## If the setup fails

| Message | What to do |
|---|---|
| The NVIDIA driver is too old | Install the current driver from `nvidia.com/drivers`, restart the computer and start the app again. |
| The NVIDIA driver does not answer | Restart the computer. If this does not help, install the driver again. |
| The disk is full, or has too little free space | Free the space the message names and start the setup again. |
| The download was interrupted | Check the connection and start the setup again. It continues where it stopped. |
| The secure connection could not be verified | Ask your IT department to add its certificate to your computer or to exempt the addresses above. |
| The network refused the download, or its proxy asks for a sign-in | Ask your IT department to allow the addresses above. |
| The antivirus program blocked a file, or keeps it locked | Wait a minute and try again. If it happens again, ask your IT department to allow the app's folder. |
| The security policy blocks programs that are installed for one user | Ask your IT department to allow the app's folder, or use a compute server or Google Colab. |
| The folder is too long for Windows | Windows limits the length of file names with their folders. Use a Windows account with a shorter name. |
| The graphics card failed the test | Update the driver and try again. If it fails again, use a compute server or Google Colab. |

For any other message, look at the end of `install.log`.

## Where the limits come from

- nnU-Net, which runs the models, asks for [4 GB of free graphics memory][nnunet]. TotalSegmentator reports
  [6.1 to 11.4 GB for its 1.5 mm model][totalseg] on a large card. nnU-Net moves its results to the main memory when the
  card is full, so a smaller card is enough.
- We measured a job with `total_v3` on a GeForce RTX 2080 Ti with 11 GB. A public CT of the pelvis with 178 slices (36 cm)
  took up to 5.8 GB of graphics memory and 7.7 GB of main memory. The job also finished in the same time with only 5 GB of
  graphics memory and 12 GB of main memory.
- The same CT, stacked three times to 534 slices (107 cm), took 18 GB of main memory. The authors of nnU-Net
  measured [13 to 32 GB][pr648] with TotalSegmentator 2.18 for scans of 171 to 1940 slices.
- Programs built with CUDA 12 need at least the NVIDIA drivers given in [NVIDIA's release notes][cuda].
- The app installs PyTorch 2.8. Its build for CUDA 12.8 supports the RTX 50 series and [no longer the GTX 10
  series][arch], so these older cards get the build for CUDA 12.6.
- TotalSegmentator recommends the Apple GPU on a Mac. Users measured [about 90 to 120 s for a scan on an M3 Max and
  8 minutes on an M2 Pro][mac].

[nnunet]: https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/installation_instructions.md
[totalseg]: https://github.com/wasserth/TotalSegmentator#resource-requirements
[pr648]: https://github.com/wasserth/TotalSegmentator/pull/648
[cuda]: https://docs.nvidia.com/cuda/archive/12.9.0/cuda-toolkit-release-notes/
[arch]: https://dev-discuss.pytorch.org/t/cuda-toolkit-version-and-architecture-support-update-maxwell-and-pascal-architecture-support-removed-in-cuda-12-8-and-12-9-builds/3128
[mac]: https://github.com/wasserth/TotalSegmentator/issues/250

## For developers

`local_runtime.py` holds the hardware check and the setup. The exact packages with their checksums are in
`requirements-local/`, one file for each version in the table above. To update them, change
`requirements-local/requirements.in` and run

```sh
python scripts/lock_local_runtime.py --exclude-newer 2026-12-10
```

with a current date. Every installed app then offers the update.

The workflow `local-runtime.yml` installs the models on Windows, macOS and Linux and segments the small public CT. It
also runs the setup through a proxy that replaces the certificates, and installs the NVIDIA versions up to the test of
the card. Test a new version on a computer with an NVIDIA card before a release, because GitHub's computers have none.
