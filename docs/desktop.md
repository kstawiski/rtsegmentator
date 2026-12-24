# Desktop app

RTsegmentator is also an app for Windows and macOS. It shows the same pages as the [portal](OPERATIONS.md) in its own window and stores your images on your computer. Data leaves the computer only through functions that you set up yourself, such as a compute server, Google Colab or a language model. RTsegmentator is research software. Review every contour and every draft against the source images.

The download has 120 to 210 MB and the installed app needs about 500 MB. It holds no model software and no model weights.

## Download

Get the file for your computer from the [latest release](https://github.com/kstawiski/rtsegmentator/releases/latest).

| Computer | File |
| --- | --- |
| Windows, usual choice | `RTsegmentator-<version>-windows-x64-setup.exe` |
| Windows, without installation | `RTsegmentator-<version>-windows-x64-portable.zip` |
| Mac with Apple silicon (M1 or later) | `RTsegmentator-<version>-macos-arm64.dmg` |
| Mac with an Intel processor | `RTsegmentator-<version>-macos-x64.dmg` |

You need Windows 10 version 1809 or later, or macOS 14 or later. On a Mac, **About This Mac** in the Apple menu names the chip and the macOS version.

The files do not carry a certificate that Windows and macOS trust yet, so both systems warn you at the first start. The next two sections show how to open the app. To check first that a file is the one we built, see [Check a download](#check-a-download).

## Install on Windows

1. Open the setup file. If the browser asks about the download, choose **Keep**.
2. Windows shows **Windows protected your PC**. Choose **More info**, then **Run anyway**.
3. Follow the installer. It needs no administrator rights and installs the app only for you.
4. Open **RTsegmentator** from the Start menu.

Some Windows 11 computers block the file with a message from **Smart App Control**, which has no button to continue. Microsoft offers [no exception for a single app](https://support.microsoft.com/en-us/topic/what-is-smart-app-control-285ea03d-fa88-4d56-882e-6698afdb7003). Smart App Control protects the whole computer, so ask the person who looks after it before you turn it off. A hospital computer may block unknown apps in other ways too. Only its IT department can allow them.

For the portable version, extract the whole zip file into a folder and open `RTsegmentator.exe` there. It does not start from inside the zip file.

## Install on a Mac

1. Open the dmg file and drag **RTsegmentator** onto **Applications**.
2. Open RTsegmentator from the Applications folder. macOS says that it could not verify the app. Choose **Done**, not **Move to Trash**.
3. Open **System Settings**, then **Privacy & Security**, and scroll down to **Security**.
4. Choose **Open Anyway** next to the message about RTsegmentator. The button is there for about an hour after step 2.
5. Confirm with **Open Anyway** and your password or Touch ID.

macOS remembers this choice. It asks again after an update of the app. Apple describes the same steps in its [Mac User Guide](https://support.apple.com/guide/mac-help/open-a-mac-app-from-an-unknown-developer-mh40616/mac).

## First start

The window opens with the **New job** page. **Choose folder** opens the folder dialog of your system, and the app copies the files of that folder. **Download results** asks where to save the file. Links to other websites open in your web browser.

The **Tools** menu prints the page, opens the [automation API](API.md) and shows the folders with your data and the logs. On a Mac, the print dialog looks for printers, so macOS may ask whether RTsegmentator can find devices on local networks. Only printing needs this.

RTsegmentator runs once per user. Opening it again brings its window to the front. If you close the window during a job, the app asks first. If you quit anyway, the job stops and starts again when you next open the app.

The window needs Microsoft Edge WebView2, which is part of Windows 11 and of most Windows 10 computers. Without it, RTsegmentator opens in your web browser and shows a small message. Keep that message open while you work, and choose **OK** there to quit. To get the window, install the [WebView2 Runtime](https://developer.microsoft.com/microsoft-edge/webview2/) and start the app again.

## Choose where the models run

Open the **Compute** page before the first job. The app runs the models in one of three places:

- **On this computer.** No image leaves it. You need a suitable NVIDIA graphics card or a Mac with Apple silicon, and the app downloads the model software once. See [Local models](local-inference.md).
- **On your own compute server.** This is a Docker container on another computer with an NVIDIA graphics card. Several people can use one server. See [Compute server](compute-server.md).
- **On Google Colab.** The app uses a GPU in your own Google account. See [Google Colab](colab.md).

The app removes the patient's identity from the DICOM files before it sends images to a compute server or to Google Colab. It does not change the pictures. Text that is burned into an image and the face in a head scan can still identify a person.

With the automatic choice, the app uses the first of these places that can run the job. A job that runs out of memory on this computer continues in the next place that is set up. If your compute server does not answer when a job starts, the job goes to Google Colab if that is set up. Choose **Compute server** or **This computer** if no images may go to Google. The app never uses Google Colab before you sign in and accept the conditions.

To connect a compute server, enter its address and its access key on the Compute page and choose **Connect**. The app saves both after the server has answered. The address starts with `https://`. An address with `http://` works only on this computer, in a private network or over Tailscale, because the app does not encrypt that connection.

The app deletes each job on the server when it ends, also when you cancel it or quit the app.

The app offers the TotalSegmentator tasks that need no licence key. The other models of the [catalog](models.md) need a [server installation](DEPLOYMENT.md).

The **Targets** tab can use only the contours that a job has. TotalSegmentator does not draw most of the structures that the [guidelines](guideline-targets.md) ask for. Draw the missing ones in your planning system and supply them there as an RTSTRUCT.

## Where your data is

Uploads, results, settings and logs are in one folder. The portable version uses the same folder.

| System | Folder |
| --- | --- |
| Windows | `%LOCALAPPDATA%\RTsegmentator` |
| macOS | `~/Library/Application Support/RTsegmentator` |

Images in this folder contain patient names if your files do. The app does not encrypt them, so use disk encryption such as BitLocker or FileVault. It deletes uploads and results after 30 days. Save the results that you want to keep. To change the time, set the environment variable `RETENTION_HOURS` before you start the app.

The app answers only its own window. Other users of the computer, other computers and websites in your browser cannot read your data through it.

To keep separate data, start the program with `--data` and a folder.

## Update and uninstall

To update, quit RTsegmentator and install the new version over the old one. Your data stays.

On Windows, open **Settings**, **Apps**, **Installed apps** (**Apps & features** in Windows 10), find RTsegmentator and choose **Uninstall**. The uninstaller asks whether to delete your data too. For the portable version, delete its folder.

On a Mac, move RTsegmentator from Applications to the Trash. To delete your data too, also delete `~/Library/Application Support/RTsegmentator`, `~/Library/WebKit/rtsegmentator.desktop` and `~/Library/Caches/rtsegmentator.desktop`. In Finder, choose **Go**, **Go to Folder** to reach them.

## If the app does not start

RTsegmentator shows a message with the reason and the path of its log file. The log is `logs/rtsegmentator.log` in the data folder. Logs can contain file names. Remove anything private before you add a log to a [problem report](https://github.com/kstawiski/rtsegmentator/issues).

This command checks an installed copy with synthetic images and prints what works. It opens no window.

```powershell
Start-Process -Wait "$env:LOCALAPPDATA\Programs\RTsegmentator\RTsegmentator.exe" "--self-test --data $env:TEMP\rtseg-check --report $env:TEMP\rtseg-check.json"
Get-Content $env:TEMP\rtseg-check.json
```

```bash
/Applications/RTsegmentator.app/Contents/MacOS/RTsegmentator --self-test --data /tmp/rtseg-check
```

## Check a download

`SHA256SUMS.txt` in the release lists the checksum of each file. Compare it with the result of `Get-FileHash FILE` in PowerShell or `shasum -a 256 FILE` on a Mac.

GitHub also records which source code and which workflow produced each file. With the [GitHub CLI](https://cli.github.com) you can check that record. Replace `OWNER` with the account name in the address of the [repository](https://github.com/kstawiski/rtsegmentator).

```bash
gh attestation verify RTsegmentator-<version>-macos-arm64.dmg --repo OWNER/rtsegmentator
```

## Build the app

A build needs Python 3.12, Git and, on Windows, [Inno Setup 6](https://jrsoftware.org/isinfo.php). Each app must be built on its own system.

```bash
pip install uv==0.13.6
uv venv --python 3.12 build-env
uv pip install --python build-env --no-deps --require-hashes --only-binary :all: --no-binary proxy-tools \
  -r packaging/requirements.txt
build-env/bin/python packaging/build.py    # build-env\Scripts\python on Windows
```

On a Mac, set `MACOSX_DEPLOYMENT_TARGET=14.0` first. The files appear in `dist/desktop`. `packaging/check_artifact.py` runs the installed program through its own tests and looks for processes that outlive it. To run the app from source, install `pywebview` next to the development requirements and start `python -m desktop`.

The `desktop` workflow builds and tests all files for pull requests that change the app. For a release, the `release` workflow first publishes the release and then calls the `desktop` workflow, which adds the files, their checksums and the build record. If a build fails, run the `release` workflow by hand with the same tag. It keeps the release and replaces the files.

`THIRD_PARTY_NOTICES.txt` in the app lists every included package with its licence. The build stops if a package has the GPL. `html2text`, which the Colab client normally uses, is one, so the app contains a small replacement for it.

## Signing

Without these repository secrets the builds are unsigned.

| Secret | Content |
| --- | --- |
| `WINDOWS_CERTIFICATE_PFX` | Code signing certificate with its key as a PFX file, base64 |
| `WINDOWS_CERTIFICATE_PASSWORD` | Password of the PFX file |
| `MACOS_CERTIFICATE_P12` | "Developer ID Application" certificate with its key as a P12 file, base64 |
| `MACOS_CERTIFICATE_PASSWORD` | Password of the P12 file |
| `APPLE_ID` | Apple ID for the notarization |
| `APPLE_TEAM_ID` | Team ID of the developer account |
| `APPLE_APP_PASSWORD` | App-specific password of that Apple ID |

With the macOS certificate alone the app is signed but not notarized, and macOS still warns. Signing has not been tried with real certificates yet.
