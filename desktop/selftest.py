"""Checks of the installed app, run with --self-test, --window-test and --dialog-test.

They use a synthetic study and the app's own server, dialogs and helper interpreter, so they
show what is missing from a build. They say nothing about any segmentation model.
"""
import io
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from desktop import settings
from desktop import shell as shell_module
from desktop.instance import local
from desktop.shell import print_active

SLICES = 60


def synthetic_study(folder):
    """An elliptic body with one PTV: CT series and RTSTRUCT."""
    import numpy as np
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
    from rt_utils import RTStructBuilder
    folder.mkdir(parents=True)
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    x, y = np.ogrid[-1:1:128j, -1:1:128j]
    mask = np.zeros((128, 128, SLICES), dtype=bool)
    for k in range(SLICES):
        image = np.full((128, 128), -1000, dtype=np.int16)
        image[x * x / 0.5 + y * y / 0.8 < 1] = 40
        image[(x - 0.4) ** 2 + y * y < 0.03] = 700
        image[x * x + (y - 0.5) ** 2 < 0.02] = 200  # On the patient's left.
        if 25 <= k < 35:
            mask[:, :, k] = x * x + y * y < 0.04
            image[mask[:, :, k]] = 90
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = CTImageStorage, generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        path = folder / f"IM{k + 1:04d}.dcm"
        ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study, series, frame
        ds.Modality, ds.PatientName, ds.PatientID = "CT", "SYNTHETIC^TEST", "SYNTHETIC"
        ds.StudyDate, ds.StudyTime, ds.StudyID, ds.AccessionNumber = "20000101", "120000", "SYNTHETIC", ""
        ds.PatientBirthDate, ds.PatientSex, ds.PatientAge, ds.StudyDescription = "", "", "", ""
        ds.SeriesNumber, ds.InstanceNumber, ds.SeriesDescription = 1, k + 1, "Synthetic self-test"
        ds.Rows = ds.Columns = 128
        ds.ImageOrientationPatient, ds.ImagePositionPatient = [1, 0, 0, 0, 1, 0], [-192, -192, 3 * k]
        ds.PixelSpacing, ds.SliceThickness = [3, 3], 3
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit, ds.PixelRepresentation = 15, 1
        ds.RescaleIntercept, ds.RescaleSlope, ds.PixelData = 0, 1, image.tobytes()
        ds.save_as(path, enforce_file_format=True)
    contours = RTStructBuilder.create_new(str(folder))
    contours.add_roi(mask=mask, name="PTV")
    contours.save(str(folder / "contours.dcm"))


def wait(check, seconds, what):
    deadline = time.monotonic() + seconds
    while True:
        value = check()
        if value:
            return value
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out: {what}")
        time.sleep(0.2)


class Checks:
    def __init__(self, shell, choice, folder):
        self.shell, self.choice, self.folder = shell, choice, folder
        self.results, self.facts = [], {}

    def step(self, name, function):
        started = time.monotonic()
        try:
            detail, ok = function(), True
        except Exception as exc:
            logging.exception("Check failed: %s", name)
            detail, ok = "".join(traceback.format_exception(exc))[-3000:], False
        self.results.append({"name": name, "ok": ok, "seconds": round(time.monotonic() - started, 1),
                             "detail": detail})
        print(f"{'ok  ' if ok else 'FAIL'} {name}{f': {detail}' if detail else ''}", flush=True)
        return ok

    def finish(self):
        ok = bool(self.results) and all(item["ok"] for item in self.results)
        if self.choice.report:
            self.choice.report.write_text(json.dumps(
                {"ok": ok, "frozen": settings.FROZEN, "platform": sys.platform, "checks": self.results,
                 "facts": self.facts}, indent=2), encoding="utf-8")
        return 0 if ok else 1

    # Requests ------------------------------------------------------------------------------
    def request(self, path, body=None, method=None, **headers):
        """Status and content, with the cookie and Origin of the window unless `headers` changes them."""
        guard = self.shell.guard
        fields = {"Cookie": f"{guard.cookie}={guard.session}", "Origin": guard.origin,
                  **{key.replace("_", "-"): value for key, value in headers.items()}}
        request = urllib.request.Request(guard.origin + path, data=body, method=method,
                                         headers={key: value for key, value in fields.items() if value})
        try:
            with local.open(request, timeout=600) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    def ask(self, path, body=None, method=None, **headers):
        status, content = self.request(path, body, method, **headers)
        assert status < 300, f"{path}: HTTP {status} {content[:500]!r}"
        return json.loads(content)

    def python(self, *arguments):
        run = subprocess.run([str(settings.interpreter()), *map(str, arguments)], capture_output=True, text=True,
                             encoding="utf-8", timeout=600, stdin=subprocess.DEVNULL,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        assert run.returncode == 0, f"exit {run.returncode}\n{run.stdout[-1500:]}\n{run.stderr[-3000:]}"
        return run.stdout

    # Checks --------------------------------------------------------------------------------
    def refusals(self):
        guard = self.shell.guard
        assert self.request("/api/v1/jobs")[0] == 200
        refused = {
            "no cookie": self.request("/api/v1/jobs", Cookie=""),
            "page without cookie": self.request("/", Cookie=""),
            "wrong cookie": self.request("/api/v1/jobs", Cookie=f"{guard.cookie}=x"),
            "other host name": self.request("/api/v1/jobs", Host=f"example.org:{self.shell.server.port}"),
            "other origin": self.request("/api/v1/upload-sessions", b"", Origin="http://example.org"),
            "no origin": self.request("/api/v1/upload-sessions", b"", Origin=""),
            "request of another site": self.request("/api/v1/jobs", Sec_Fetch_Site="cross-site"),
            "unknown ticket": self.request("/desktop/start?ticket=x", Cookie=""),
            "show without key": self.request("/desktop/show", b"")}
        assert {status for status, _ in refused.values()} == {403}, {key: value[0] for key, value in refused.items()}
        return f"{len(refused)} kinds of foreign request refused"

    def page(self):
        page = self.request("/")[1].decode()
        assert "/static/desktop.js" in page and "<title>RTsegmentator" in page
        for asset in re.findall(r'(?:src|href)="(/static/[^"]+)"', page):
            assert self.request(asset)[0] == 200, asset
        assert self.request("/api/docs")[0] == 200
        assert self.ask("/api/v1/health")["version"] == self.ask("/api/v1/config")["version"]

    def catalog(self):
        tasks = self.ask("/api/v1/models")["tasks"]
        assert {"total", "total_mr"} <= {task["name"] for task in tasks}
        return f"{len(tasks)} models listed"

    def assessed(self, folder):
        copied = self.shell.files.import_folder(folder, {})
        base = "/api/v1/upload-sessions/" + copied["session_id"]
        self.ask(base + "/assess", b"")
        state = wait(lambda: (lambda s: s["status"] in ("ready", "failed") and s)(self.ask(base)), 120, "assessment")
        assert state["status"] == "ready", state["error"]
        return state["result"]

    def viewer(self):
        result = self.assessed(self.folder / "study")
        assert [series["slices"] for series in result["series"]] == [SLICES], result["series"]
        from urllib.parse import quote
        base = f"/api/v1/uploads/{result['upload_id']}/series/{quote(result['series'][0]['key'], safe='')}/viewer"
        assert self.ask(base)["series"]["slices"] == SLICES
        status, image = self.request(base + "/slices/30.png")
        assert status == 200 and image.startswith(b"\x89PNG"), status
        return f"{SLICES} slices imported without an upload, slice shown ({len(image)} bytes)"

    def crop(self):
        copied = self.shell.files.import_folder(self.folder / "study", {})
        job = self.ask(f"/api/v1/upload-sessions/{copied['session_id']}/prostate-sbrt-crop", b"margin_mm=30",
                       Content_Type="application/x-www-form-urlencoded")["id"]
        state = wait(lambda: (lambda s: s["status"] in ("complete", "failed") and s)(self.ask(f"/api/v1/jobs/{job}")),
                     180, "crop")
        assert state["status"] == "complete", state.get("error")
        self.shell.choose_destination = lambda name: str(self.folder / name)
        saved = self.shell.files.save_result(f"/api/v1/jobs/{job}/result", "", {})
        with zipfile.ZipFile(self.folder / saved["name"]) as archive:
            names = archive.namelist()
        assert 20 < len(names) < SLICES, names
        return f"{saved['name']} saved with {len(names)} files"

    def compute_server(self):
        """An address without a server gets an answer, so both kinds of connection are in the build."""
        for scheme in ("http", "https"):
            body = json.dumps({"url": f"{scheme}://127.0.0.1:9", "key": "self-test"}).encode()
            status, content = self.request("/api/v1/compute/server", body, "PUT", Content_Type="application/json")
            assert status == 502 and b"does not answer" in content, (status, content[:500])
        assert not self.ask("/api/v1/compute")["server"]["connected"]
        if sys.platform != "linux":
            self.python("-c", "import truststore")  # Without it, the certificates of an IT department do not count.

    def remote_job(self):
        """A job on the compute server of packaging/stand_in_server.py, from the access key to the contours."""
        import numpy as np
        import pydicom

        def connect(key):
            body = json.dumps({"url": os.environ["RTSEG_TEST_SERVER"], "key": key}).encode()
            return self.request("/api/v1/compute/server", body, "PUT", Content_Type="application/json")
        status, content = connect("not-the-key-of-this-server")
        assert status == 400 and b"does not accept the access key" in content, (status, content[:500])
        status, content = connect(os.environ["RTSEG_TEST_KEY"])
        assert status == 200 and json.loads(content)["server"]["connected"], (status, content[:500])
        self.ask("/api/v1/compute", b'{"backend": "server"}', "PUT", Content_Type="application/json")
        copied = self.shell.files.import_folder(self.folder / "ct", {})
        job = self.ask(f"/api/v1/upload-sessions/{copied['session_id']}/jobs", b"models=total",
                       Content_Type="application/x-www-form-urlencoded")["id"]
        state = wait(lambda: (lambda s: s["status"] in ("complete", "failed") and s)(self.ask(f"/api/v1/jobs/{job}")),
                     180, "job on the compute server")
        assert state["status"] == "complete" and state["task_backends"] == {"total": "server"}, state
        self.ask("/api/v1/compute", b'{"backend": "auto"}', "PUT", Content_Type="application/json")
        self.ask("/api/v1/compute/server", method="DELETE")

        with zipfile.ZipFile(io.BytesIO(self.request(f"/api/v1/jobs/{job}/result")[1])) as archive:
            name = next(name for name in archive.namelist() if name.endswith("total_RTSTRUCT.dcm"))
            contours = pydicom.dcmread(io.BytesIO(archive.read(name)))
        images = [pydicom.dcmread(path, stop_before_pixels=True) for path in (self.folder / "ct").iterdir()]
        used = {str(item.ReferencedSOPInstanceUID) for roi in contours.ROIContourSequence for contour in roi.ContourSequence
                for item in contour.ContourImageSequence}
        assert used == {str(image.SOPInstanceUID) for image in images}, "The contours belong to other images"
        assert (contours.PatientID, contours.StudyInstanceUID) == (images[0].PatientID, images[0].StudyInstanceUID)
        centres, names = {}, {roi.ROINumber: roi.ROIName for roi in contours.StructureSetROISequence}
        for roi in contours.ROIContourSequence:
            points = np.concatenate([np.reshape(contour.ContourData, (-1, 3)).astype(float) for contour in roi.ContourSequence])
            centres[names[roi.ReferencedROINumber]] = (points.min(0) + points.max(0)) / 2
        # The shapes of synthetic_study in millimetres. Left is +x, back is +y and head is +z.
        expected = {"prostate": (-1.5, -1.5, 88.5), "kidney_left": (93.75, -1.5, 88.5), "vertebrae_L5": (-1.5, 74.7, 88.5)}
        assert centres.keys() == expected.keys(), centres
        assert all(np.abs(centres[name] - expected[name]).max() < 3 for name in expected), centres
        return f"RTSTRUCT with {len(centres)} structures in the right place"

    def scripts(self):
        """The converter and the target builder run as files in the bundled interpreter."""
        root, work = settings.APP_ROOT, self.folder
        image, mask = work / "image.nii.gz", work / "seed.nii.gz"
        self.python(root / "dicom_series_to_nifti.py", work / "ct", image)
        self.python("-c", "import sys, numpy as np, nibabel as nib\n"
                    "i = nib.load(sys.argv[1]); m = np.zeros(i.shape, np.uint8)\n"
                    "m[50:70, 50:70, 25:35] = 1; nib.save(nib.Nifti1Image(m, i.affine), sys.argv[2])", image, mask)
        (work / "masks.json").write_text(json.dumps({"seed_task": {"seed": str(mask)}}))
        (work / "spec.json").write_text(json.dumps({
            "schema": "rtsegmentator.target-spec", "schema_version": "1.0",
            "inputs": {"seed": {"source": {"kind": "model", "task": "seed_task", "roi": "seed"}, "required": True}},
            "structures": [{"name": "PTV", "role": "test", "dicom_type": "PTV",
                            "steps": [{"id": "grow", "op": "expand", "inputs": ["seed"], "margin_mm": 6}],
                            "rule_refs": [{"source_id": "test", "locator": "test"}]}]}))
        output = self.python(root / "build_targets.py", "--spec", work / "spec.json", "--dicom", work / "ct",
                             "--model-input", image, "--masks-json", work / "masks.json", "--output-dir", work / "targets")
        gate = json.loads(output.splitlines()[-1])
        assert gate["valid"] and gate["rois"] == 1, gate
        return "DICOM to NIfTI, target built and checked RTSTRUCT written"

    def bundle(self):
        """What other parts of the app expect to find in the installed files."""
        versions = json.loads(self.python("-c", "import sys, json, numpy, scipy, SimpleITK, pydicom, nibabel, rt_utils, cv2\n"
                              "print(json.dumps({'python': sys.version.split()[0], 'numpy': numpy.__version__, 'scipy': scipy.__version__,"
                              "'utf8': sys.flags.utf8_mode, 'executable': sys.executable}))"))
        assert versions["utf8"] == 1, versions
        self.facts["interpreter"] = versions
        assert "usage" in self.python("-m", "json.tool", "-h").lower()
        self.python("-c", "import importlib.metadata as m, importlib.resources as r, colab_cli.cli\n"
                    "m.version('google-colab-cli'); r.files('colab_cli').joinpath('oauth_config.json').read_text()")
        if settings.FROZEN:
            uv = subprocess.run([os.environ["RTSEG_UV"], "--version"], capture_output=True, text=True, check=True,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.facts["uv"] = uv.stdout.strip()
            private = [path for path in settings.APP_ROOT.rglob("*") if path.name in ("quotes", "tests", ".git")]
            assert not private and not list(settings.BUNDLE.glob("html2text*")), private
            assert (settings.BUNDLE / "THIRD_PARTY_NOTICES.txt").stat().st_size > 10_000
        return ", ".join(f"{key} {value}" for key, value in versions.items() if key != "executable")

    # The window ----------------------------------------------------------------------------
    def js(self, expression):
        return self.shell.window.evaluate_js(expression)

    def shown(self, expression, seconds=60):
        return wait(lambda: self.js(f"Boolean({expression})"), seconds, expression)

    def screenshot(self, name):
        if not self.choice.screenshots:
            return
        self.choice.screenshots.mkdir(parents=True, exist_ok=True)
        path = self.choice.screenshots / f"{name}.png"
        time.sleep(1)
        if sys.platform == "darwin":
            subprocess.run(["/usr/sbin/screencapture", "-x", str(path)], check=True, timeout=60)
        else:
            from PIL import ImageGrab
            ImageGrab.grab().save(path)

    def window_import(self):
        self.shell.choose_folder = lambda: str(self.folder / "study")
        self.shown("document.querySelector('#catalogStatus') && document.querySelector('#version').textContent")
        self.screenshot("1-start")
        self.js("document.getElementById('chooseFolder').click()")
        self.shown("!document.getElementById('seriesStep').hidden", 120)
        self.shown("[...document.querySelectorAll('#seriesViewer canvas, #seriesViewer img')].some(i => i.width > 50)")
        self.screenshot("2-series")
        return self.js("document.getElementById('assessment').textContent")

    def window_crop(self):
        # A study from an earlier version may already have results.
        self.js("window.oldResults = [...document.querySelectorAll('#jobs a[href$=\"/result\"]')].map(a => a.href); location.hash = '#tools'")
        self.js("document.getElementById('chooseCropFolder').click()")
        self.shown("document.getElementById('cropSelection').textContent.includes('file')"
                   " && !document.getElementById('chooseCropFolder').disabled", 120)
        self.js("document.getElementById('cropMargin').value = '3'; document.getElementById('cropForm').requestSubmit()")
        done = "[...document.querySelectorAll('#jobs a[href$=\"/result\"]')].find(a => !a.hidden && !oldResults.includes(a.href))"
        self.js("location.hash = '#jobs'")
        self.shown(done, 180)
        self.screenshot("3-jobs")
        self.shell.choose_destination = lambda name: str(self.folder / ("page-" + name))
        self.js(f"{done}.click()")
        return wait(lambda: [path.name for path in self.folder.glob("page-*.zip")], 60, "saved result")[0]

    def window_links(self):
        opened = []
        self.shell.open_browser = opened.append
        self.js("window.open('https://example.org/a?b=1')")
        self.js("{const a = document.createElement('a'); a.href = 'https://example.org/link'; a.target = '_blank';"
                "document.body.append(a); a.click(); a.remove();}")
        wait(lambda: len(opened) == 2, 20, "links for the web browser")
        assert sorted(opened) == ["https://example.org/a?b=1", "https://example.org/link"], opened
        self.shell.choose_destination = lambda name: str(self.folder / name)
        self.js("{const a = document.createElement('a'), u = URL.createObjectURL(new Blob(['# ok']));"
                "a.href = u; a.download = 'page-report.md'; a.click(); URL.revokeObjectURL(u);}")
        wait(lambda: (self.folder / "page-report.md").is_file(), 20, "saved text")
        assert (self.folder / "page-report.md").read_text() == "# ok"

    def second_window(self):
        import webview
        self.js("{const a = document.createElement('a'); a.href = '/api/docs'; a.target = '_blank';"
                "document.body.append(a); a.click(); a.remove();}")
        child = wait(lambda: webview.windows[1:], 30, "second window")[0]
        wait(lambda: child.evaluate_js("document.title.includes('Swagger')"), 60, "own page in the second window")
        rendered = child.evaluate_js("Boolean(document.querySelector('.swagger-ui .info'))")
        self.screenshot("4-second-window")
        self.js("window.signedIn = null; fetch('/api/v1/jobs').then(r => { window.signedIn = r.status; })")
        assert wait(lambda: self.js("window.signedIn"), 20, "request after the second window") == 200
        child.destroy()
        wait(lambda: len(webview.windows) == 1, 20, "closed second window")
        return "documentation rendered" if rendered else "title only"

    def second_start(self):
        calls, show = [], self.shell.show
        self.shell.guard.on_show = lambda: (calls.append(1), show())
        self.shell.window.minimize()
        time.sleep(1)
        command = [settings.PROGRAM] if settings.FROZEN else [sys.executable, "-m", "desktop"]
        run = subprocess.run([*command, "--data", str(self.shell.root)], timeout=120,
                             cwd=None if settings.FROZEN else settings.APP_ROOT)
        assert run.returncode == 0 and calls == [1], (run.returncode, calls)
        wait(lambda: not self.shell.minimized, 20, "restored window")
        self.screenshot("5-second-start")

    def web_view(self):
        self.facts["web_view"] = self.js("""({agent: navigator.userAgent, secure: isSecureContext,
          clipboard: Boolean(navigator.clipboard), dropFolders: 'webkitGetAsEntry' in DataTransferItem.prototype,
          folderInput: 'webkitdirectory' in HTMLInputElement.prototype, dialog: 'showModal' in HTMLDialogElement.prototype,
          print: typeof window.print, language: navigator.language, scale: devicePixelRatio,
          size: [innerWidth, innerHeight]})""")
        errors = self.shell.files.page["errors"]
        assert not errors, errors
        return self.facts["web_view"]["agent"]

    def dialog(self):
        """Open a real dialog from the page, answer it with the keyboard and check the effect."""
        kind = self.choice.dialog_test
        self.shown("document.querySelector('#version').textContent")
        if kind == "files":  # A web page may open this dialog only after a key press or a click.
            answer, enter = str(self.folder / "study.zip"), 2 if sys.platform == "darwin" else 1
            self.js("document.getElementById('chooseFiles').focus()")
            type_keys("", 1)
        elif kind == "print":
            answer, enter = None, 0
            threading.Thread(target=print_active, daemon=True).start()
        elif kind == "folder":
            answer, enter = str(self.folder / "study"), 2 if sys.platform == "darwin" else 1
            self.js("document.getElementById('chooseFolder').click()")
        elif kind == "save":
            saved = settings.Path.home() / "Downloads/rtsegmentator-dialog-test.zip"
            saved.unlink(missing_ok=True)
            answer, enter = "", 1
            self.js("{const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob(['ok']));"
                    f"a.download = '{saved.name}'; a.click();}}")
        else:
            answer, enter = "", 1
            self.shell.busy = lambda: "A job is still running."
            self.close_by_hand()
        time.sleep(5)
        self.screenshot("dialog-" + kind)
        type_keys(answer, enter)
        if kind == "print":
            assert wait(lambda: self.js("1 + 1"), 30, "the page after printing") == 2
        elif kind in ("folder", "files"):
            done = "!document.getElementById('seriesStep').hidden"
            try:
                self.shown(done, 15)
            except AssertionError:  # The dialog may only have gone to the folder.
                self.screenshot(f"dialog-{kind}-open")
                type_keys("", 1)
                self.shown(done)
            return self.js("document.getElementById('assessment').textContent")
        elif kind == "save":
            wait(saved.is_file, 30, f"the saved file in {saved.parent}: {[path.name for path in saved.parent.iterdir()]}")
            assert saved.read_text() == "ok"
            saved.unlink()
        else:
            wait(lambda: self.shell.leaving, 30, "the answer")

    def browser(self):
        """Without a web view the page opens in the web browser, next to a message that ends the app."""
        wait(lambda: self.shell.in_browser, 60, "the web browser")
        guard = self.shell.guard
        portal, asked = guard.app, []

        async def watched(scope, receive, send):
            asked.append(scope["path"])
            await portal(scope, receive, send)
        guard.app = watched
        # The scripts of the page ask for this list, so the page runs in the browser with its cookie.
        wait(lambda: "/api/v1/jobs" in asked, 60, "the page in the web browser")
        time.sleep(5)
        self.screenshot("dialog-" + self.choice.dialog_test)
        # The web browser may be in front with a page of its own, so answer the message directly.
        if sys.platform == "darwin":
            import AppKit
            from PyObjCTools import AppHelper
            return AppHelper.callAfter(AppKit.NSApplication.sharedApplication().stopModalWithCode_, AppKit.NSAlertFirstButtonReturn)
        import ctypes
        from desktop import notice
        for message in wait(notice.boxes, 30, "the message next to the web browser"):
            ctypes.windll.user32.PostMessageW(message, 0x10, 0, 0)  # WM_CLOSE

    def close_by_hand(self):
        native = self.shell.window.native
        if sys.platform == "darwin":
            from PyObjCTools import AppHelper
            AppHelper.callAfter(native.performClose_, None)
        else:
            self.shell.window.destroy()


def type_keys(text, enter):
    """Type into the dialog in front, as a person would. Without a text, None cancels the dialog."""
    if sys.platform == "win32":
        # From another process, because this one may be busy with the dialog.
        keys = "{ESC}" if text is None else re.sub(r"([+^%~(){}\[\]])", r"{\1}", text) + "{ENTER}" * enter
        command = ["powershell", "-NoProfile", "-Command", "Add-Type -AssemblyName System.Windows.Forms;"
                   "[System.Windows.Forms.SendKeys]::SendWait($env:RTSEG_KEYS)"]
        run = subprocess.run(command, env={**os.environ, "RTSEG_KEYS": keys}, capture_output=True, text=True, timeout=60,
                             creationflags=subprocess.CREATE_NO_WINDOW)
        assert not run.stderr, run.stderr
        return
    lines = ['tell application "System Events"']
    if text:
        lines += ['keystroke "/"', "delay 2", f"keystroke {json.dumps(text[1:])}", "delay 2"]
    lines += (["key code 53"] if text is None else ["keystroke return", "delay 2"] * enter) + ["end tell"]
    run = subprocess.run(["/usr/bin/osascript", *[part for line in lines for part in ("-e", line)]], capture_output=True,
                         text=True, timeout=60)
    assert not run.stderr, run.stderr  # An answer that ends the app also ends this process.


def run(shell, choice):
    with tempfile.TemporaryDirectory(prefix="rtsegmentator-test-", ignore_cleanup_errors=True) as temporary:
        folder = Path(temporary).resolve()
        checks = Checks(shell, choice, folder)
        if choice.self_test:
            shell.start_portal()
        synthetic_study(folder / "study")
        (folder / "ct").mkdir()
        for path in (folder / "study").glob("IM*.dcm"):
            (folder / "ct" / path.name).write_bytes(path.read_bytes())
        if choice.self_test:
            remote = ("remote_job",) if "RTSEG_TEST_SERVER" in os.environ else ()
            for name in ("refusals", "page", "catalog", "viewer", "crop", "compute_server", *remote, "scripts", "bundle"):
                checks.step(name, getattr(checks, name))
            return checks.finish()

        with zipfile.ZipFile(folder / "study.zip", "w") as archive:
            for path in (folder / "ct").iterdir():
                archive.write(path, path.name)
        if choice.dialog_test in ("browser", "stalled"):  # No web view, or one that never shows the page.
            if choice.dialog_test == "browser":
                shell_module.has_web_view = lambda: False
            shell_module.READY_SECONDS = 0
            thread = threading.Thread(target=checks.step, args=("dialog", checks.browser))
            thread.start()
            code = shell.run_window()
            thread.join()
            return code or checks.finish()

        def after(_):
            if choice.dialog_test:
                if not checks.step("dialog", checks.dialog):  # A dialog that is still open would keep the app alive.
                    checks.finish()
                    shell.finish()
                    os._exit(1)
                return shell.close()
            for name in ("window_import", "window_crop", "window_links", "second_window", "second_start", "web_view"):
                checks.step(name, getattr(checks, name))
            shell.close()

        code = shell.run_window(after)
        checks.step("closed", lambda: None if not shell.in_browser and not code else 1 / 0)
        return checks.finish()
