"""The download command against a local HTTP server, and the catalog against the readiness check."""
import hashlib
import io
import json
import os
import pickle
import re
import subprocess
import sys
import tarfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import model_download as md  # noqa: E402

LICENCE = {"name": "CC BY 4.0", "url": "https://example.org/by", "terms": "open"}
CATALOG = json.loads((ROOT / "catalog/downloads.json").read_text(encoding="utf-8"))
CHECKPOINT = bytes(range(256)) * 4000


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def make_zip(members):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return out.getvalue()


def make_tar(members, links=()):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        for name, goal in links:
            info = tarfile.TarInfo(name)
            info.type, info.linkname = tarfile.SYMTYPE, goal
            archive.addfile(info)
    return out.getvalue()


class Site:
    """A web server with files, a log of requests and a few bad habits."""

    def __init__(self):
        self.files, self.log, self.stop_after, self.answers = {}, [], {}, {}
        site = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                asked = self.headers.get("Range")
                site.log.append((self.path, asked, self.headers.get("Authorization")))
                if site.answers.get(self.path):
                    status, kind, body = site.answers[self.path].pop(0)
                    self.send_response(status)
                    self.send_header("Content-Type", kind)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                data = site.files.get(self.path)
                if data is None:
                    self.send_error(404)
                    return
                start, stop = 0, len(data)
                if asked:
                    first, last = re.fullmatch(r"bytes=(\d+)-(\d*)", asked).groups()
                    start, stop = int(first), int(last) + 1 if last else len(data)
                self.send_response(206 if asked else 200)
                if asked:
                    self.send_header("Content-Range", f"bytes {start}-{stop - 1}/{len(data)}")
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(stop - start))
                self.end_headers()
                cut = site.stop_after.pop(self.path, None)
                self.wfile.write(data[start:stop] if cut is None else data[start:start + cut])

            def log_message(self, *arguments):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.address = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def part(self, address, data, **extra):
        self.files[address] = data
        return {"url": self.address + address, "bytes": len(data), "sha256": sha256(data), **extra}


@pytest.fixture
def site(monkeypatch, tmp_path):
    server = Site()
    monkeypatch.setattr(md, "MODEL_ROOT", tmp_path / "models")
    monkeypatch.setattr(md, "PAUSE", 0)
    monkeypatch.setattr(md, "readiness", lambda tasks, catalog: None)
    yield server
    server.server.shutdown()
    server.server.server_close()


def catalog(models, **files):
    entries = {name: {"title": name, "licence": LICENCE, "version": "1", **entry} for name, entry in files.items()}
    return {"files": entries, "models": {task: {"files": names} for task, names in models.items()}, "runtimes": {}}


def get(book, *tasks, accept=True):
    return md.command_get(list(tasks), False, accept, book)


def archive_book(site, data, **part):
    place = part.pop("place", {"model": "weights/a"})
    return catalog({"a": ["a"]}, a={"parts": [site.part("/a.zip", data, unpack="zip", place=place, unpacked=1, **part)],
                                     "targets": ["weights/a"]})


def test_a_stopped_download_continues_and_the_archive_is_placed(site):
    data = make_zip({"model/plans.json": b"{}", "model/fold_0/x.pth": CHECKPOINT, "notes/readme.txt": b"no runner needs this"})
    site.stop_after["/a.zip"] = 500_000
    assert get(archive_book(site, data), "a") == 0
    assert (md.MODEL_ROOT / "weights/a/fold_0/x.pth").read_bytes() == CHECKPOINT
    assert sorted(path.name for path in (md.MODEL_ROOT / "weights/a").iterdir()) == ["fold_0", "plans.json"]
    assert [asked for _, asked, _ in site.log] == [None, "bytes=500000-"]
    assert not (md.MODEL_ROOT / "downloads/.partial/a").exists()


def test_a_second_run_continues_the_kept_part(site, monkeypatch):
    data = make_zip({"model/x.pth": CHECKPOINT})
    book = archive_book(site, data)
    monkeypatch.setattr(md, "TRIES", 1)
    site.stop_after["/a.zip"] = 300_000
    assert get(book, "a") == 1
    assert not (md.MODEL_ROOT / "weights/a").exists()
    assert get(book, "a") == 0
    assert site.log[-1][1] == "bytes=300000-"
    assert get(book, "a") == 0 and len(site.log) == 2  # Installed files are not asked for again.


def test_a_wrong_checksum_leaves_nothing(site, capsys):
    book = archive_book(site, make_zip({"model/x.pth": CHECKPOINT}))
    book["files"]["a"]["parts"][0]["sha256"] = "0" * 64
    assert get(book, "a") == 1
    assert "wrong checksum" in capsys.readouterr().err
    assert not [path for path in md.MODEL_ROOT.rglob("*") if path.is_file() and path.name != "lock"]


def test_an_archive_that_changes_with_every_download_is_verified_by_its_files(site):
    data = make_zip({"/": b"", "model/x.pth": CHECKPOINT})
    book = archive_book(site, data, contents={"weights/a/x.pth": sha256(CHECKPOINT)})
    del book["files"]["a"]["parts"][0]["sha256"]
    assert get(book, "a") == 0
    book = archive_book(site, data, contents={"weights/b/x.pth": "0" * 64}, place={"model": "weights/b"})
    book["files"]["a"]["targets"] = ["weights/b"]
    assert get(book, "a") == 1
    assert not (md.MODEL_ROOT / "weights/b").exists()


def test_a_source_archive_is_verified_by_its_files_and_loses_its_top_folder(site):
    members = {"program-abc/run.py": b"pass", "program-abc/lib/x.py": b"x = 1"}
    tree = sha256("".join(f"{sha256(members['program-abc/' + name])}  {name}\n" for name in ("lib/x.py", "run.py")).encode())
    part = site.part("/tar.gz/abc", make_tar(members, links=[("program-abc/link.py", "run.py")]), unpack="tar", place={"": "sources/p"},
                     tree_sha256=tree, unpacked=9)
    del part["sha256"]
    part["bytes"] += 1  # GitHub may compress the archive again.
    book = catalog({"a": ["a"]}, a={"parts": [part], "targets": ["sources/p"], "write": {"sources/p/RTSEG_MANIFEST.json": {"commit": "abc"}}})
    assert get(book, "a") == 0
    assert (md.MODEL_ROOT / "sources/p/link.py").read_bytes() == b"pass"
    assert json.loads((md.MODEL_ROOT / "sources/p/RTSEG_MANIFEST.json").read_text()) == {"commit": "abc"}


def test_no_space_stops_before_the_download(site, monkeypatch, capsys):
    book = archive_book(site, make_zip({"model/x.pth": CHECKPOINT}))
    monkeypatch.setattr(md.shutil, "disk_usage", lambda path: SimpleNamespace(free=1000))
    assert get(book, "a") == 1
    assert "not enough free space" in capsys.readouterr().err
    assert not site.log and not md.MODEL_ROOT.exists()


@pytest.mark.parametrize("name", ["model/../../../evil.txt", "/model/evil.txt", "model\\..\\evil.txt"])
def test_a_hostile_zip_writes_nothing(site, tmp_path, name, capsys):
    data = make_zip({"model/x.pth": b"x", name: b"evil"})
    assert get(archive_book(site, data), "a") == 1
    assert "unsafe path" in capsys.readouterr().err
    assert not (md.MODEL_ROOT / "weights").exists() and not list(tmp_path.rglob("evil*"))


@pytest.mark.parametrize("goal", ["/etc/passwd", "../../../outside", "../b/x"])
def test_a_link_out_of_the_target_is_refused(site, goal, capsys):
    data = make_tar({"model/x.pth": b"x"}, links=[("model/link", goal)])
    part = site.part("/a.tar.gz", data, unpack="tar", place={"model": "weights/a"}, unpacked=1)
    assert get(catalog({"a": ["a"]}, a={"parts": [part], "targets": ["weights/a"]}), "a") == 1
    assert "link to a place outside" in capsys.readouterr().err
    assert not (md.MODEL_ROOT / "weights").exists()


def test_plans_come_from_the_checkpoint_and_foreign_code_is_refused(site, capsys):
    class Evil:
        def __reduce__(self):
            return os.system, ("true",)

    for good, content in ((True, {"plans": {"stages": 1}}), (False, {"plans": Evil()})):
        name = "good" if good else "evil"
        part = site.part(f"/{name}.pkl", pickle.dumps(content), path=f"weights/{name}/fold_0/m.model.pkl")
        book = catalog({"a": ["a"]}, a={"parts": [part], "targets": [f"weights/{name}"],
                                        "plans": {f"weights/{name}/plans.pkl": f"weights/{name}/fold_0/m.model.pkl"}})
        assert get(book, "a") == (0 if good else 1)
    assert pickle.loads((md.MODEL_ROOT / "weights/good/plans.pkl").read_bytes()) == {"stages": 1}
    assert not (md.MODEL_ROOT / "weights/evil").exists()
    assert "not allowed" in capsys.readouterr().err


def test_the_licence_must_be_accepted(site, capsys):
    book = archive_book(site, make_zip({"model/x.pth": b"x"}))
    book["files"]["a"]["licence"] = {"name": "CC BY-NC 4.0", "url": "https://example.org/nc", "terms": "noncommercial"}
    assert get(book, "a", accept=False) == 2
    shown = capsys.readouterr().out
    assert "NON-COMMERCIAL USE ONLY" in shown and "https://example.org/nc" in shown and "--accept-licences" in shown
    assert not site.log and not md.MODEL_ROOT.exists()


def test_two_tasks_share_one_archive(site):
    book = archive_book(site, make_zip({"model/x.pth": CHECKPOINT}))
    book["models"]["b"] = {"files": ["a"]}
    assert get(book, "a", "b") == 0
    assert len(site.log) == 1


def test_one_failed_archive_does_not_stop_the_others(site, capsys):
    book = archive_book(site, make_zip({"model/x.pth": b"x"}))
    book["files"]["b"] = {**book["files"]["a"], "parts": [site.part("/b.pth", b"b", path="weights/b/b.pth")], "targets": ["weights/b"]}
    book["models"] = {"a": {"files": ["a"]}, "b": {"files": ["b"]}, "c": {"unavailable": "The page is gone."}}
    del site.files["/a.zip"]
    assert get(book, "a", "b", "c") == 1
    shown = capsys.readouterr()
    assert "HTTP 404" in shown.err and "The page is gone." in shown.out
    assert (md.MODEL_ROOT / "weights/b/b.pth").read_bytes() == b"b" and not (md.MODEL_ROOT / "weights/a").exists()


def test_a_quota_page_is_not_taken_for_the_file(site, capsys):
    book = archive_book(site, make_zip({"model/x.pth": b"x"}))
    site.answers["/a.zip"] = [(200, "text/html; charset=utf-8", b"<html>quota</html>")]
    assert get(book, "a") == 1
    assert "sent a web page" in capsys.readouterr().err


def test_the_token_goes_only_to_its_host_and_is_never_shown(site, monkeypatch, capsys):
    book = archive_book(site, make_zip({"model/x.pth": b"x"}))
    book["files"]["a"].update(token="HF_TOKEN", account="https://example.org/account")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert get(book, "a") == 1
    assert "https://example.org/account" in capsys.readouterr().err and not site.log
    monkeypatch.setenv("HF_TOKEN", "secret-value")
    assert get(book, "a") == 0
    assert site.log[-1][2] is None  # The local server is not huggingface.co.
    monkeypatch.setattr(md, "MODEL_ROOT", md.MODEL_ROOT / "again")
    monkeypatch.setitem(md.TOKENS, "127.0.0.1", "HF_TOKEN")
    assert get(book, "a") == 0
    assert site.log[-1][2] == "Bearer secret-value"
    shown = capsys.readouterr()
    assert "secret-value" not in shown.out + shown.err


def test_check_reports_only_clear_answers(site, tmp_path, capsys):
    parts = [site.part(f"/{name}", b"data", path=f"weights/{name}") for name in ("fine", "gone", "blocked", "page", "other")]
    book = catalog({"a": ["a"]}, a={"parts": parts, "targets": []})
    del site.files["/gone"]
    site.files["/other"] = b"longer data"
    site.answers.update({"/blocked": [(403, "text/plain", b"")], "/page": [(200, "text/html", b"<html>")]})
    report = tmp_path / "report.md"
    assert md.command_check([], str(report), book) == 1
    assert "5 addresses asked, 1 answer, 2 are gone or changed, 2 gave no clear answer" in capsys.readouterr().out
    text = report.read_text()
    assert "/gone (HTTP 404)" in text and "/other (11 bytes" in text
    report.unlink()
    del parts[1], parts[-1]
    site.answers["/blocked"] = [(403, "text/plain", b"")]
    assert md.command_check([], str(report), book) == 0 and not report.exists()


# ---------------------------------------------------------------- catalog/downloads.json

def test_every_catalog_model_has_an_entry(portal):
    assert set(CATALOG["models"]) == set(portal.EXTERNAL_TASKS) | set(portal.INFORMATIONAL_MODELS)
    for task, model in CATALOG["models"].items():
        assert model.get("unavailable") or model["files"] or model["note"], task
        assert set(model.get("files", ())) <= set(CATALOG["files"]), task
        assert set(model.get("runtimes", ())) <= set(CATALOG["runtimes"]), task
    assert {name for model in CATALOG["models"].values() for name in model.get("files", ())} == set(CATALOG["files"])


def test_every_file_is_pinned_and_has_a_safe_place():
    targets = [target for entry in CATALOG["files"].values() for target in entry["targets"]]
    assert len(targets) == len(set(targets))
    for name, entry in CATALOG["files"].items():
        assert entry["licence"]["name"] and entry["licence"]["url"].startswith("https://") and entry["version"], name
        assert entry["licence"]["terms"] in ("open", *md.TERMS), name
        for part in md.every_file(entry):
            assert part["url"].startswith("https://") and part["bytes"] > 0, name
            assert any(re.fullmatch(pattern, part.get(kind, "")) for kind, pattern in
                       (("sha256", "[0-9a-f]{64}"), ("tree_sha256", "[0-9a-f]{64}"), ("md5", "[0-9a-f]{32}"))) or part.get("contents"), part["url"]
        places = [path for part in entry["parts"] for path in (*part.get("place", {}).values(), part.get("path")) if path]
        for path in [*entry["targets"], *places, *entry.get("write", ()), *entry.get("plans", ()), *entry.get("patches", ())]:
            assert md.safe_name(path) == path and path.split("/")[0] in ("weights", "sources", "results", "testdata", "runtime-homes"), path
        for path in places:
            assert any(path == target or path.startswith(target + "/") or target.startswith(path + "/") for target in entry["targets"]), path
        assert all((ROOT / patch).is_file() for patch in entry.get("patches", {}).values()), name


def test_the_targets_cover_what_the_readiness_check_requires():
    import model_preflight
    for task, required in model_preflight.REQUIREMENTS.items():
        model = CATALOG["models"][task]
        if "unavailable" in model:
            continue
        covered = [target for name in model["files"] for target in CATALOG["files"][name]["targets"]] + model.get("runtimes", [])
        for path in required:
            if path.startswith(("@", "validation/", "orientation-validation/")):
                continue
            assert any(path == target or path.startswith(target + "/") or target.startswith(path + "/") for target in covered), (task, path)


def test_the_readiness_check_names_every_sct_model():
    import model_preflight
    for task in model_preflight.SCT_TASKS:
        targets = {f"{target}/source.json" for name in CATALOG["models"][task]["files"] for target in CATALOG["files"][name]["targets"]}
        models = {path for path in model_preflight.REQUIREMENTS[task] if "/deepseg_models/" in path}
        assert models and targets <= models, task


def test_the_page_is_current():
    done = subprocess.run([sys.executable, str(ROOT / "scripts/build_download_docs.py"), "--check"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_no_acceptance_record_is_ever_a_target():
    paths = [path for entry in CATALOG["files"].values() for path in (*entry["targets"], *entry.get("write", ()))]
    assert not [path for path in paths if "validation/" in path]


def test_a_chain_of_links_cannot_leave_the_folder(tmp_path):
    archive = tmp_path / "a.tar"
    with tarfile.open(archive, "w") as target:
        for name, goal in (("p/a/b/up1", ".."), ("p/a/b/up2", "up1/.."), ("p/a/b/up3", "up2/.."), ("p/a/b/up4", "up3/.."), ("p/a/b/up5", "up4/..")):
            link = tarfile.TarInfo(name)
            link.type, link.linkname = tarfile.SYMTYPE, goal
            target.addfile(link)
        target.addfile(tarfile.TarInfo("p/a/b/up5/escaped.txt"), io.BytesIO())
    staged = tmp_path / "work/staged"
    with pytest.raises(md.DownloadError, match="outside"):
        md.unpack_tar(archive, staged, {"p": "weights/p"}, strip=False)
    assert not list(tmp_path.rglob("escaped.txt"))


def test_a_damaged_archive_is_downloaded_again(site):
    data = make_zip({"model/plans.json": b"{}"})
    book = archive_book(site, data)
    part = book["files"]["a"]["parts"][0]
    del part["sha256"]
    part["contents"] = {"weights/a/plans.json": sha256(b"{}")}
    site.files["/a.zip"] = b"x" * len(data)
    assert get(book, "a") == 1
    site.files["/a.zip"] = data
    assert get(book, "a") == 0 and (md.MODEL_ROOT / "weights/a/plans.json").read_bytes() == b"{}"


@pytest.mark.parametrize("report, said", [
    ({"ready": True, "missing": [], "orientation_ready": True}, "ready."),
    ({"ready": True, "missing": [], "orientation_ready": False}, "a valid record of the test"),
    ({"ready": True, "missing": [], "orientation_ready": True, "acceptance_ready": False}, "a valid record of the test"),
    ({"ready": False, "missing": ["weights/x"], "orientation_ready": True}, "weights/x")])
def test_a_model_is_ready_only_when_the_portal_offers_it(monkeypatch, capsys, report, said):
    import model_preflight
    monkeypatch.setattr(model_preflight, "REQUIREMENTS", {"a": []})
    monkeypatch.setattr(model_preflight, "audit", lambda tasks: {"a": report})
    md.readiness(["a"], {"models": {"a": {}}, "runtimes": {}})
    assert said in capsys.readouterr().out


def test_the_report_model_needs_no_test_of_the_orientation(monkeypatch, capsys):
    import model_preflight
    task = "nv_reason_ct_report"
    monkeypatch.setattr(model_preflight, "audit", lambda tasks: {task: {
        "ready": True, "missing": [], "orientation_ready": False, "acceptance_ready": True}})
    md.readiness([task], {"models": {task: {}}, "runtimes": {}})
    assert f"{task}: ready." in capsys.readouterr().out
