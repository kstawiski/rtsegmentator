"""Root-confined transfers. Publish a verified download with a no-clobber link."""
from contextlib import contextmanager
import os
import stat
from pathlib import Path
from tempfile import TemporaryDirectory

import rtseg_client as portal
from .catalog import Refusal
from .results import encode


DENIED = "Path is not allowed."


class Files:
    def __init__(self, roots):
        self.roots = [Path(r).resolve(strict=True) for r in roots.split(os.pathsep) if r]
        if any(not r.is_dir() for r in self.roots):
            raise ValueError

    def resolve(self, path):
        path = Path(path)
        if not path.is_absolute() or ".." in path.parts or "\x00" in str(path):
            raise Refusal(DENIED)
        try:
            resolved = path.resolve(strict=True)
        except (OSError, RuntimeError, ValueError):
            raise Refusal(DENIED) from None
        if not any(resolved.is_relative_to(root) for root in self.roots):
            raise Refusal(DENIED)
        return resolved

    def file(self, path):
        resolved = self.resolve(path)
        if not resolved.is_file() or any(p.name.lower().endswith(".age") for p in (Path(path), resolved)):
            raise Refusal(DENIED)
        return resolved

    @contextmanager
    def pinned(self, resolved, *, directory=False):
        """Keep the checked inode across portal requests on Linux."""
        proc = Path("/proc/self/fd")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open(resolved, flags | (getattr(os, "O_DIRECTORY", 0) if directory else 0))
        except OSError:
            raise Refusal(DENIED) from None
        try:
            check = stat.S_ISDIR if directory else stat.S_ISREG
            handle = proc / str(fd) if proc.is_dir() else resolved
            if not check(os.fstat(fd).st_mode) or self.resolve(handle) != resolved:
                raise Refusal(DENIED)
            yield handle
        finally:
            os.close(fd)

    @contextmanager
    def open_upload(self, path):
        # Recheck each member when the client opens it, even after a long upload.
        with self.pinned(self.file(path)) as source, source.open("rb") as stream:
            yield stream

    def submit(self, client, limit, path, models):
        directory = self.resolve(path)
        with self.pinned(directory, directory=True) as folder:
            files = [self.file(p) for p in portal.collect_files([folder])]
        if not files:
            raise Refusal(DENIED)
        catalog = client.models()
        if set(models) - {item["name"] for item in catalog if item.get("enabled", True)}:
            raise Refusal("Unknown or unavailable model.")
        modalities = portal.model_modalities(catalog, models)
        upload = client.assess(client.upload_files(files, open_file=self.open_upload))
        series = portal.select_series(upload["series"], modalities=modalities)
        if not series:
            raise Refusal("No available series were found.")
        # The portal creates one 45-character job ID per selected series.
        # Check before submission because replaying it would create new jobs.
        if len(encode(dict(job_ids=["0" * 45] * len(series)))) > limit:
            raise Refusal("Raise the result limit before submitting.")
        batch = client.submit(upload["upload_id"], [s["key"] for s in series], models)
        return dict(job_ids=[portal.checked_job_id(j["id"]) for j in batch["jobs"]])

    def download(self, client, path, job_id, build_id):
        requested = Path(path)
        if ("\x00" in path or requested.name in ("", "..")
                or requested.name.lower().endswith(".age")):
            raise Refusal(DENIED)
        parent = self.resolve(requested.parent)
        destination = parent / requested.name
        if os.path.lexists(destination):
            raise Refusal("The destination already exists.")
        with self.pinned(parent, directory=True) as folder, TemporaryDirectory(dir=folder) as work:
            staged = Path(work) / "verified.zip"
            manifest = client.download_targets(job_id, build_id, staged, review=True)
            if self.resolve(folder) != parent or self.resolve(parent) != parent:
                raise Refusal(DENIED)
            linked = folder / requested.name
            os.link(staged, linked)
            try:
                if self.resolve(folder) != parent or not destination.samefile(staged):
                    raise Refusal(DENIED)
            except (OSError, Refusal):
                if linked.exists() and linked.samefile(staged):
                    linked.unlink()
                raise Refusal(DENIED) from None
        return verification(destination, manifest)


def verification(path, manifest):
    return dict(path=str(path), verified=True, **{key: manifest[key] for key in
                ("job_id", "build_id", "counts", "evidence_verification", "currency", "warnings")
                if key in manifest})
