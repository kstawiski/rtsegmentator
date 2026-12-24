"""Download the files of catalog models, verify them and put them where the runners look for them.

    python model_download.py list                           # every model: size, licence, state
    python model_download.py get lungmask_r231              # show the licence and the size
    python model_download.py get lungmask_r231 --accept-licences
    python model_download.py get --all --accept-licences
    python model_download.py check                          # ask every address, download nothing

The addresses, sizes and checksums are in catalog/downloads.json. The files go to RTSEG_MODEL_ROOT.
"""

from __future__ import annotations

import argparse
import errno
import fnmatch
import hashlib
import http.client
import json
import os
import pickle
import shutil
import socket
import stat
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

try:
    import fcntl
except ImportError:  # Windows has no such lock.
    fcntl = None

APP_ROOT = Path(__file__).resolve().parent
CATALOG = APP_ROOT / "catalog/downloads.json"
MODEL_ROOT = Path(os.environ.get("RTSEG_MODEL_ROOT", "/models"))
AGENT = "model-download/1.0"
TOKENS = {"huggingface.co": "HF_TOKEN"}  # A token goes only to its own host, never to a redirect.
TERMS = {"noncommercial": "NON-COMMERCIAL USE ONLY", "research": "RESEARCH USE ONLY",
         "unstated": "THE PUBLISHER STATES NO LICENCE"}
BLOCK = 1 << 20
TRIES = 5
PAUSE = 5  # seconds before the next try; it grows with every try
RESERVE = 500_000_000  # free space that stays after a download


class DownloadError(Exception):
    pass


def load_catalog() -> dict:
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def size(number: float) -> str:
    for unit in ("B", "kB", "MB", "GB"):
        if number < 1000 or unit == "GB":
            return f"{number:.0f} {unit}" if unit in ("B", "kB") else f"{number:.1f} {unit}"
        number /= 1000


# ---------------------------------------------------------------- one file

def open_url(url: str, start: int = 0, stop: int | None = None, timeout: int = 60):
    request = urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept-Encoding": "identity"})
    if start or stop is not None:
        request.add_header("Range", f"bytes={start}-{'' if stop is None else stop}")
    token = os.environ.get(TOKENS.get(urlsplit(url).hostname, ""), "")
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return urllib.request.urlopen(request, timeout=timeout)


def is_web_page(reply, url: str) -> bool:
    """A quota or login page arrives with status 200 in place of the file."""
    return reply.headers.get_content_type() == "text/html" and not url.endswith((".html", ".htm"))


def fetch(part: dict, path: Path) -> None:
    """Download one file and continue a stopped download. The checksum is computed while the bytes arrive."""
    url, expected = part["url"], part.get("bytes")
    kind = next((name for name in ("sha256", "md5") if name in part), "sha256")
    digest, have = hashlib.new(kind), 0
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("rb") as stream:
            while block := stream.read(BLOCK):
                digest.update(block)
                have += len(block)
    if expected is not None and have > expected:
        digest, have = hashlib.new(kind), 0
    problem, wait = "the connection ended early", 0
    for attempt in range(TRIES):
        if expected is not None and have == expected:
            break
        if attempt:
            time.sleep(max(wait, PAUSE * attempt))
        try:
            with open_url(url, have) as reply:
                if is_web_page(reply, url):
                    raise DownloadError(f"{url} sent a web page, not the file. Its download quota may be used up. Try again later.")
                if have and (reply.status != 206 or not reply.headers.get("Content-Range", "").startswith(f"bytes {have}-")):
                    digest, have = hashlib.new(kind), 0  # This server always sends the whole file.
                length = reply.headers.get("Content-Length")
                total = expected if expected is not None else have + int(length) if length else None
                if expected is not None and length and have + int(length) != expected:
                    raise DownloadError(f"{url} offers {have + int(length)} bytes, but the catalog has {expected}.")
                with path.open("ab" if have else "wb") as out:
                    while block := reply.read(BLOCK):
                        out.write(block)
                        digest.update(block)
                        have += len(block)
                        if total and sys.stderr.isatty():
                            print(f"\r  {100 * have // total:3d} % of {size(total)}", end="", file=sys.stderr)
            if sys.stderr.isatty():
                print("\r" + " " * 30 + "\r", end="", file=sys.stderr)
            if total is None or have == total:
                break
        except urllib.error.HTTPError as error:
            problem = f"HTTP {error.code}"
            if error.code == 416:  # The kept part does not fit to the file on the server.
                path.unlink(missing_ok=True)
                digest, have = hashlib.new(kind), 0
            elif error.code == 429 or error.code >= 500:
                asked = error.headers.get("Retry-After", "")
                wait = min(int(asked), 300) if asked.isdigit() else 0
            else:
                raise DownloadError(f"{url} answers {problem}.") from None
        except (OSError, http.client.HTTPException) as error:
            if getattr(error, "errno", None) in (errno.ENOSPC, errno.EDQUOT, errno.EROFS, errno.EACCES):
                raise DownloadError(f"Cannot write {path}: {error.strerror}.") from None
            problem = str(error) or type(error).__name__
    else:
        raise DownloadError(f"{url} did not arrive completely ({problem}). Run the command again to continue.")
    if kind in part and digest.hexdigest() != part[kind]:
        path.unlink()
        raise DownloadError(f"{url} has the wrong checksum. The file was deleted.")


# ---------------------------------------------------------------- archives

def safe_name(name: str) -> str:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or "\0" in name:
        raise DownloadError(f"The archive has an unsafe path: {name!r}")
    return "" if str(path) == "." else str(path)


def destination(name: str, place: dict[str, str | None]) -> str | None:
    """Where a member of an archive goes. None means that no runner needs it. The longest prefix decides."""
    parts = PurePosixPath(name).parts
    if "__MACOSX" in parts or parts and (parts[-1].startswith("._") or parts[-1] == ".DS_Store"):
        return None
    for prefix in sorted(place, key=len, reverse=True):
        if not prefix or name == prefix or name.startswith(prefix + "/"):
            target, rest = place[prefix], name[len(prefix):].strip("/")
            return target and (f"{target}/{rest}" if rest else target)
    return None


def inside(folder: Path, path: Path) -> bool:
    """A chain of links can lead out of the folder although each link alone looks harmless."""
    return path.resolve().is_relative_to(folder.resolve())


def write_member(stream, staged: Path, target: str) -> None:
    path = staged / target
    if not inside(staged, path):
        raise DownloadError(f"The archive has a file outside its folder: {target!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as out:
        shutil.copyfileobj(stream, out, BLOCK)


def unpack_zip(archive: Path, staged: Path, place: dict) -> None:
    with zipfile.ZipFile(archive) as source:
        # Dropbox adds a member with the name "/" to the archive of a folder.
        members = [(member, safe_name(member.filename)) for member in source.infolist() if member.filename != "/"]
        for member, name in members:
            target = destination(name, place)
            if target is None or member.is_dir():
                continue
            if stat.S_ISLNK(member.external_attr >> 16):
                raise DownloadError(f"The archive has a link: {name!r}")
            with source.open(member) as stream:
                write_member(stream, staged, target)


def unpack_tar(archive: Path, staged: Path, place: dict, strip: bool) -> None:
    with tarfile.open(archive) as source:
        for member in source:
            name = safe_name(member.name)
            if strip:
                name = name.partition("/")[2]
            target = destination(name, place) if name else None
            if target is None or member.isdir():
                continue
            if member.issym():  # Allowed only when it stays inside the folder that is moved into position.
                goal = os.path.normpath(os.path.join(os.path.dirname(target), member.linkname))
                top = "/".join(target.split("/")[:2])
                if os.path.isabs(member.linkname) or not goal.startswith(top + "/"):
                    raise DownloadError(f"The archive has a link to a place outside it: {name!r}")
                (staged / target).parent.mkdir(parents=True, exist_ok=True)
                (staged / target).symlink_to(member.linkname)
                if not inside(staged, staged / target):
                    raise DownloadError(f"The archive has a link to a place outside it: {name!r}")
            elif member.isfile() or member.islnk():
                write_member(source.extractfile(member), staged, target)
                if member.mode & 0o100:
                    (staged / target).chmod(0o755)
            else:
                raise DownloadError(f"The archive has a special file: {name!r}")


def unpack_7z(archive: Path, staged: Path, place: dict) -> None:
    """Python cannot read 7z files and split ZIP files, so the 7z program does it."""
    program = shutil.which("7z") or shutil.which("7zz") or shutil.which("7za")
    if not program:
        raise DownloadError("This archive needs the program 7z. Install the package 7zip and run the command again.")
    listing = subprocess.run([program, "l", "-slt", "-ba", str(archive)], capture_output=True, text=True)
    for line in listing.stdout.splitlines():
        if line.startswith("Path = "):
            safe_name(line[7:])
    if listing.returncode:
        raise DownloadError(f"7z cannot read {archive.name}: {(listing.stderr or listing.stdout).strip()[-300:]}")
    folder = archive.parent / "unpacked"
    shutil.rmtree(folder, ignore_errors=True)
    done = subprocess.run([program, "x", "-y", f"-o{folder}", str(archive)], capture_output=True, text=True)
    if done.returncode:
        raise DownloadError(f"7z cannot unpack {archive.name}: {(done.stderr or done.stdout).strip()[-300:]}")
    for path in sorted(folder.rglob("*")):
        name = path.relative_to(folder).as_posix()
        target = destination(name, place)
        if target is None or path.is_dir() and not path.is_symlink():
            continue
        if path.is_symlink() or not path.is_file():
            raise DownloadError(f"The archive has a link or a special file: {name!r}")
        (staged / target).parent.mkdir(parents=True, exist_ok=True)
        path.rename(staged / target)
    shutil.rmtree(folder)


def stream_sha256(stream) -> str:
    digest = hashlib.sha256()
    while block := stream.read(BLOCK):
        digest.update(block)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return stream_sha256(stream)


def tree_sha256(archive: Path) -> str:
    """GitHub may compress a source archive again, so its files are hashed, not the archive."""
    files = {}
    with tarfile.open(archive) as source:
        for member in source:
            if member.isfile():
                files[member.name.partition("/")[2]] = stream_sha256(source.extractfile(member))
    return hashlib.sha256("".join(f"{files[name]}  {name}\n" for name in sorted(files)).encode()).hexdigest()


class PlansUnpickler(pickle.Unpickler):
    """nnU-Net 1 plans need only plain values and numpy arrays. Everything else is refused."""
    ALLOWED = {("collections", "OrderedDict"), ("_codecs", "encode"), ("numpy", "ndarray"), ("numpy", "dtype"),
               ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar")}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise DownloadError(f"The plans file asks for {module}.{name}, which is not allowed.")
        return super().find_class(module, name)


def write_plans(checkpoint: Path, plans: Path) -> None:
    """Some nnU-Net 1 archives have no plans.pkl. Every fold keeps the same plans in its .model.pkl file."""
    with checkpoint.open("rb") as stream:
        content = PlansUnpickler(stream).load()["plans"]
    with plans.open("wb") as stream:
        pickle.dump(content, stream)


# ---------------------------------------------------------------- one catalog entry

def installed(entry: dict) -> bool:
    return all((MODEL_ROOT / target).exists() for target in entry["targets"])


def every_file(entry: dict):
    for part in entry["parts"]:
        yield part
        yield from part.get("volumes", ())


def download_size(entry: dict) -> int:
    return sum(part["bytes"] for part in every_file(entry))


def disk_size(entry: dict) -> int:
    return sum(part.get("unpacked", 0) + (part["bytes"] if "path" in part else 0) for part in entry["parts"])


def file_name(part: dict) -> str:
    return part.get("name") or unquote(PurePosixPath(urlsplit(part["url"]).path).name) or "file"


def build(entry: dict, work: Path, staged: Path) -> None:
    for number, part in enumerate(entry["parts"]):
        source = work / str(number) / file_name(part)
        if "tree_sha256" in part and tree_sha256(source) != part["tree_sha256"]:
            source.unlink()
            raise DownloadError(f"{part['url']} has the wrong checksum. The file was deleted.")
        if part.get("unpack") == "zip":
            unpack_zip(source, staged, part["place"])
        elif part.get("unpack") == "tar":
            unpack_tar(source, staged, part["place"], strip="tree_sha256" in part)
        elif part.get("unpack") == "7z":
            unpack_7z(source, staged, part["place"])
        # Dropbox packs a folder again for every download, so the files are verified, not the archive.
        for path, expected in part.get("contents", {}).items():
            if not (staged / path).is_file() or file_sha256(staged / path) != expected:
                source.unlink()
                raise DownloadError(f"{part['url']} has a wrong or missing file {path}. The archive was deleted.")
        if "path" in part:
            (staged / part["path"]).parent.mkdir(parents=True, exist_ok=True)
            source.rename(staged / part["path"])
    for path, content in entry.get("write", {}).items():
        (staged / path).parent.mkdir(parents=True, exist_ok=True)
        (staged / path).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    for path, checkpoint in entry.get("plans", {}).items():
        write_plans(staged / checkpoint, staged / path)
    for folder, patch in entry.get("patches", {}).items():
        # The ceiling keeps git from taking a surrounding repository for the root of the patch.
        done = subprocess.run(["git", "apply", str(APP_ROOT / patch)], cwd=staged / folder, capture_output=True, text=True,
                              env={**os.environ, "GIT_CEILING_DIRECTORIES": str((staged / folder).resolve().parent)})
        if done.returncode:
            raise DownloadError(f"{patch} does not fit: {done.stderr.strip()[-300:]}")


def install(name: str, entry: dict) -> None:
    """Fetch, verify and unpack in a temporary folder on the same disk, then move each target in one step."""
    work = MODEL_ROOT / "downloads/.partial" / name
    staged = work / "staged"
    shutil.rmtree(staged, ignore_errors=True)
    for number, part in enumerate(entry["parts"]):
        for file in (part, *part.get("volumes", ())):
            print(f"  {file_name(file)} ({size(file['bytes'])})", flush=True)
            fetch(file if "tree_sha256" not in file else {"url": file["url"]}, work / str(number) / file_name(file))
    try:
        build(entry, work, staged)
        absent = [target for target in entry["targets"] if not (staged / target).exists()]
    except (EOFError, zlib.error, zipfile.BadZipFile, tarfile.TarError) as error:
        shutil.rmtree(work)  # Otherwise the next run would take the damaged archive for a complete download.
        raise DownloadError(f"Cannot unpack {name}: {type(error).__name__}: {error}. The download was deleted.") from None
    except (OSError, KeyError, pickle.UnpicklingError) as error:
        raise DownloadError(f"Cannot unpack {name}: {type(error).__name__}: {error}") from None
    if absent:
        raise DownloadError(f"The archive does not contain what the catalog promises: {', '.join(absent)}")
    for target in entry["targets"]:
        final = MODEL_ROOT / target
        if final.exists() or final.is_symlink():
            print(f"  {final} exists already and stays unchanged.")
            continue
        try:
            final.parent.mkdir(parents=True, exist_ok=True)
            (staged / target).replace(final)
        except OSError as error:
            raise DownloadError(f"Cannot write {final}: {error.strerror}.") from None
    shutil.rmtree(work)


# ---------------------------------------------------------------- commands

def state(model: dict, files: dict) -> str:
    if "unavailable" in model:
        return "not downloadable: " + model["unavailable"]
    if not model["files"]:
        return model["note"]
    done = sum(installed(files[name]) for name in model["files"])
    return "installed" if done == len(model["files"]) else f"{done} of {len(model['files'])} parts installed" if done else "downloadable"


def licences(model: dict, files: dict) -> list[dict]:
    unique = {(files[name]["licence"]["name"], files[name]["licence"]["url"]): files[name]["licence"] for name in model.get("files", ())}
    return list(unique.values())


def command_list(catalog: dict) -> int:
    files = catalog["files"]
    for task, model in sorted(catalog["models"].items()):
        total = sum(download_size(files[name]) for name in model.get("files", ()))
        names = ", ".join(entry["name"] + (f" ({entry['terms']})" if entry["terms"] in ("noncommercial", "research") else "")
                          for entry in licences(model, files))
        print(f"{task:42} {size(total) if total else '-':>9}  {state(model, files)}{f'  [{names}]' if names else ''}")
    return 0


def show_licences(tasks: list[str], catalog: dict) -> None:
    """Every licence once, with the models that it covers. The restricted ones come last, next to the question."""
    groups = {}
    for task in tasks:
        for entry in licences(catalog["models"][task], catalog["files"]):
            groups.setdefault((entry["terms"] != "open", entry["name"], entry["url"], entry["terms"]), []).append(task)
    print("Licences")
    for (_, name, url, terms), covered in sorted(groups.items()):
        print(f"  {name}{f'  ** {TERMS[terms]} **' if terms in TERMS else ''}\n    {url}\n    for {', '.join(covered)}")


def readiness(tasks: list[str], catalog: dict) -> None:
    """Say what the existing check still misses. This command never writes an acceptance record."""
    import model_preflight
    known = [task for task in tasks if task in model_preflight.REQUIREMENTS]
    report = model_preflight.audit(known) if known else {}
    for task in tasks:
        model = catalog["models"][task]
        # As in the portal, the report model needs no test of the orientation, because it draws nothing.
        gates = ("ready", "acceptance_ready") if task == "nv_reason_ct_report" else ("ready", "acceptance_ready", "orientation_ready")
        if task not in report:
            print(f"{task}: the files are stored. The portal has no runner for this model.")
        elif all(report[task].get(gate, True) for gate in gates):
            print(f"{task}: ready.")
        else:
            print(f"{task}: still missing")
            for item in report[task]["missing"] or ["a valid record of the test on this computer"]:
                print(f"    {item}")
        if model.get("note"):
            print(f"    Note: {model['note']}")
        for path in model.get("runtimes", ()):
            if not (model_preflight.RUNTIME_ROOT / path).exists() and not (MODEL_ROOT / path).exists():
                runtime = catalog["runtimes"][path]
                script = f" Run {runtime['script']}." if "script" in runtime else ""
                print(f"    {path}: {runtime['what']}.{script}")


def command_get(tasks: list[str], everything: bool, accept: bool, catalog: dict) -> int:
    models, files = catalog["models"], catalog["files"]
    unknown = sorted(set(tasks) - set(models))
    if unknown:
        print(f"Unknown model: {', '.join(unknown)}. The command list shows all names.", file=sys.stderr)
        return 2
    failed = {}
    chosen = sorted(models) if everything else list(dict.fromkeys(tasks))
    for task in chosen:
        if not models[task].get("files"):
            print(f"{task}: {state(models[task], files)}")
            if "unavailable" in models[task] and not everything:
                failed[task] = "not downloadable"
    chosen = [task for task in chosen if models[task].get("files")]
    wanted = [name for name in dict.fromkeys(name for task in chosen for name in models[task]["files"]) if not installed(files[name])]
    locked = {name: files[name]["token"] for name in wanted if files[name].get("token") and not os.environ.get(files[name]["token"])}
    if chosen:
        show_licences(chosen, catalog)
    if wanted:
        total = sum(download_size(files[name]) for name in wanted)
        needed = sum(disk_size(files[name]) for name in wanted) + max(download_size(files[name]) for name in wanted) + RESERVE
        existing = next(path for path in (MODEL_ROOT, *MODEL_ROOT.parents) if path.exists())
        free = shutil.disk_usage(existing).free
        print(f"Download: {size(total)}. Space needed in {MODEL_ROOT}: {size(needed)}, free: {size(free)}.")
        if not accept:
            print("Nothing was downloaded. Read the licences. If you accept them, add --accept-licences.")
            return 2
        if free < needed:
            print("Nothing was downloaded. There is not enough free space.", file=sys.stderr)
            return 1
        if not os.access(existing, os.W_OK):
            print(f"Nothing was downloaded. {MODEL_ROOT} is not writable.", file=sys.stderr)
            return 1
        folder = MODEL_ROOT / "downloads/.partial"
        folder.mkdir(parents=True, exist_ok=True)
        lock = (folder / "lock").open("w")
        if fcntl:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("Another download runs in this folder. Wait until it ends.", file=sys.stderr)
                return 1
    broken = {}
    for number, name in enumerate(wanted, 1):
        print(f"[{number}/{len(wanted)}] {files[name]['title']}", flush=True)
        try:
            if name in locked:
                raise DownloadError(f"The publisher demands an account. Accept the terms on {files[name]['account']} and set {locked[name]}.")
            outer = next((other for other in broken for target in files[other]["targets"]
                          if any(inner.startswith(target + "/") for inner in files[name]["targets"])), None)
            if outer:  # Its folder would block the later download of the outer one.
                raise DownloadError(f"It belongs into {files[outer]['title']}, which failed.")
            if shutil.disk_usage(existing).free < download_size(files[name]) + disk_size(files[name]) + RESERVE:
                raise DownloadError("There is not enough free space. An earlier download that failed may still use some.")
            install(name, files[name])
        except DownloadError as error:
            broken[name] = str(error)
            print(f"  FAILED: {error}", file=sys.stderr)
    for task in chosen:
        problems = [broken[name] for name in models[task]["files"] if name in broken]
        if problems:
            failed[task] = problems[0]
    stored = [task for task in chosen if task not in failed]
    if stored:
        print("\nReadiness check")
        readiness(stored, catalog)
    for task, problem in failed.items():
        print(f"FAILED {task}: {problem}", file=sys.stderr)
    return 1 if failed else 0


def ask(part: dict) -> tuple[str, str]:
    """Ask one address without downloading. "gone" only when the answer is clear, because some sites block programs."""
    url, answer = part["url"], ("unclear", "")
    for attempt in range(3):
        if attempt:
            time.sleep(PAUSE * attempt)
        try:
            with open_url(url, 0, 0, timeout=45) as reply:
                if is_web_page(reply, url):
                    return "unclear", "a web page in place of the file"
                offered = reply.headers.get("Content-Range", "").rpartition("/")[2] if reply.status == 206 else reply.headers.get("Content-Length", "")
                if offered.isdigit() and "tree_sha256" not in part and int(offered) != part["bytes"]:
                    return "changed", f"{offered} bytes, the catalog has {part['bytes']}"
                return "ok", ""
        except urllib.error.HTTPError as error:
            answer = "gone" if error.code in (404, 410) else "unclear", f"HTTP {error.code}"
            if error.code in (401, 403):
                return answer
        except (OSError, http.client.HTTPException) as error:
            reason = getattr(error, "reason", error)
            unknown_host = isinstance(reason, socket.gaierror) and reason.errno == socket.EAI_NONAME
            answer = "gone" if unknown_host else "unclear", str(reason) or type(error).__name__
    return answer


def command_check(patterns: list[str], report: str | None, catalog: dict) -> int:
    users = {}
    for task, model in catalog["models"].items():
        for name in model.get("files", ()):
            if not patterns or any(fnmatch.fnmatch(task, pattern) for pattern in patterns):
                users.setdefault(name, []).append(task)
    parts = [(name, part) for name in users for part in every_file(catalog["files"][name])]
    sites = {urlsplit(part["url"]).hostname: threading.Semaphore(2) for _, part in parts}

    def polite(item):
        with sites[urlsplit(item[1]["url"]).hostname]:
            return ask(item[1])

    with ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(polite, parts))
    lines = {"gone": [], "changed": [], "unclear": []}
    for (name, part), (kind, detail) in zip(parts, answers):
        if kind != "ok":
            lines[kind].append(f"- {part['url']} ({detail}). Used by {', '.join(users[name][:5])}{' and more' if len(users[name]) > 5 else ''}.")
    titles = {"gone": "These addresses do not exist any more:", "changed": "These addresses offer a different file:",
              "unclear": "These addresses gave no clear answer. The site may block programs or limit downloads:"}
    text = "\n\n".join(titles[kind] + "\n\n" + "\n".join(found) for kind, found in lines.items() if found)
    bad = len(lines["gone"]) + len(lines["changed"])
    print(f"{len(parts)} addresses asked, {len(parts) - bad - len(lines['unclear'])} answer, {bad} are gone or changed, "
          f"{len(lines['unclear'])} gave no clear answer.")
    if text:
        print(text)
    if report and bad:
        advice = "Find the new address of the publisher and update `catalog/downloads.json`. If there is none, replace `files` with the reason under `unavailable`."
        Path(report).write_text(f"{text}\n\n{advice}\n", encoding="utf-8")
    return 1 if bad else 0


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download, verify and place the files of catalog models.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show every model with size, licence and state")
    get = commands.add_parser("get", help="download the files of one or more models")
    get.add_argument("models", nargs="*")
    get.add_argument("--all", action="store_true", help="every downloadable model")
    get.add_argument("--accept-licences", "--accept-licenses", action="store_true", help="you read and accept the licences that the command shows")
    check = commands.add_parser("check", help="ask every address, download nothing")
    check.add_argument("models", nargs="*", help="names or patterns, for example 'cads_*'")
    check.add_argument("--report", help="write the addresses that are gone or changed to this Markdown file")
    options = parser.parse_args(arguments)
    catalog = load_catalog()
    if options.command == "list":
        return command_list(catalog)
    if options.command == "check":
        return command_check(options.models, options.report, catalog)
    if bool(options.models) == options.all:
        get.error("name one or more models, or use --all")
    return command_get(options.models, options.all, options.accept_licences, catalog)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run the same command again to continue.")
