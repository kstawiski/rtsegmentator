#!/usr/bin/env python3
"""Write the pinned package lists of the desktop app's model environment.

One file per system and torch build in requirements-local/. Needs uv and Python 3.11+. Installs nothing: sizes and
the longest file name come from each wheel's own table of contents, read over HTTP range requests."""
import argparse
import concurrent.futures
import io
import os
import re
import subprocess
import tomllib
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from packaging import tags
from packaging.utils import parse_wheel_filename

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "requirements-local"
PYTHON = "3.12.13"
MAC = (14, 0)
LINUX = [*(f"manylinux_2_{minor}_x86_64" for minor in range(28, 4, -1)),
         "manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64"]
VARIANTS = {
    "windows-x64-cu128": ("windows", "cu128"), "windows-x64-cu126": ("windows", "cu126"),
    # PyPI's Windows wheel is the CPU build, 380 MB smaller than the same build on the PyTorch index.
    "windows-x64-cpu": ("windows", None),
    "linux-x64-cu128": ("x86_64-manylinux_2_28", "cu128"), "linux-x64-cu126": ("x86_64-manylinux_2_28", "cu126"),
    "linux-x64-cpu": ("x86_64-manylinux_2_28", "cpu"),
    "macos-arm64": ("aarch64-apple-darwin", None),
}
# Files that Python or Windows opens by name at run time. Headers and licences may exceed the Windows path limit.
OPENED = re.compile(r"\.(?:py|pyd|dll|so|dylib|json|txt|pt|npy|npz|csv|ya?ml)$", re.I)


def supported(name):
    if name.startswith("windows"):
        platforms = ["win_amd64"]
    elif name.startswith("macos"):
        platforms = list(tags.mac_platforms(MAC, "arm64"))
    else:
        platforms = LINUX
    return [*tags.cpython_tags((3, 12), platforms=platforms),
            *tags.compatible_tags((3, 12), interpreter="cp312", platforms=platforms)]


class RemoteFile(io.RawIOBase):
    """Enough of a file for zipfile to read a wheel's directory without downloading the wheel."""
    def __init__(self, url):
        self.url, self.position = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as response:
            self.size = int(response.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + {0: 0, 1: self.position, 2: self.size}[whence]
        return self.position

    def read(self, count=-1):
        end = self.size if count is None or count < 0 else min(self.size, self.position + count)
        if end <= self.position:
            return b""
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.position}-{end - 1}"})
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
        self.position += len(data)
        return data


def describe(wheel):
    source = RemoteFile(wheel["url"])
    with zipfile.ZipFile(source) as archive:
        files = archive.infolist()
    installed = sum(item.file_size for item in files)
    # Data files land one level outside site-packages; counting their full archive name is on the safe side.
    longest = max((len(item.filename) for item in files if OPENED.search(item.filename)), default=0)
    return source.size, installed, longest


def lock(name, exclude_newer):
    platform, backend = VARIANTS[name]
    command = ["uv", "pip", "compile", str(FOLDER / "requirements.in"), "--python-version", "3.12",
               "--python-platform", platform, "--only-binary", ":all:", "--exclude-newer", exclude_newer,
               "--format", "pylock.toml", "--no-header", "--quiet"]
    if backend:
        command += ["--torch-backend", backend]
    packages = tomllib.loads(subprocess.run(
        command, check=True, capture_output=True, text=True,
        env={**os.environ, "MACOSX_DEPLOYMENT_TARGET": f"{MAC[0]}.{MAC[1]}"}).stdout)["packages"]
    order = {tag: rank for rank, tag in enumerate(supported(name))}
    chosen = []
    for package in packages:
        ranked = []
        for wheel in package["wheels"]:
            filename = urllib.parse.unquote(wheel["url"].rsplit("/", 1)[1])
            ranks = [order[tag] for tag in parse_wheel_filename(filename)[3] if tag in order]
            if ranks:
                ranked.append((min(ranks), filename, wheel))
        if not ranked:
            raise SystemExit(f"{name}: no wheel for {package['name']} {package['version']}")
        chosen.append((package, min(ranked, key=lambda item: item[:2])[2]))
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        details = list(pool.map(lambda item: describe(item[1]), chosen))
    lines = [f"# Model environment of the desktop app: {name}. Written by scripts/lock_local_runtime.py.",
             f"# python {PYTHON}", f"# installed {sum(item[1] for item in details)}",
             f"# longest {max(item[2] for item in details)}"]
    for (package, wheel), (size, _, _) in zip(chosen, details):
        lines += [f"# {size} {wheel['url']}",
                  f"{package['name']}=={package['version']} --hash=sha256:{wheel['hashes']['sha256']}"]
    (FOLDER / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    total = sum(item[0] for item in details)
    print(f"{name}: {len(chosen)} packages, download {total / 1e6:.0f} MB, "
          f"installed {sum(item[1] for item in details) / 1e6:.0f} MB, longest {max(item[2] for item in details)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", nargs="*", help="default: all")
    parser.add_argument("--exclude-newer", required=True, help="ignore packages published after this day, e.g. 2026-12-10")
    arguments = parser.parse_args()
    for item in arguments.variant or VARIANTS:
        lock(item, arguments.exclude_newer)
