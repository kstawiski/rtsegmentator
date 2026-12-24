"""THIRD_PARTY_NOTICES.txt for the packages that a build contains, and a stop for unsuitable licences."""
import importlib.metadata
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RULE = "=" * 100
# GPL text with an exception that allows any program: the compiler runtime inside NumPy and SciPy.
FORBIDDEN = re.compile(r"(?<!L)\bA?GPL|GNU (Affero )?General Public")


def licence(dist):
    meta = dist.metadata
    stated = meta.get("License-Expression") or ""
    if not stated:
        stated = "; ".join(value.split("::")[-1].strip() for value in meta.get_all("Classifier") or []
                           if value.startswith("License ::"))
    if not stated:
        stated = (meta.get("License") or "").strip().splitlines()[0] if meta.get("License") else ""
    return stated or "see the text below"


def texts(dist):
    for file in dist.files or []:
        if re.search(r"(^|/)(licen[cs]e|copying|notice|authors)[^/]*$", str(file), re.I) and not str(file).endswith(".py"):
            path = Path(dist.locate_file(file))
            if path.is_file():
                yield path.name, path.read_text(encoding="utf-8", errors="replace").strip()


def distributions(sources):
    """The installed packages to which these files belong."""
    owners = {str(Path(dist.locate_file(file)).resolve()): dist for dist in importlib.metadata.distributions()
              for file in dist.files or []}
    found = {owners[path].name: owners[path] for path in {str(Path(source).resolve()) for source in sources} if path in owners}
    return sorted(found.values(), key=lambda dist: dist.name.lower())


def write(target, sources, extra):
    """`sources`: every file that PyInstaller collects. `extra`: (name, version, licence, text) of parts that are not Python packages."""
    parts = list(extra)
    for dist in distributions(sources):
        found = list(texts(dist))
        parts.append((dist.name, dist.version, licence(dist), "\n\n".join(text for _, text in found)))
    unsuitable = [f"{name} {version}: {kind}" for name, version, kind, _ in parts if FORBIDDEN.search(kind)]
    if unsuitable:
        sys.exit("The desktop app must not contain GPL packages: " + "; ".join(unsuitable))
    lines = ["RTsegmentator is licensed under the Apache License 2.0 (LICENSE.txt). The desktop app also contains",
             "the software below, each under its own licence. Model weights are not included; they are downloaded",
             "later and keep their own licences.", "",
             "FFmpeg, inside OpenCV on macOS, is licensed under the LGPL 2.1. Its source is at https://ffmpeg.org and",
             "its libraries are separate files that can be replaced.", ""]
    lines += [f"{name} {version}: {kind}" for name, version, kind, _ in parts]
    for name, version, kind, text in parts:
        lines += ["", RULE, f"{name} {version}", f"Licence: {kind}", RULE, "", text or "The package contains no licence text."]
    Path(target).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return parts
