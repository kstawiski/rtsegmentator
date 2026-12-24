"""Clinician-facing places for protocol locators.

A protocol cites a saved text file and line, such as ``uro.txt, text L200``.
Clinicians see the section, table or figure of the published paper instead.
The maps in ``guidelines/source_sections/`` give the label of each anchor
line in a saved text. Standard library only.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIRECTORY = REPO_ROOT / "guidelines" / "source_sections"

_LOCATOR = re.compile(r"^(?P<prefix>.*?),?\s*text L(?P<line>\d+)(?:\s*[-–]\s*L?\d+)?\s*$")
_TEXT_FILE = re.compile(r"[\w.-]+\.txt")


@lru_cache(maxsize=8)
def _read_maps(files):
    sections = {}
    for path, _, _ in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        anchors = sorted(data["anchors"], key=lambda anchor: anchor["line"])
        sections[data["file"]] = anchors
    return sections


def load_sections(directory=None):
    """Return ``{file name: anchors}`` from ``guidelines/source_sections/*.json``.

    Anchors are sorted by line. The parsed maps are cached until a file changes, also behind a link.
    """
    path = DEFAULT_DIRECTORY if directory is None else Path(directory)
    stats = [(file, file.stat()) for file in sorted(path.resolve().glob("*.json")) if file.is_file()]
    return deepcopy(_read_maps(tuple((file, stat.st_mtime_ns, stat.st_size) for file, stat in stats)))


def clinician_locator(locator, sections=None):
    """Return the section, table or figure of the paper for a protocol locator.

    A locator that does not carry ``text L<line>`` is returned stripped.
    A file name prefix is replaced by the map label at that line; any other
    prefix is already a section, table or figure name and is returned without
    trailing spaces and commas. Raises ``KeyError`` when the file has no map
    or the line is before the first anchor, and ``ValueError`` when the result
    would still show a file name or a line number.
    """
    text = str(locator).strip()
    match = _LOCATOR.match(text)
    if match is None:
        return text
    prefix = match.group("prefix")
    line = int(match.group("line"))
    file_match = _TEXT_FILE.match(prefix)
    if file_match:
        name = file_match.group(0)
        maps = load_sections() if sections is None else sections
        if name not in maps:
            raise KeyError(f"{name} has no section map (text L{line})")
        anchors = maps[name]
        before = [anchor for anchor in anchors if anchor["line"] <= line]
        if not before:
            raise KeyError(f"{name} line L{line} is before the first anchor")
        place = before[-1]["label"]
    else:
        place = prefix.rstrip(" ,")
    if ".txt" in place or "text L" in place:
        raise ValueError(
            f"Place for locator {locator!r} would show a file name or line number: {place!r}"
        )
    return place


def clinician_ref(ref, sections=None):
    """Return a copy of a rule reference with an added ``place`` when it has a locator."""
    result = dict(ref)
    locator = ref.get("locator")
    if locator is not None:
        result["place"] = clinician_locator(locator, sections)
    return result
