"""Clinician places for protocol locators (guidelines/source_sections maps)."""
import json
from pathlib import Path
import re

import pytest

from guideline_registry.source_sections import (
    clinician_locator,
    clinician_ref,
    load_sections,
)


ROOT = Path(__file__).resolve().parents[1]
PROTOCOLS = sorted((ROOT / "guidelines/protocols").glob("*[0-9].json"))
MAP_DIR = ROOT / "guidelines/source_sections"
LINE_TOKEN = re.compile(r"\bL\d+\b")


def locators(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "locator" and isinstance(item, str):
                yield item
            else:
                yield from locators(item)
    elif isinstance(value, list):
        for item in value:
            yield from locators(item)


def write_map(directory, name, anchors):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (name[:-4] + ".json")
    path.write_text(
        json.dumps({"file": name, "source_id": "pmid-1", "anchors": anchors, "notes": []}),
        encoding="utf-8",
    )
    return path


def test_every_protocol_locator_maps_to_a_place():
    assert len(PROTOCOLS) == 15, [path.name for path in PROTOCOLS]
    sections = load_sections()
    seen = 0
    for path in PROTOCOLS:
        for locator in locators(json.loads(path.read_text(encoding="utf-8"))):
            place = clinician_locator(locator, sections)
            seen += 1
            assert ".txt" not in place, (path.name, locator, place)
            assert "text L" not in place, (path.name, locator, place)
            assert not LINE_TOKEN.search(place), (path.name, locator, place)
    assert seen > 0


def test_real_locators_give_the_mapped_places():
    sections = load_sections()
    assert (
        clinician_locator("uro.txt, text L200", sections)
        == "Clinical tumor volumes (CTV), Index tumor clinical tumor volume"
    )
    assert clinician_locator("Table 7, text L118", sections) == "Table 7"
    assert (
        clinician_locator("intact.txt, text L89", sections)
        == "How to compensate for potential extracapsular extension (ECE)?, CT and MRI based"
    )
    assert (
        clinician_locator("tech.txt, KQ3, text L64", sections)
        == clinician_locator("tech.txt, text L64", sections)
        == "Results, KQ 3"
    )
    assert (
        clinician_locator(
            "Table, RTOG male and female pelvis normal tissue consensus definitions, text L90-91",
            sections,
        )
        == "Table, RTOG male and female pelvis normal tissue consensus definitions"
    )


def test_map_files_are_well_formed():
    paths = sorted(MAP_DIR.glob("*.json"))
    assert len(paths) == 28, [path.name for path in paths]
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["file"] == path.stem + ".txt", path.name
        lines = [anchor["line"] for anchor in data["anchors"]]
        assert lines, path.name
        assert all(first < second for first, second in zip(lines, lines[1:])), path.name
        for anchor in data["anchors"]:
            label = anchor["label"]
            assert label.strip(), (path.name, anchor)
            assert ".txt" not in label, (path.name, label)
            assert not re.search(r"L\d", label), (path.name, label)


def test_unknown_file_raises_keyerror(tmp_path):
    write_map(tmp_path, "known.txt", [{"line": 10, "label": "Methods"}])
    sections = load_sections(tmp_path)
    with pytest.raises(KeyError):
        clinician_locator("unknown.txt, text L12", sections)


def test_line_before_the_first_anchor_raises_keyerror(tmp_path):
    write_map(tmp_path, "known.txt", [{"line": 10, "label": "Methods"}])
    sections = load_sections(tmp_path)
    with pytest.raises(KeyError):
        clinician_locator("known.txt, text L9", sections)


def test_locator_without_text_line_is_returned_unchanged(tmp_path):
    sections = load_sections(tmp_path)
    assert clinician_locator("  Clinical tumor volumes (CTV)  ", sections) == "Clinical tumor volumes (CTV)"
    assert clinician_locator("Table 7", sections) == "Table 7"


def test_clinician_ref_keeps_locator_and_adds_place(tmp_path):
    write_map(
        tmp_path,
        "known.txt",
        [{"line": 1, "label": "Title and abstract"}, {"line": 10, "label": "Methods"}],
    )
    sections = load_sections(tmp_path)
    ref = {"rule_id": "r-1", "quote": "q", "locator": "known.txt, KQ1, text L12"}
    result = clinician_ref(ref, sections)
    assert result["locator"] == "known.txt, KQ1, text L12"
    assert result["place"] == "Methods"
    assert "place" not in ref
    plain = {"rule_id": "r-2", "quote": "q"}
    assert clinician_ref(plain, sections) == plain


def test_a_changed_map_is_read_again_also_behind_a_link(tmp_path):
    stored = write_map(tmp_path / "stored", "known.txt", [{"line": 10, "label": "Table 1"}])
    linked = tmp_path / "maps"
    linked.mkdir()
    (linked / stored.name).symlink_to(stored)
    for directory in (stored.parent, linked):
        write_map(tmp_path / "stored", "known.txt", [{"line": 10, "label": "Table 1"}])
        assert load_sections(directory)["known.txt"][0]["label"] == "Table 1"
        write_map(tmp_path / "stored", "known.txt", [{"line": 10, "label": "Table 20"}])
        assert load_sections(directory)["known.txt"][0]["label"] == "Table 20"
