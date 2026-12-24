"""Protocol instructions say the rule in our own words. Only the citation fields repeat the source."""
import json
import os
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
INDEXES = [Path(os.environ["GUIDELINE_RULES_DIR"])] if "GUIDELINE_RULES_DIR" in os.environ else [
    parent / "guideline_rules" for parent in (ROOT, *ROOT.parents)]
RULES = next((path for path in INDEXES if path.is_dir()), None)
PROTOCOLS = [path for path in sorted((ROOT / "guidelines/protocols").glob("*.json"))
             if not path.name.endswith(".verification.json")]
CITATION = {"quote", "clauses", "border_clause", "side_clause"}
READ_ON_PAGE = ("encoder_notes", "note", "reason", "text", "definition", "definition_note", "question", "label")
LIMIT = 12


def strings(node, skip=frozenset(), only=None):
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(value, str) and (only is None or key == only) and key not in skip:
                yield value
            elif key not in skip:
                yield from strings(value, skip, only)
    elif isinstance(node, list):
        for value in node:
            if isinstance(value, str) and only is None:
                yield value
            else:
                yield from strings(value, skip, only)


def runs(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i:i + LIMIT]) for i in range(len(words) - LIMIT + 1)}


@pytest.mark.skipif(RULES is None, reason="Private quotation index absent. Set GUIDELINE_RULES_DIR.")
def test_no_instruction_copies_the_source():
    source = set()
    for path in RULES.glob("*.json"):
        for quote in strings(json.loads(path.read_text(encoding="utf-8")), only="quote"):
            source |= runs(quote)
    assert source
    copied = [f"{path.name}: {text}" for path in PROTOCOLS
              for text in strings(json.loads(path.read_text(encoding="utf-8")), skip=CITATION)
              if runs(text) & source]
    assert not copied, "\n".join(copied)


def test_text_for_the_clinician_names_no_internal_id():
    internal = re.compile("|".join(path.stem for path in PROTOCOLS) + r"|\bengine\b|quotation index")
    shown = [text for path in PROTOCOLS for field in READ_ON_PAGE
             for text in strings(json.loads(path.read_text(encoding="utf-8")), skip=CITATION, only=field)]
    for source in json.loads((ROOT / "guidelines/sources.json").read_text(encoding="utf-8")):
        shown += [row["review_note"] for row in source["corrections"] if row.get("review_note")]
    assert len(shown) > 1000
    assert not [text for text in shown if internal.search(text)]
