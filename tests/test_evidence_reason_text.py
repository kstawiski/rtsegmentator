"""A clinician reads one plain sentence per manual-evidence reason, the same on the page, in the summary and over MCP."""
import json
import re
from pathlib import Path

import pytest

from clinical_llm import explain
from guideline_registry.evidence_text import WHAT_TO_CHECK, what_to_check
from rtseg_mcp_server.compact import compact_plan
from test_protocol_format_22 import check, literal, manual, run

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "guidelines/protocols/README.md").read_text(encoding="utf-8").split("### Manual evidence\n")[1].split("\n### ")[0]
ROWS = re.findall(r"^\| `([a-z_]+)` \| (.+?) \| (.+?) \|$", README, re.M)


def test_readme_gives_both_texts_for_every_code():
    schema = json.loads((ROOT / "schemas/guideline-protocol-1.0.schema.json").read_text())
    single, several = schema["$defs"]["reason_code"]["oneOf"]
    assert [code for code, *_ in ROWS] == list(WHAT_TO_CHECK)
    assert set(WHAT_TO_CHECK) == set(single["enum"]) == {*several["items"]["enum"], "other"}
    assert {code: text for code, _, text in ROWS} == WHAT_TO_CHECK
    for code, encoder, clinician in ROWS:
        assert encoder.strip() and encoder != clinician


@pytest.mark.parametrize("code", WHAT_TO_CHECK)
def test_clinician_text_is_short_and_says_what_to_check(code):
    text = WHAT_TO_CHECK[code]
    assert re.search(r"\b(?:check|confirm)\b", text, re.I) and len(re.findall(r"[.!?](?:\s|$)", text)) <= 2
    assert len(text) <= 200
    # Words of the encoder and the checker, and digits a summary check could take for a distance.
    assert not re.search(r"\d|_|—|\b(?:allows|clause|cell|token|encod\w+|qualifier|automatic\w*)\b", text, re.I)


def test_plan_page_summary_and_mcp_show_the_same_text():
    codes = ["past_practice", "evaluation"]
    p = literal("Previously a 5 mm margin was insufficient.", "5 mm", 5, evidence_check=manual(codes))
    assert check(p)["manual_evidence"][0]["reason_code"] == codes
    _, plan = run(p, True)
    row, = plan["manual_evidence"]
    assert row["reason_code"] == codes and row["what_to_check"] == what_to_check(codes)
    entry = dict(facts=[dict(key=key, type=fact["type"]) for key, fact in p["facts"].items()])
    assert compact_plan(plan, entry)["manual_evidence"][0]["what_to_check"] == row["what_to_check"]
    summary = explain(plan)
    page = (ROOT / "static/app.js").read_text(encoding="utf-8")
    assert "d.what_to_check" in page
    for text in row["what_to_check"]:
        assert text in summary
        assert text not in page  # the plan is the only source
