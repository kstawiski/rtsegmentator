"""The private texts of the real protocols. CI and a public checkout do not have them."""
from pathlib import Path

import pytest

from guideline_registry.quotations import fingerprints, read_protocol

PROTOCOLS = sorted((Path(__file__).resolve().parents[1] / "guidelines/protocols").glob("*[0-9].json"))
needs_texts = pytest.mark.skipif(any(fingerprints(read_protocol(path)) for path in PROTOCOLS),
                                 reason="Private quotation texts absent. Set GUIDELINE_QUOTES_DIR.")
