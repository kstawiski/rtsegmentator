"""Keep the verbatim text of a guideline out of the public files.

A public protocol and its review record hold the SHA-256 fingerprint of every
quotation. The texts are in one private file per protocol, keyed by fingerprint.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .protocol_schema import WITHHELD, read_json

# A review record also repeats the clause and the sentence of each checked item.
TEXT_KEYS = (*WITHHELD, "clause", "sentence")
_FINGERPRINT = re.compile(r"sha256:[0-9a-f]{64}")


class QuotationError(ValueError):
    """A private quotation file that cannot be used. The message names the file."""


def fingerprint(text):
    return "sha256:" + sha256(text.encode("utf-8")).hexdigest()


def is_fingerprint(text):
    return isinstance(text, str) and _FINGERPRINT.fullmatch(text) is not None


def _replace(value, change, quoted=False):
    if isinstance(value, dict):
        return {key: _replace(item, change, key in TEXT_KEYS) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace(item, change, quoted) for item in value]
    return change(value) if quoted and isinstance(value, str) else value


def _strings(value):
    found = []
    _replace(value, found.append)
    return found


def fingerprints(value):
    return set(filter(is_fingerprint, _strings(value)))


def inline_texts(value):
    return {fingerprint(text): text for text in _strings(value) if not is_fingerprint(text)}


def public_form(value):
    return _replace(value, lambda text: text if is_fingerprint(text) else fingerprint(text))


def without_fingerprints(value):
    """Leave out every quotation whose text is not stored here."""
    if isinstance(value, dict):
        return {key: without_fingerprints(item) for key, item in value.items()
                if key not in TEXT_KEYS or not any(map(is_fingerprint, item if isinstance(item, list) else [item]))}
    if isinstance(value, list):
        return [without_fingerprints(item) for item in value]
    return value


def quotes_path(protocol_path):
    """The private file of a protocol, by default in ``quotes`` beside its ``protocols`` directory."""
    path = Path(protocol_path).absolute()
    return Path(os.environ.get("GUIDELINE_QUOTES_DIR") or path.parent.parent / "quotes") / path.name


def _require(wanted, texts, path):
    missing = wanted - texts.keys()
    if missing:
        raise QuotationError(f"{path}: {len(missing)} quotations are missing, for example {min(missing)}")


def read_texts(protocol_path):
    """Return the stored texts by fingerprint, or None when there is no file."""
    path = quotes_path(protocol_path)
    if not path.is_file():
        return None
    try:
        texts = read_json(path)
        items = texts.items()
    except (ValueError, AttributeError) as exc:
        raise QuotationError(f"{path}: expected texts by fingerprint") from exc
    for key, text in items:
        if not isinstance(text, str) or fingerprint(text) != key:
            raise QuotationError(f"{path}: the text does not match its fingerprint {key}")
    return texts


def write_texts(protocol_path, *values):
    """Store the texts that the protocol and its record use, and no others."""
    texts = inline_texts(list(values))
    wanted = fingerprints(public_form(list(values)))
    if wanted - texts.keys():
        texts.update(read_texts(protocol_path) or {})
    path = quotes_path(protocol_path)
    _require(wanted, texts, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {key: texts[key] for key in sorted(wanted)})


def with_texts(value, protocol_path):
    """Put the stored texts back. The fingerprints stay when there is no file."""
    wanted = fingerprints(value)
    texts = read_texts(protocol_path) if wanted else None
    if texts is None:
        return value
    _require(wanted, texts, quotes_path(protocol_path))
    return _replace(value, lambda text: texts.get(text, text))


def read_protocol(path):
    return with_texts(read_json(path), path)


def write_json(path, value, **options):
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        staged.write_text(json.dumps(value, ensure_ascii=False, indent=2, **options) + "\n", encoding="utf-8")
        staged.replace(path)
