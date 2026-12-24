#!/usr/bin/env python3
"""List, validate or resolve indexed guideline protocols offline."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from guideline_registry import currency_state, resolve, validate_protocol
from guideline_registry.protocol_schema import check_schema, read_json
from guideline_registry.protocol_validation import index_entry
from guideline_registry.quotations import (fingerprints, inline_texts, public_form, quotes_path, read_protocol,
                                           with_texts, without_fingerprints, write_json, write_texts)
from guideline_registry.watch import DATA
from guideline_registry.protocol_verification import LISTS, record_path, sheet_markdown, write_verification


def load_protocol(path):
    protocol = read_protocol(path)
    if path.stem != protocol["id"]:
        raise ValueError(f"{path}: file name must match protocol id")
    return protocol


@contextmanager
def owner_only():
    """New files are readable by their owner only. Yields the ordinary mode of a new file."""
    mask = os.umask(0o077)
    try:
        yield 0o666 & ~mask
    finally:
        os.umask(mask)


def convert(path, command):
    """Move the quotations of a protocol and its record to the private file (split) or back (join)."""
    record = record_path(path)
    read = {file: file.read_bytes() for file in (path, record) if file == path or file.is_file()}
    before = {file: read_json(file) for file in read}
    if command == "split":
        if not inline_texts(list(before.values())):
            return False
        with owner_only():
            write_texts(path, *before.values())
        after = {file: public_form(value) for file, value in before.items()}
    else:
        if not fingerprints(list(before.values())):
            return False
        after = {file: with_texts(value, path) for file, value in before.items()}
        if fingerprints(list(after.values())):
            raise ValueError(f"{quotes_path(path)}: file not found")
    # A record of the file as it was also holds for the converted file.
    holds = record in before and before[record]["protocol_sha256"] == sha256(read[path]).hexdigest()
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = {}
        if after[path] != before[path]:
            staged[path] = Path(directory) / path.name
            write_json(staged[path], after[path])
        if holds:
            written = staged[path].read_bytes() if path in staged else read[path]
            after[record] = dict(after[record], protocol_sha256=sha256(written).hexdigest())
        if record in after and after[record] != before[record]:
            staged[record] = Path(directory) / record.name
            write_json(staged[record], after[record], sort_keys=True)
        for file, content in read.items():
            if file.read_bytes() != content:
                raise ValueError(f"{file}: changed during the conversion. Run the command again.")
        for file, copy in staged.items():
            copy.replace(file)
    return True


def write_plan(directory, spec, plan):
    try:
        check_schema(plan, "target-plan")
    except ValueError as exc:
        raise ValueError(f"Invalid target plan (target-plan-1.0.schema.json): {exc}") from exc
    directory.mkdir(parents=True, exist_ok=True)
    files = {"target_spec.json": spec, "target_plan.json": plan}
    # The plan holds clinical answers.
    with owner_only(), TemporaryDirectory(dir=directory) as tmp:
        for name, data in files.items():
            if data is not None:
                (Path(tmp) / name).write_text(json.dumps(data, indent=2, sort_keys=True,
                                                        allow_nan=False) + "\n", encoding="utf-8")
        for name, data in files.items():
            if data is None:
                (directory / name).unlink(missing_ok=True)
            else:
                (Path(tmp) / name).replace(directory / name)


def run(args):
    data = args.data_dir
    sources = read_json(data / "sources.json")
    vocabulary = read_json(data / "facts.json")
    if args.command and args.protocol:
        paths = [Path(args.protocol)]
    else:
        paths = sorted(p for p in (data / "protocols").iterdir()
                       if p.suffix == ".json" and not p.name.endswith(".verification.json"))
    if args.command in ("split", "join"):
        for path in paths:
            print(path.stem, quotes_path(path) if convert(path, args.command) else "unchanged", sep="\t")
        return
    if args.command:
        topics = read_json(data / "topics.json")
        invalid = False
        for path in paths:
            try:
                protocol = load_protocol(path)
                report = validate_protocol(protocol, sources, topics, vocabulary, args.rules_dir, protocol_path=path,
                                           today=args.today, renew=args.command == "verify")
                if args.command in ("validate", "verify"):
                    print(protocol["id"], "evidence_verification",
                          json.dumps(report["evidence_verification"], sort_keys=True), sep="\t")
                if args.command == "verify":
                    sheet = sheet_markdown(protocol["id"], report)
                    if args.sheet:
                        with owner_only():
                            args.sheet.write_text(sheet, encoding="utf-8")
                    print(sheet)
                    with owner_only() as ordinary:
                        written = write_verification(path, report)
                    written.chmod(ordinary)  # The record is public, the quotations beside it are not.
                    print("Wrote", written)
                    print(", ".join(f"{key}={len(report[key])}" for key in LISTS))
                if args.command == "validate":
                    for key, pair in report["conflict_witnesses"].items():
                        print("Conflict", key, json.dumps(pair, sort_keys=True))
                    for group in LISTS:
                        for item in report[group]:
                            print(protocol["id"], group, json.dumps(item, sort_keys=True), sep="\t")
            except (ValueError, KeyError, OSError, TypeError) as exc:
                if args.command != "list":
                    raise
                print(f"{path.stem}\tinvalid\t{exc}")
                invalid = True
                continue
            if args.command == "list":
                source = index_entry(sources, protocol["source_id"])
                print(protocol["id"], protocol["topic"], source["id"], source["status"], sep="\t")
                print(protocol["encoder_notes"])
                catalog = report["catalog"]
                for link in catalog["organ_protocols"]:
                    print(f"  {link['topic']}  {link['id']}")
                for name, fact in sorted(catalog["facts"].items()):
                    print(f"  {name}  {fact['question']}")
                    for value, label in fact.get("labels", {}).items():
                        print(f"    {value}  {label}")
                    for value, reading in fact.get("readings", {}).items():
                        print(f"    {value}  {reading['label']}")
                        print(json.dumps(without_fingerprints(reading["rule_refs"]), ensure_ascii=False))
                    if "note" in fact:
                        print(f"    {fact['note']}")
        if invalid:
            raise SystemExit(2)
        if args.command == "validate":
            print(f"Validated {len(paths)} protocols")
        return

    path = next((p for p in paths if p.stem == args.protocol), None)
    if path is None:
        raise ValueError(f"unknown protocol {args.protocol}")
    protocol = load_protocol(path)
    states = currency_state(args.today, args.max_age_days, data=data, report=args.report)
    facts = read_json(args.facts)
    if isinstance(facts, dict) and facts.get("schema") == "rtsegmentator.clinical-facts-proposal":
        raise ValueError("Review the excerpts and run clinical_llm.py confirm-facts before planning.")
    spec, plan = resolve(protocol, facts, sources, states,
                         protocol_path=path, today=args.today, vocabulary=vocabulary, rules_dir=args.rules_dir, max_combinations=args.max_combinations)
    write_plan(args.output_dir, spec, plan)
    for warning in plan["warnings"]:
        detail = json.dumps(warning["detail"], sort_keys=True)
        print(f"Warning: {warning['code']} {warning['message']} {detail}", file=sys.stderr)
    if not spec:
        print("No structures to build. See target_plan.json.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("list", "validate", "verify", "split", "join"))
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--rules-dir", type=Path)
    parser.add_argument("--protocol")
    parser.add_argument("--facts", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--today")
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("--max-age-days", type=int, default=90)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--max-combinations", type=int, default=4)
    args = parser.parse_args()
    if args.command == "verify" and not (args.protocol and args.rules_dir):
        parser.error("verify requires --protocol FILE and --rules-dir DIR")
    if not args.command and not (args.protocol and args.facts and args.output_dir):
        parser.error("planning requires --protocol, --facts and --output-dir")
    try:
        run(args)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
