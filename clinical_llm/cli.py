"""Command line for offline confirmation and optional endpoint calls."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from . import Client, confirm, draft, evaluate, explain, propose
from .facts import listing, recheck
from .transport import parse, post


def arguments(argv):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, files in (("review-proposal", ["proposal", "text"]),
                        ("propose-facts", ["text"]), ("confirm-facts", ["proposal", "text"]),
                        ("explain-plan", ["plan"]), ("draft-report", ["findings"]), ("evaluate", ["set"])):
        sub = commands.add_parser(name, allow_abbrev=False)
        for key in [*files, "output"]:
            sub.add_argument("--" + key, type=Path, required=key != "output" or name != "review-proposal")
        if name == "explain-plan":
            sub.add_argument("--no-model", action="store_true")
        if name not in ("confirm-facts", "review-proposal"):
            sub.add_argument("--synthetic", action="store_true")
        if name == "propose-facts":
            sub.add_argument("--protocol", required=True)
            sub.add_argument("--rules-dir", type=Path)
        if name == "confirm-facts":
            sub.add_argument("--accept", default="")
            sub.add_argument("--set", action="append", nargs="+", default=[])
            sub.add_argument("--confirmed-by", required=True)
            sub.add_argument("--proposal-sha256", required=True,
                             help="Proposal digest printed at the top of the listing you reviewed")
    return parser.parse_args(argv)


def write(path, content):
    if not isinstance(content, str):
        content = json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    # Facts, proposals and drafts come from patient text. Only their owner may read them.
    if path.is_file():
        path.chmod(0o600)
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as stream:
        stream.write(content)


def read(path):
    return path.read_bytes().decode("utf-8")


def write_pair(output, facts, record):
    # Prepare both files on the destination filesystem. Keep the previous
    # record available until publication of the facts has succeeded.
    log = output.with_name(output.name + ".confirmation.json")
    for path in (output, log):
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError("Confirmation needs two regular output files.")
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory)
        write(staged / "facts", facts)
        write(staged / "record", record)
        previous = staged / "previous"
        if log.exists():
            previous.hardlink_to(log)
        (staged / "record").replace(log)
        try:
            (staged / "facts").replace(output)
        except BaseException:
            if previous.exists():
                previous.replace(log)
            else:
                log.unlink()
            raise


def run(args, transport):
    command, output = args.command, args.output
    if command in ("review-proposal", "confirm-facts"):
        text = read(args.text)
        proposal = parse(read(args.proposal))
        if command == "review-proposal":
            recheck(proposal, text)
            if output:
                write(output, listing(proposal))
            else:
                print(listing(proposal), end="")
            return
        facts, log = confirm(proposal, text, args.accept.split(",") if args.accept else [],
                             [item for group in args.set for item in group], args.confirmed_by,
                             args.proposal_sha256)
        write_pair(output, facts, log)
        print(listing(proposal, log), end="")
        return
    client = None if getattr(args, "no_model", False) else Client.configured(transport, synthetic=args.synthetic)
    if client:
        client.authorize(plan=command == "explain-plan")
    if command == "explain-plan":
        raw = read(args.plan)
        if client:
            client.check(raw)
        write(output, explain(parse(raw), client))
        return
    if not client:
        raise ValueError("The language model layer is not configured.")
    if command == "evaluate":
        result = evaluate(client, args.set)
        output.mkdir(parents=True, exist_ok=True)
        write(output / "evaluation.json", result)
        if result["failed"]:
            return 2
    elif command == "draft-report":
        raw = read(args.findings)
        client.check(raw)
        write(output, draft(client, parse(raw)))
    elif command == "propose-facts":
        write(output, propose(client, args.protocol, read(args.text), args.rules_dir))


def main(argv=None, transport=post):
    args = arguments(argv)
    try:
        return run(args, transport) or 0
    except (ValueError, OSError, TypeError, KeyError, AttributeError, RecursionError) as exc:
        message = str(exc) if isinstance(exc, (ValueError, OSError)) else "Invalid input fields"
        key = os.environ.get("RTSEG_LLM_API_KEY", "").strip()
        print(message.replace(key, "[redacted]") if key else message, file=sys.stderr)
        return 2
