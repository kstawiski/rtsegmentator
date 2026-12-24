"""Command line for the bibliographic guideline watch."""

import argparse
import json
import re
from collections import Counter
from datetime import date, datetime, timezone
from http.client import HTTPException
from pathlib import Path
from subprocess import SubprocessError
from urllib.error import HTTPError
from xml.etree.ElementTree import ParseError

import guideline_registry as registry
from guideline_registry.remote import Client, filtered
from guideline_registry.watch import DATA, check, markdown, save


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", "--data-dir", type=Path, default=DATA)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, *, identifier=False, report=False, note=False):
        sub = commands.add_parser(name)
        sub.add_argument("--data", "--data-dir", type=Path, default=argparse.SUPPRESS)
        if identifier:
            group = sub.add_mutually_exclusive_group(required=True)
            group.add_argument("--id")
            group.add_argument("--pmid")
        if report:
            sub.add_argument("--report", type=Path, required=True)
        if note:
            sub.add_argument("--note", required=True)
        return sub

    command("validate")
    command("show", identifier=True)
    run = command("check")
    run.add_argument("--topic")
    run.add_argument("--since", type=date.fromisoformat)
    run.add_argument("--output", type=Path, required=True)
    page = command("add-page")
    page.add_argument("--page", required=True)
    page.add_argument("--topics", required=True)
    command("remove-page").add_argument("--page", required=True)
    initial = command("check-page")
    initial.add_argument("--page", required=True)
    initial.add_argument("--output", type=Path, required=True)
    patterns = command("set-patterns")
    patterns.add_argument("--id", required=True)
    patterns.add_argument("--version-pattern", required=True)
    patterns.add_argument("--revision-pattern")
    reassess = command("reassess")
    reassess.add_argument("--id", required=True)
    reassess.add_argument("--decision", required=True, choices=["candidate", "screened_out"])
    reassess.add_argument("--topics")
    reassess.add_argument("--reason", required=True)
    annotate = command("annotate", note=True)
    annotate.add_argument("--id", required=True)
    annotate.add_argument("--year", type=int)
    annotate.add_argument("--issuing-body")
    annotate.add_argument("--document-type")
    change = command("retopic")
    for name in ("id", "topics", "reason"):
        change.add_argument("--" + name, required=True)
    command("ingest", report=True)
    decide = command("screen", identifier=True)
    decide.add_argument("--reword", action="store_true")
    decide.add_argument("--report", type=Path)
    decide.add_argument("--topics")
    decide.add_argument("--decision", required=True, choices=["current", "screened_out", "candidate"])
    decide.add_argument("--reason", required=True)
    decide.add_argument(
        "--document-type",
        choices=["guideline", "consensus atlas", "recommendation", "trial protocol", "clinical protocol"],
    )
    decide.add_argument("--issuing-body")
    decide.add_argument("--supersedes", action="append", default=[])
    command("record-check", report=True).add_argument("--topic", required=True)
    status = command("status")
    status.add_argument("--today", type=date.fromisoformat)
    status.add_argument("--max-age-days", type=int, default=90)
    status.add_argument("--report", type=Path)
    accept = command("accept-pages", report=True, note=True)
    accept.add_argument("--page", action="append", required=True)
    accept.add_argument("--allow-empty", action="store_true")
    accept.add_argument("--ignore-pattern", action="append", default=[])
    command("review-correction", identifier=True, note=True).add_argument(
        "--correction", type=int, required=True
    )
    command("withdraw", identifier=True).add_argument("--reason", required=True)
    command("accept-document", identifier=True, report=True, note=True)
    command("confirm-document", identifier=True, note=True)
    replace = command("supersede")
    for name in ("old", "new", "reason"):
        replace.add_argument("--" + name, required=True)
    add = command("add", note=True)
    group = add.add_mutually_exclusive_group(required=True)
    for name in ("pmid", "doi", "url"):
        group.add_argument("--" + name)
    for name in ("title", "issuing-body", "version", "version-pattern", "revision-pattern"):
        add.add_argument("--" + name)
    add.add_argument("--topics", required=True)
    add.add_argument("--year", type=int)
    add.add_argument("--watch", choices=["auto", "manual"])

    args = vars(parser.parse_args(argv))
    action = args.pop("command")
    try:
        if action == "check-page":
            topics, _ = registry.validate(args["data"], allow_new_pages=True)
            url = args["page"]
            if not any(url in t["index_pages"] for t in topics):
                raise ValueError(f"Unwatched page {url}")
            created = datetime.now(timezone.utc)
            links = filtered(Client().links(url), allow_empty=True)
            args["output"].mkdir(parents=True, exist_ok=True)
            save(args["output"] / "watch_report.json",
                 dict(date=created.date().isoformat(), created_at=created.isoformat(), initial_page=url,
                      topics=[], sources=[], pages=[dict(url=url, links=links)], complete=False))
            return 0
        if action == "check":
            registry.validate(args["data"], allow_new_pages=True)
            output = args.pop("output")
            if args["since"]:
                args["since"] = args["since"].isoformat()
            report = check(**args)
            output.mkdir(parents=True, exist_ok=True)
            save(output / "watch_report.json", report)
            (output / "watch_report.md").write_text(markdown(report), encoding="utf-8")
            return 0 if report["complete"] else 1
        if action == "validate":
            topics, records = registry.validate(**args)
            print(f"Valid. {len(topics)} topics, {len(records)} sources")
            print(json.dumps(Counter(r["status"] for r in records), sort_keys=True))
        else:
            function = (
                registry.currency_state if action == "status" else getattr(registry, action.replace("-", "_"))
            )
            result = function(**args)
            if result is not None:
                print(result if isinstance(result, str) else json.dumps(result, indent=2))
    except HTTPError as error:
        parser.error(f"HTTP {error.code}")
    except (OSError, SubprocessError, ParseError, HTTPException) as error:
        parser.error(f"{type(error).__name__} during file or remote access")
    except (KeyError, ValueError, TypeError, IndexError, AttributeError, OverflowError, re.error) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
