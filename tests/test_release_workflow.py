"""The shell steps of .github/workflows/release.yml with a stand-in for the GitHub CLI."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="GitHub runs these steps on Linux")
ROOT = Path(__file__).parents[1]
JOBS = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8"))["jobs"]
FILES = [f"RTsegmentator-1.3.0-{kind}" for kind in ("macos-arm64.dmg", "macos-x64.dmg", "windows-x64-portable.zip", "windows-x64-setup.exe")]
# Keeps the releases in releases.json and answers like gh 2.103 for the calls of the workflow.
GH = r'''
import json, os, sys
from pathlib import Path
arguments, store = sys.argv[1:], Path(os.environ["STORE"])
releases = json.loads(store.read_text())
with open(os.environ["CALLS"], "a") as calls:
    calls.write(" ".join(arguments) + "\n")
if os.environ.get("BROKEN"):
    sys.exit("HTTP 502: Bad Gateway")
if arguments[1] == "list":
    print("\n".join(tag for tag, release in releases.items() if not release["draft"]))
    sys.exit()
action, tag = arguments[1:3]
if action == "create":
    assert tag not in releases and "--draft" in arguments
    releases[tag] = {"draft": True, "files": {}}
elif tag not in releases:
    sys.exit("release not found")
elif action == "edit":
    releases[tag]["draft"] &= "--draft=false" not in arguments
elif action == "download":
    Path("SHA256SUMS.txt").write_text(releases[tag]["sums"])
elif "isDraft" in arguments:
    print(json.dumps(releases[tag]["draft"]))
else:
    print("\n".join(f"{digest}  {name}" for name, digest in releases[tag]["files"].items()))
store.write_text(json.dumps(releases))
'''
DOCKER = '''#!/bin/sh
echo "$@" >> "$CALLS"
if [ "$3" = inspect ]; then echo "$DIGEST"; fi
'''


@pytest.fixture
def step(tmp_path):
    """Runs one step of the workflow as GitHub does and returns the calls of gh and docker."""
    (tmp_path / "bin").mkdir()
    for name, text in {"gh": f"#!{sys.executable}{GH}", "docker": DOCKER}.items():
        (tmp_path / "bin" / name).write_text(text)
        (tmp_path / "bin" / name).chmod(0o755)
    (tmp_path / "release-title.txt").write_text("RTsegmentator 1.3.0\n")

    def run(job, name, releases=None, code=0, **environment):
        if releases is not None:
            (tmp_path / "releases.json").write_text(json.dumps(releases))
        (tmp_path / "calls.txt").write_text("")
        script = next(step["run"] for step in JOBS[job]["steps"] if step.get("name") == name)
        done = subprocess.run(["bash", "-e", "-c", script], cwd=tmp_path, capture_output=True, text=True, env={
            **os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "STORE": str(tmp_path / "releases.json"),
            "CALLS": str(tmp_path / "calls.txt"), "TAG": "v1.3.0", "COMMIT": "the-commit", "IMAGE": "image", "DIGEST": "sha256:1",
            **environment})
        assert done.returncode == code, done.stdout + done.stderr
        return (tmp_path / "calls.txt").read_text().splitlines()
    return run


def released(files=FILES, **values):
    sums = {name: hashlib.sha256(name.encode()).hexdigest() for name in FILES}
    return {"files": {**{name: sums[name] for name in files}, "SHA256SUMS.txt": "0"},
            "sums": "".join(f"{digest}  {name}\n" for name, digest in sums.items()), "draft": True, **values}


def test_a_run_makes_a_draft_and_continues_with_it(step):
    details = "--target the-commit --title RTsegmentator 1.3.0 --notes-file release-notes.md"
    assert step("draft", "Draft the release", {})[1:] == [f"release create v1.3.0 --draft {details}"]
    assert step("draft", "Draft the release")[1:] == [f"release edit v1.3.0 {details}"]


def test_a_repeated_run_leaves_a_public_release_public(step):
    assert len(step("draft", "Draft the release", {"v1.3.0": released(draft=False)})) == 1


def test_a_failure_of_github_does_not_look_like_a_missing_release(step):
    assert len(step("draft", "Draft the release", {}, code=1, BROKEN="1")) == 1


def test_the_release_waits_for_every_file(step):
    name = "Compare the attached files with their checksums"
    step("publish", name, {"v1.3.0": released()})
    step("publish", name, {"v1.3.0": released(FILES[1:])}, code=1)
    changed = released()
    changed["files"][FILES[0]] = "0" * 64
    step("publish", name, {"v1.3.0": changed}, code=1)


@pytest.mark.parametrize("public, latest, moved", [
    ([], "true", ["1.3", "latest"]),
    (["v1.2.0", "v1.3.0"], "true", ["1.3", "latest"]),
    (["v1.2.9", "v1.3.2", "v1.10.0"], "false", []),
    (["v1.10.0"], "false", ["1.3"]),
])
def test_only_the_newest_version_becomes_the_latest(step, public, latest, moved):
    releases = {"v1.3.0": released(), **{tag: released(draft=False) for tag in public}}
    assert step("publish", "Publish the release", releases)[-1] == f"release edit v1.3.0 --draft=false --latest={latest}"
    calls = step("publish", "Move the other tags of the image")
    assert [call.split()[4] for call in calls if " create " in call] == [f"image:{name}" for name in moved]


def test_the_release_becomes_public_last():
    assert set(JOBS["publish"]["needs"]) == {"draft", "desktop", "image"}
    assert [name for name, job in JOBS.items() if "--draft=false" in str(job)] == ["publish"]
