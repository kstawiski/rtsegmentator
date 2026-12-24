"""Stand-ins for uv, nvidia-smi and the new environment's Python: argv is (program, folder with plan.json, arguments)."""
import json
import os
import sys
import time
from pathlib import Path

program, folder, *arguments = sys.argv[1:]
folder = Path(folder)
plan = json.loads((folder / "plan.json").read_text())
with open(folder / "calls.jsonl", "a") as stream:
    stream.write(json.dumps({"program": program, "arguments": arguments, "environment": dict(os.environ)}) + "\n")
WINDOWS = sys.platform == "win32"


def act(step):
    """Fail or hang where the test says so."""
    if step in plan.get("hang", []):
        time.sleep(60)
    if step in plan.get("fail", {}):
        print(plan["fail"][step])
        sys.exit(2)


if program == "nvidia-smi":
    if plan.get("smi") is None:
        sys.exit(9)
    fields = arguments[0].split("=")[1].split(",")
    if "compute_cap" in fields and plan.get("old_smi"):
        print('Field "compute_cap" is not a valid field to query.')
        sys.exit(2)
    for card in plan["smi"]:
        print(", ".join(str(value) for value in card[:len(fields)]))
elif program == "uv" and arguments[:2] == ["python", "install"]:
    act("python")
    base = Path(os.environ["UV_PYTHON_INSTALL_DIR"]) / arguments[-1] / ("python.exe" if WINDOWS else "bin/python3")
    base.parent.mkdir(parents=True)
    base.touch()
elif program == "uv" and arguments[0] == "venv":
    act("venv")
    python = Path(arguments[-1]) / ("Scripts/python.exe" if WINDOWS else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
elif program == "uv" and arguments[:2] == ["pip", "install"]:
    packages = Path(arguments[arguments.index("--python") + 1]).parents[1] / (
        "Lib/site-packages" if WINDOWS else "lib/python3.12/site-packages")
    (packages / "torch/lib").mkdir(parents=True)
    (packages / "totalsegmentator").mkdir()
    act("pip")
    (packages / "torch/lib/dnnl.lib").write_text("static library")
    (packages / "totalsegmentator/python_api.py").write_text(
        'def convert_device_to_string(device):\n    if hasattr(device, "type"):\n'
        '        if device.type == "cuda":\n            return "gpu"\n        else:\n            return device.type\n')
elif program == "python":
    act("check")
    print("a warning of some package")
    print(json.dumps({"torch": "2.8.0", "totalsegmentator": arguments[-1], "device": arguments[-2], "name": None,
                      "problem": plan.get("problem")}))
else:
    sys.exit(f"unexpected: {program} {arguments}")
