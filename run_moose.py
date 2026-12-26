#!/usr/bin/env python3
"""Run one MOOSE model and export its checkpoint-owned label mapping."""

from structure_labels import dataset_labels

import argparse
import json
import os
from importlib.metadata import version
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-root", required=True)
    args = parser.parse_args()

    if tuple(int(number) for number in version("moosez").split(".")[:3]) < (4, 0, 1):
        raise SystemExit("MOOSE needs moosez 4.0.1. Version 3 exchanges the left and right lung lobes")
    os.environ["MOOSE_MODELS_DIR"] = args.model_root  # Read when moosez is imported.
    # nnU-Net 2.9.0 turns expandable segments on when neither variable is set. Virtual GPUs do not support them.
    if not {"PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"} & os.environ.keys():
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"
    from moosez import models, moose

    # MOOSE deletes a model folder without its own version file and downloads it again. The files of the
    # model bundle are already verified, so use them as they are.
    models.Model._Model__download = lambda self, output_manager: None
    outputs, used_models = moose(
        args.input, args.model, output_dir=str(Path(args.output).parent), accelerator="cuda"
    )
    if len(outputs) != 1 or len(used_models) != 1:
        raise SystemExit(f"MOOSE returned {len(outputs)} outputs for one requested model")

    produced = Path(outputs[0])
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    produced.replace(destination)

    labels = dataset_labels(used_models[0].dataset.get("labels", {}))
    Path(args.labels).write_text(json.dumps(labels, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
