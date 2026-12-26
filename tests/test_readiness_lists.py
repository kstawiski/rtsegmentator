"""The readiness check names the files that the runners open."""
import ast
import json
import os
from pathlib import Path
import shutil
import sys

import pytest

import model_preflight
from structure_labels import repo_label_path, spec_labels
from test_readonly_bundle import mirror_function

ROOT = Path(__file__).parents[1]
HD_BET_CHECKPOINT = "hd-bet_params/release_2.0.0/fold_all/checkpoint_final.pth"


def put(root, name):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def install(root, task):
    """Put every file on the list of the task into the folder, with two folders where the list says "*/"."""
    return [put(root, name.replace("[1-9]*", "1").replace("*", fold)) for name in model_preflight.REQUIREMENTS[task] if not name.startswith("@")
            for fold in ("01" if "*/" in name and "site-packages" not in name else "0")]


def dispatch(root, task, test, run, **names):
    branch = next(node for node in ast.walk(ast.parse((ROOT / "run_task.py").read_text(encoding="utf-8")))
                  if isinstance(node, ast.If) and ast.unparse(node.test) == test)
    job = root / "job"
    (job / "input").mkdir(parents=True)
    exec(compile(ast.Module(body=branch.body, type_ignores=[]), "run_task.py", "exec"), dict(
        job=job, task=task, output=job / "output.dcm", APP_ROOT=ROOT, MODEL_ROOT=root, RUNTIME_ROOT=root, NODAL_AUDIT=False,
        os=os, sys=sys, shutil=shutil, json=json, Path=Path, run=run, writable_mirror=mirror_function(),
        repo_label_path=repo_label_path, spec_labels=spec_labels, **names))


def test_every_folder_that_matches_a_pattern_has_to_be_complete(tmp_path):
    pattern = "weights/model/fold_*/checkpoint_final.pth"
    assert model_preflight.absent(tmp_path, pattern) == [pattern]
    (tmp_path / "weights/model/fold_0").mkdir(parents=True)
    assert model_preflight.absent(tmp_path, pattern) == ["weights/model/fold_0/checkpoint_final.pth"]
    put(tmp_path, "weights/model/fold_0/checkpoint_final.pth")
    put(tmp_path, "weights/model/fold_notes.txt")
    assert model_preflight.absent(tmp_path, pattern) == []
    (tmp_path / "weights/model/fold_1").mkdir()
    assert model_preflight.absent(tmp_path, pattern) == ["weights/model/fold_1/checkpoint_final.pth"]


@pytest.mark.parametrize("task", ["hnlnl_2d3d", "lnsegfm_nnunet", "lnsegfm_resenc_m", "lnsegfm_resenc_l", "lnsegfm_swinunetr",
                                  "lnq_mediastinal_v1", "nnunetv1_spleen", "moose_clin_ct_organs",
                                  "rano2_assist_t1c_mr", "hd_bet_mr", "antspynet_dkt_t1", "sct_lesion_ms", "siam_v3_head_mr_ct",
                                  "bamf_breast_tumor_mr", "lung_five_region_mr", "dbdmp_lnq"])
def test_a_model_is_not_ready_without_one_of_its_files(tmp_path, monkeypatch, task):
    monkeypatch.setattr(model_preflight, "MODEL_ROOT", tmp_path)
    monkeypatch.setattr(model_preflight, "RUNTIME_ROOT", tmp_path)
    files = install(tmp_path, task)
    report = model_preflight.audit_tasks([task])[task]
    assert report["ready"], report["missing"]
    for path in files:
        path.unlink()
        report = model_preflight.audit_tasks([task])[task]
        name = "moosez-4." if "site-packages" in path.parts else path.relative_to(tmp_path).as_posix()
        assert not report["ready"] and name in " ".join(report["missing"])
        path.touch()


def test_moose_4_0_0_is_not_ready(tmp_path, monkeypatch):
    """run_moose.py refuses it."""
    monkeypatch.setattr(model_preflight, "MODEL_ROOT", tmp_path)
    monkeypatch.setattr(model_preflight, "RUNTIME_ROOT", tmp_path)
    program = next(path for path in install(tmp_path, "moose_clin_ct_organs") if path.name == "moosez-4.0.1.dist-info")
    assert model_preflight.audit_tasks(["moose_clin_ct_organs"])["moose_clin_ct_organs"]["ready"]
    program.rename(program.with_name("moosez-4.0.0.dist-info"))
    assert not model_preflight.audit_tasks(["moose_clin_ct_organs"])["moose_clin_ct_organs"]["ready"]


@pytest.mark.parametrize("folder, ready", [("hr", True), ("hr/0", True), ("other", False)])
def test_both_layouts_of_the_raidionics_archives_are_accepted(tmp_path, monkeypatch, folder, ready):
    task = "raidionics_mediastinal_lymphnodes"
    monkeypatch.setattr(model_preflight, "MODEL_ROOT", tmp_path)
    monkeypatch.setattr(model_preflight, "RUNTIME_ROOT", tmp_path)
    for path in install(tmp_path, task):
        if path.name == "model.onnx":
            path.unlink()
            put(path.parents[1], f"{folder}/model.onnx")
    assert model_preflight.audit_tasks([task])[task]["ready"] is ready


@pytest.mark.skipif(os.name == "nt", reason="nnU-Net 1 runs in its own Linux environment")
def test_the_nnunet_v1_runner_uses_the_folder_on_the_list(tmp_path):
    tasks = json.loads((ROOT / "catalog/nnunet-v1.json").read_text(encoding="utf-8"))
    checked = []
    for task, spec in tasks.items():
        root = tmp_path / task
        install(root, task)
        def run(command, env=None):
            if command[0].endswith("nnUNet_predict"):
                configuration = command[command.index("-m") + 1]
                model = Path(env["RESULTS_FOLDER"], "nnUNet", configuration, spec["task"],
                             f"{spec['trainer']}__{spec['plans']}")
                assert (model / "plans.pkl").is_file() and (model / "fold_0/model_final_checkpoint.model").is_file()
                checked.append((task, configuration))
        dispatch(root, task, "task in NNUNET_V1_TASKS", run, NNUNET_V1_TASKS=tasks)
    assert checked == [(task, configuration) for task, spec in tasks.items()
                       for configuration in spec.get("ensemble", [spec["configuration"]])]


@pytest.mark.parametrize("task", ["hd_bet_mr", "rano2_assist_t1c_mr"])
def test_hd_bet_finds_its_parameters_and_does_not_download_them(tmp_path, task):
    homes = []
    def run(command, env=None):
        if any(Path(part).name == "hd-bet" for part in command):
            homes.append(Path(env["HOME"]))
            put(tmp_path, f"job/external/{task}/brain_bet.nii.gz")
    dispatch(tmp_path, task, f"task == '{task}'", run, INLINE_LABELS={task: {}})
    home, = homes
    assert f"{home.relative_to(tmp_path).as_posix()}/{HD_BET_CHECKPOINT}" in model_preflight.REQUIREMENTS[task]
