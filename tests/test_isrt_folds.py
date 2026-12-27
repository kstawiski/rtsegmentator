"""The CT models of ISRT and Raidionics: folds, whole image, and a network folder that every raidionicsseg reads."""
import configparser
import json
import os
import runpy
import shutil
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
IMAGE = nib.Nifti1Image(np.ones((8, 8, 8), np.uint8), np.eye(4))
pytestmark = pytest.mark.skipif(not hasattr(os, "O_DIRECTORY"), reason="these models run on Linux")


def run_task(tmp_path, monkeypatch, task, program, models=None):
    """Run the task until program(script, command) raises or the task ends itself."""
    job = tmp_path / 'job'
    (job / 'input').mkdir(parents=True)

    class Process:
        pid = -1

        def __init__(self, cmd, **kwargs):
            if Path(cmd[1]).name == 'dicom_series_to_nifti.py': nib.save(IMAGE, cmd[3])
            elif Path(cmd[1]).name == 'reorient_nifti.py': shutil.copyfile(cmd[2], cmd[3])
            else: program(Path(cmd[1]).name, cmd)

        def wait(self, timeout=None): return 0
        def poll(self): return 0

    monkeypatch.setattr('subprocess.Popen', Process)
    monkeypatch.setenv('RTSEG_APP_ROOT', str(ROOT))
    for name in ('MODEL', 'RUNTIME', 'SCRATCH'):
        monkeypatch.setenv(f'RTSEG_{name}_ROOT', str(tmp_path))
    if models: monkeypatch.setenv('RTSEG_MODEL_ROOT', models)
    monkeypatch.setattr(sys, 'argv', ['run_task.py', str(job), task])
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        monkeypatch.setattr(tempfile, 'tempdir', f'/proc/self/fd/{fd}')
        runpy.run_path(str(ROOT / 'run_task.py'), run_name='__main__')
    finally:
        os.close(fd)


def weights(tmp_path, folds):
    folder = tmp_path / 'weights/isrt/CT_only/ResUNet'
    folder.mkdir(parents=True)
    for fold in folds: (folder / f'model_{fold}.pt').write_bytes(b'weights')


def test_ct_fold_without_a_map_does_not_reuse_the_previous_one(tmp_path, monkeypatch):
    weights(tmp_path, (1, 2, 3))
    folds = []

    def program(script, cmd):
        assert script == 'run.py', f'continued without a map for fold 2: {json.dumps(list(map(str, cmd)))}'
        folds.append(cmd)
        work = Path(cmd[2].split('=', 1)[1]).parent
        case, = json.loads((work / 'input/datalist.json').read_text())['testing']
        # The network gets the whole image of the series. A crop to the lungs would cut nodes of the neck and abdomen.
        assert nib.load(work / 'input' / case['image']).shape == IMAGE.shape
        assert (work / 'bundle/ckpt_f1/model.pt').read_bytes() == b'weights'
        if len(folds) == 1:  # the second fold ends without an error and without a result
            (work / 'bundle/prediction_f1').mkdir(parents=True)
            nib.save(IMAGE, work / 'bundle/prediction_f1' / case['image'])

    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match='fold 2 did not create its probability map'):
        run_task(tmp_path, monkeypatch, 'isrt_ct_resunet', program, models='.')  # Also with a relative folder.
    assert len(folds) == 2


def test_ct_fold_without_its_weights_stops(tmp_path, monkeypatch):
    # The program of the publisher only warns and goes on with an untrained network.
    weights(tmp_path, (1, 3))
    folds = []

    def program(script, cmd):
        assert script == 'run.py'
        folds.append(cmd)
        work = Path(cmd[2].split('=', 1)[1]).parent
        (work / 'bundle/prediction_f1').mkdir(parents=True)
        nib.save(IMAGE, work / 'bundle/prediction_f1/case_0000.nii.gz')

    with pytest.raises(SystemExit, match='weights/isrt/CT_only/ResUNet/model_2.pt is missing'):
        run_task(tmp_path, monkeypatch, 'isrt_ct_resunet', program)
    assert len(folds) == 1


def test_raidionics_gets_a_network_folder_that_every_version_reads(tmp_path, monkeypatch):
    lungs = tmp_path / 'weights/raidionics/lymphnodes/CT_Lungs/hr'
    lungs.mkdir(parents=True)
    (lungs / 'model.onnx').write_bytes(b'network')
    (lungs / 'pre_processing.ini').write_text('[Training]\ndeep_supervision=False\n')
    seen = []

    def program(script, cmd):
        # raidionicsseg up to 1.3 reads model.onnx, later versions read 0/model.onnx with deep supervision
        config = configparser.ConfigParser()
        config.read(cmd[1])
        model = Path(config['System']['model_folder'])
        assert (model / 'model.onnx').read_bytes() == (model / '0/model.onnx').read_bytes() == b'network'
        assert 'deep_supervision=True' in (model / 'pre_processing.ini').read_text()
        seen.append(script)

    with pytest.raises(SystemExit, match='lung prerequisite did not create its expected mask'):
        run_task(tmp_path, monkeypatch, 'raidionics_mediastinal_lymphnodes', program)
    assert seen == ['lungs.ini']
    assert 'deep_supervision=False' in (lungs / 'pre_processing.ini').read_text()  # the bundle is unchanged
