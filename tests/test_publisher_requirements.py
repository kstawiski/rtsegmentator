"""The runners prepare the images and finish the masks in the way that the publisher of each model does."""
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN, POPEN = subprocess.run, subprocess.Popen
linux = pytest.mark.skipif(not hasattr(os, 'O_DIRECTORY'), reason='these models run on Linux')


def dispatch(tmp_path, monkeypatch, synthetic_ct, task, model):
    """Run one task. Programs of the application run as they are, and model() stands for every other command."""
    job = tmp_path / 'job'
    (job / 'output').mkdir(parents=True)
    (job / 'input').symlink_to(synthetic_ct)
    for name in ('MODEL', 'RUNTIME', 'SCRATCH'):
        monkeypatch.setenv(f'RTSEG_{name}_ROOT', str(tmp_path))
    monkeypatch.setenv('RTSEG_APP_ROOT', str(ROOT))
    monkeypatch.setattr(sys, 'argv', ['run_task.py', str(job), task])
    exported = {}

    class Process:
        pid = -1

        def __init__(self, command, **kwargs):
            if Path(command[1]).name == 'convert_validate_rtstruct.py':
                option = lambda name: command[command.index(name) + 1]
                exported.update(labels=json.loads(Path(option('--labels')).read_text()),
                                **{name: [np.asarray(nib.load(option(key)).dataobj), nib.load(option(key)).affine]
                                   for name, key in (('mask', '--prediction'), ('image', '--model-input'))})
                shutil.copyfile(next(synthetic_ct.iterdir()), option('--output'))
            elif command[0] == sys.executable and Path(command[1]).parent == ROOT:
                assert POPEN(command).wait() == 0
            else:
                model(command)

        def wait(self, timeout=None): return 0
        def poll(self): return 0

    monkeypatch.setattr(subprocess, 'Popen', Process)
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        monkeypatch.setattr(tempfile, 'tempdir', f'/proc/self/fd/{fd}')
        runpy.run_path(str(ROOT / 'run_task.py'), run_name='__main__')
    finally:
        os.close(fd)
    return exported


def run_smit(tmp_path, monkeypatch, model, program, prediction):
    """Run run_cerr_smit.py with a stand-in for the publisher's network that saves prediction(image)."""
    import run_cerr_smit
    source = tmp_path / 'source'
    source.mkdir()
    for name, text in program.items():
        (source / name).write_text(text)
    (tmp_path / 'model.pt').write_bytes(b'weights')
    image = np.arange(prediction.size, dtype=np.float32).reshape(prediction.shape) * 10
    nib.save(nib.Nifti1Image(image, np.eye(4)), tmp_path / 'input.nii.gz')
    seen = {}

    def run(command, **kwargs):
        if Path(command[1]).name == 'preprocess.py':
            return RUN(command, **kwargs)
        case = nib.load(tmp_path / 'work/input/case.nii.gz')
        seen['image'] = np.asarray(case.dataobj)
        nib.save(nib.Nifti1Image(prediction, case.affine), tmp_path / 'work/result/case.nii.gz')

    monkeypatch.setattr(run_cerr_smit.subprocess, 'run', run)
    monkeypatch.setattr(sys, 'argv', ['run_cerr_smit.py', '--model', model, '--source', str(source),
                                      '--checkpoint', str(tmp_path / 'model.pt'), '--input', str(tmp_path / 'input.nii.gz'),
                                      '--output', str(tmp_path / 'output.nii.gz'), '--work', str(tmp_path / 'work')])
    run_cerr_smit.main()
    return image, seen['image'], np.asarray(nib.load(tmp_path / 'output.nii.gz').dataobj)


def test_head_and_neck_nodule_model_gets_the_image_of_the_publishers_preprocessing(tmp_path, monkeypatch):
    preprocess = ('import sys, nibabel as nib, numpy as np\nfrom pathlib import Path\n'
                  'image = nib.load(sys.argv[1]); values = np.asarray(image.dataobj)\n'
                  'nib.save(nib.Nifti1Image(values / values.max(), image.affine), '
                  'Path(sys.argv[2]) / ("preproc_" + Path(sys.argv[1]).name))\n')
    program = {'preprocess.py': preprocess, 'run_segmentation.py': 'from monai.handlers.utils import from_engine\n'}
    image, seen, _ = run_smit(tmp_path, monkeypatch, 'MR_HN_Nodule_SMIT', program, np.zeros((4, 5, 6), np.uint8))
    assert np.allclose(seen, image / image.max())
