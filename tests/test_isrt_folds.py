"""Each ISRT fold must supply its own probability map."""
import configparser
import json
import os
import runpy
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not hasattr(os, "O_DIRECTORY"), reason="the ISRT models run on Linux")
def test_ct_fold_without_a_map_does_not_reuse_the_previous_one(tmp_path, monkeypatch):
    job, folds = tmp_path / 'job', []
    (job / 'input').mkdir(parents=True)
    image = nib.Nifti1Image(np.ones((8, 8, 8), np.uint8), np.eye(4))
    lungs = tmp_path / 'weights/raidionics/lymphnodes/CT_Lungs/hr'
    lungs.mkdir(parents=True)
    (lungs / 'model.onnx').write_bytes(b'network')
    (lungs / 'pre_processing.ini').write_text('[Training]\ndeep_supervision=False\n')

    class Process:
        pid = -1

        def __init__(self, cmd, **kwargs):
            script = Path(cmd[1]).name
            if script == 'dicom_series_to_nifti.py': nib.save(image, cmd[3])
            elif script == 'lungs.ini':
                # raidionicsseg up to 1.3 reads model.onnx, later versions read 0/model.onnx with deep supervision
                config = configparser.ConfigParser()
                config.read(cmd[1])
                model = Path(config['System']['model_folder'])
                assert (model / 'model.onnx').read_bytes() == (model / '0/model.onnx').read_bytes() == b'network'
                assert 'deep_supervision=True' in (model / 'pre_processing.ini').read_text()
                nib.save(image, Path(cmd[1]).parent / 'lungs/labels_Lungs.nii.gz')
            elif script == 'crop_to_mask.py':
                Path(cmd[4]).parent.mkdir(parents=True, exist_ok=True)
                nib.save(image, cmd[4])
            elif script == 'run.py':
                folds.append(cmd)
                output = Path(cmd[2].split('=', 1)[1]).parent / 'bundle/prediction_f1/case.nii.gz'
                if len(folds) == 1:  # the second fold ends without an error and without a result
                    output.parent.mkdir(parents=True)
                    nib.save(image, output)
            else: pytest.fail(f'continued without a map for fold 2: {json.dumps(list(map(str, cmd)))}')

        def wait(self, timeout=None): return 0
        def poll(self): return 0

    monkeypatch.setattr('subprocess.Popen', Process)
    monkeypatch.setenv('RTSEG_APP_ROOT', str(ROOT))
    for name in ('MODEL', 'RUNTIME', 'SCRATCH'):
        monkeypatch.setenv(f'RTSEG_{name}_ROOT', str(tmp_path))
    monkeypatch.setattr(sys, 'argv', ['run_task.py', str(job), 'isrt_ct_resunet'])
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        monkeypatch.setattr(tempfile, 'tempdir', f'/proc/self/fd/{fd}')
        with pytest.raises(SystemExit, match='fold 2 did not create its probability map'):
            runpy.run_path(str(ROOT / 'run_task.py'), run_name='__main__')
    finally:
        os.close(fd)
    assert len(folds) == 2
    assert 'deep_supervision=False' in (lungs / 'pre_processing.ini').read_text()  # the bundle is unchanged
