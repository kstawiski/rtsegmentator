"""The runners prepare the images and finish the masks in the way that the publisher of each model does."""
import importlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest import mock

import nibabel as nib
import numpy as np
import pydicom
import pytest

import model_preflight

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


@linux
@pytest.mark.parametrize('task', ['myeloma_spine_verse20_early_ct', 'myeloma_spine_verse20_stable_ct',
                                  'myeloma_spine_verse20_mm_ct'])
def test_spine_models_get_ras_storage_and_labels_return_to_the_image(tmp_path, monkeypatch, synthetic_ct, task):
    seen = []

    def model(command):
        option = lambda name: Path(command[command.index(name) + 1])
        image = nib.load(option('--input-dir') / 'case_0000.nii.gz')
        seen.append(''.join(nib.aff2axcodes(image.affine)))
        mask = np.zeros(image.shape, np.uint8)
        mask[1, 2, 3] = 5
        nib.save(nib.Nifti1Image(mask, image.affine), option('--output-dir') / 'case.nii.gz')
        option('--labels').write_text('{"5": "Vertebra"}')

    exported = dispatch(tmp_path, monkeypatch, synthetic_ct, task, model)
    assert seen == ['RAS']
    assert np.allclose(exported['mask'][1], exported['image'][1])
    assert np.argwhere(exported['mask'][0] == 5).tolist() == [[30, 29, 3]]  # 32 x 32 pixels, L,P,S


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
    assert 'sources/cerr/MR_HN_Nodule_SMIT/preprocess.py' in model_preflight.REQUIREMENTS['cerr_mr_hn_nodule_smit']


def test_rectal_tumour_is_one_part_without_holes(tmp_path, monkeypatch):
    prediction = np.zeros((12, 12, 6), np.uint8)
    prediction[1:8, 1:8, 1:5] = 1
    prediction[3, 3, 3] = 0       # a hole
    prediction[8, 8, 5] = 1       # touches the tumour at a corner only
    prediction[10:, 10:, 0] = 1   # a second part
    program = {'run_segmentation_rectum.py':
               "args.pretrained_model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model_final.pt')"}
    _, _, result = run_smit(tmp_path, monkeypatch, 'MR_Rectum_GTV_SMIT', program, prediction)
    assert result[3, 3, 3] == result[8, 8, 5] == 1 and not result[10:, 10:].any()
    assert result.sum() == prediction.sum() + 1 - 4


@pytest.mark.parametrize('size', [(400, 512), (512, 512), (640, 555)])
def test_lung_organ_model_gets_512_pixels_and_its_labels_return(tmp_path, monkeypatch, size):
    import run_cerr_legacy
    source, weights = tmp_path / 'source/model_wrapper', tmp_path / 'weights.pth'
    source.mkdir(parents=True)
    weights.write_bytes(b'weights')
    (source / 'run_inference_nii.py').write_text('    model.load_state_dict(torch.load(modelWeightsPath))\n')
    affine = np.diag([-0.9, -0.9, 3, 1])
    x, y = size[0] // 2, size[1] // 2
    image = np.full((*size, 4), -1000, np.int16)
    image[x, y, 2] = 700
    (tmp_path / 'input').mkdir()
    nib.save(nib.Nifti1Image(image, affine), tmp_path / 'input/case_0000.nii.gz')

    def run(command, cwd, **kwargs):
        program = (cwd / 'model_wrapper/run_inference_nii.py').read_text()
        assert 'map_location=device' in program and 'eval()' not in program  # the publisher stays in training mode
        path, = Path(command[-2]).iterdir()
        seen = nib.load(path)
        values = np.asarray(seen.dataobj)
        assert values.shape == (512, 512, 4) and values.min() == -1000
        labels = np.zeros(values.shape, np.uint8)
        (a, b, c), = np.argwhere(values == 700)
        labels[a, b, c - 1:c + 1] = 3
        labels[a + 60, b, c] = 3    # a second part of the heart
        labels[a, b + 20, 0:3] = 1
        nib.save(nib.Nifti1Image(labels, seen.affine), Path(command[-1]) / 'case.nii.gz')

    monkeypatch.setattr(run_cerr_legacy.subprocess, 'run', run)
    run_cerr_legacy.run_lung_mrrn(tmp_path / 'source', weights, tmp_path / 'input', tmp_path / 'output', tmp_path)
    result, = (tmp_path / 'output').iterdir()
    result = nib.load(result)
    assert np.allclose(result.affine, affine)
    assert np.argwhere(np.asarray(result.dataobj) == 3).tolist() == [[x, y, 1], [x, y, 2]]
    assert np.argwhere(np.asarray(result.dataobj) == 1).tolist() == [[x, y + 20, z] for z in range(3)]


@linux
def test_cardiac_cine_model_averages_the_2d_and_3d_networks(tmp_path, monkeypatch, synthetic_ct):
    for configuration in ('2d', '3d_fullres'):
        (tmp_path / 'weights/nnunet-v1/model-zoo' / configuration / 'Task114_heart_MNMs').mkdir(parents=True)
    predicted, averaged = [], []

    def model(command):
        option = lambda name: command[command.index(name) + 1]
        image = nib.load(tmp_path / 'job/external/mnms_cardiac_cine_mr/input/case_0000.nii.gz')
        Path(option('-o')).mkdir(exist_ok=True)
        nib.save(nib.Nifti1Image(np.ones(image.shape, np.uint8), image.affine), Path(option('-o')) / 'case.nii.gz')
        if Path(command[0]).name == 'nnUNet_ensemble':
            averaged.extend(command[command.index('-f') + 1:command.index('-o')])
        else:
            assert '--save_npz' in command
            predicted.append((option('-m'), option('-o')))

    dispatch(tmp_path, monkeypatch, synthetic_ct, 'mnms_cardiac_cine_mr', model)
    assert [name for name, _ in predicted] == ['2d', '3d_fullres']
    assert averaged == [folder for _, folder in predicted]


@linux
def test_lung_tumour_model_uses_the_preparation_of_the_publisher(tmp_path, monkeypatch, synthetic_ct):
    sources = []

    def model(command):
        option = lambda name: Path(command[command.index(name) + 1])
        if '--source' in command:
            sources.append(option('--source').relative_to(tmp_path) / 'lungtumormask/dataprocessing.py')
        path = option('--output') if '--output' in command else Path(command[2])
        image = nib.load(tmp_path / 'job/external/lungtumormask_ct/input.nii.gz')
        nib.save(nib.Nifti1Image(np.ones(image.shape, np.uint8), image.affine), path)

    dispatch(tmp_path, monkeypatch, synthetic_ct, 'lungtumormask_ct', model)
    assert len(sources) == 1 and sources[0].as_posix() in model_preflight.REQUIREMENTS['lungtumormask_ct']


def test_lung_tumour_model_does_not_call_a_ct_without_lungs_clear(tmp_path, monkeypatch):
    torch = mock.MagicMock()
    torch.nn.Module = object
    modules = ['monai', 'monai.transforms', 'monai.networks', 'monai.networks.blocks', 'monai.networks.layers',
               'monai.networks.layers.factories', 'monai.networks.layers.simplelayers']
    for name in modules: monkeypatch.setitem(sys.modules, name, mock.MagicMock())
    monkeypatch.setitem(sys.modules, 'torch', torch)
    monkeypatch.delitem(sys.modules, 'run_lungtumormask', raising=False)
    runner = importlib.import_module('run_lungtumormask')
    monkeypatch.delitem(sys.modules, 'run_lungtumormask')
    publisher = SimpleNamespace(calculate_extremes=lambda mask, label: [(4, 0), (4, 0), (4, 0)])
    monkeypatch.setattr(runner, 'publisher_functions', lambda source: publisher)
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.uint8), np.eye(4)), tmp_path / 'empty.nii.gz')
    empty = str(tmp_path / 'empty.nii.gz')
    monkeypatch.setattr(sys, 'argv', ['run_lungtumormask.py', '--input', empty, '--lung-mask', empty, '--checkpoint', 'x',
                                      '--source', 'x', '--output', str(tmp_path / 'result.nii.gz')])
    with pytest.raises(SystemExit, match='No lung was found'):
        runner.main()
    assert not (tmp_path / 'result.nii.gz').exists()


def test_pelvic_mr_model_uses_the_class_names_of_the_publisher():
    labels = json.loads((ROOT / 'catalog/mrannotator.json').read_text())['mrannotator_pelvis_prostate_mr']['labels']
    assert labels == {'1': 'Femora_Upper', '2': 'Bone_Pelvic', '3': 'Sacrum', '4': 'Prostate'}


def test_head_and_neck_ct_model_names_the_organs_that_it_draws():
    labels = json.loads((ROOT / 'catalog/cerr.json').read_text())['cerr_ct_hn_smit']['labels']
    assert list(labels) == [str(value) for value in range(1, 17)]
    assert [labels[key] for key in ('2', '3', '4', '5')] == ['Parotid_L', 'Parotid_R', 'Glnd_Submand_L', 'Glnd_Submand_R']
    # The publisher's notebook says cord, lateral pterygoid and thyroid cartilage. The contours show these organs instead.
    assert [labels[key] for key in ('8', '9', '10', '13')] == ['SpinalCanal', 'Pterygoid_Med_L', 'Pterygoid_Med_R', 'Glnd_Thyroid']


@linux
@pytest.mark.parametrize('sagittal', [False, True])
@pytest.mark.parametrize('task', ['pediatric_thoracic_lymphoma', 'isrt_ct_resunet', 'isrt_ct_segresnet', 'isrt_ct_swinunetr'])
def test_lymphoma_networks_get_the_whole_ct_with_the_slices_last(tmp_path, monkeypatch, synthetic_ct, task, sagittal):
    if sagittal:
        for path in synthetic_ct.iterdir():
            slice_ = pydicom.dcmread(path)
            slice_.ImageOrientationPatient = [0, 1, 0, 0, 0, -1]
            slice_.ImagePositionPatient = [2 * (slice_.InstanceNumber - 1), 0, 0]
            slice_.save_as(path)
    (tmp_path / 'weights/lymphoma/results/nnUNet/3d_fullres/Task066_Lymphoma').mkdir(parents=True)
    for name in model_preflight.REQUIREMENTS[task]:
        if name.endswith('.pt'):
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).touch()

    def model(command):  # a command of the lung model would fail here
        if task == 'pediatric_thoracic_lymphoma':
            assert Path(command[0]).name == 'nnUNet_predict'
            option = lambda name: Path(command[command.index(name) + 1])
            source, target = option('-i') / 'case_0000.nii.gz', option('-o') / 'case.nii.gz'
        else:
            config = Path(command[2].split('=', 1)[1]).read_text()
            assert '\nresample: true\nresample_resolution: [1.0, 1.0, 2.5]\n' in config  # the publisher's README, "Preprocessing"
            assert "sw_batch_size: 4, overlap: 0.625, mode: gaussian" in config
            folder = lambda name: Path(re.search(rf'^{name}: (.*)$', config, re.M)[1])
            source = folder('dataroot') / 'case_0000.nii.gz'
            target = folder('bundle_root') / 'prediction_f1/case_0000.nii.gz'
            target.parent.mkdir()
        image = nib.load(source)
        assert ''.join(nib.aff2axcodes(image.affine)) == 'LPS'
        assert image.shape == ((12, 32, 32) if sagittal else (32, 32, 12))
        nib.save(nib.Nifti1Image((image.get_fdata() >= 6).astype(np.float32), image.affine), target)

    exported = dispatch(tmp_path, monkeypatch, synthetic_ct, task, model)
    assert np.array_equal(exported['mask'][0], exported['image'][0] >= 6) and exported['mask'][0].any()
    assert np.allclose(exported['mask'][1], exported['image'][1])
    assert not any('raidionics' in name for name in model_preflight.REQUIREMENTS[task])
