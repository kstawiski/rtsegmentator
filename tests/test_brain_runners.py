"""The brain models get their image as the publishers prepare it. run_task.py runs whole; only the model is replaced."""
import os
from pathlib import Path
import subprocess
import sys

import nibabel as nib
import numpy as np
import pydicom
import pytest

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(os.name == 'nt', reason='These models run in their own Linux environments')
STORAGE = {'axial': 'LPS', 'coronal': 'LIP', 'sagittal': 'PIR'}


def program(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!{sys.executable}\nimport json, sys\nfrom pathlib import Path\nimport nibabel as nib\nimport numpy as np\n{text}')
    path.chmod(0o755)


def interpreter(path):
    path.parent.mkdir(parents=True)
    path.write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n')
    path.chmod(0o755)


def head(tmp_path, plane, modality='MR', step=(2, 2, 2)):
    """A series with one bright box in the upper left front part of the head; its corners in patient millimetres."""
    data = np.full((24, 28, 32), 20, np.int16)  # R, A, S
    data[4:9, 15:22, 20:26] = 60
    affine = np.diag([*step, 1.0])
    affine[:3, 3] = [-20, -30, -15]
    image = nib.Nifti1Image(data, affine)
    wanted = nib.orientations.axcodes2ornt(STORAGE[plane])
    image = image.as_reoriented(nib.orientations.ornt_transform(nib.orientations.io_orientation(affine), wanted))
    source = tmp_path / 'head.nii.gz'
    nib.save(image, source)
    subprocess.run([sys.executable, str(ROOT / 'nifti_to_reference_dicom.py'), str(source), str(tmp_path / 'job/input'),
                    '--modality', modality, '--preserve-storage'], check=True, capture_output=True)
    corners = nib.affines.apply_affine(affine, [[4, 15, 20], [8, 21, 25]]) * [-1, -1, 1]
    return np.sort(corners, axis=0)


def run_task(tmp_path, task):
    env = {**os.environ, 'RTSEG_APP_ROOT': str(ROOT), 'RTSEG_MODEL_ROOT': str(tmp_path / 'models'),
           'RTSEG_RUNTIME_ROOT': str(tmp_path / 'runtimes')}
    env.pop('RTSEG_SCRATCH_ROOT', None)
    result = subprocess.run([sys.executable, str(ROOT / 'run_task.py'), str(tmp_path / 'job'), task],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return pydicom.dcmread(tmp_path / f'job/output/{task}_RTSTRUCT.dcm')


def box(rtstruct):
    points = [np.reshape(np.asarray(c.ContourData, float), (-1, 3))
              for roi in rtstruct.ROIContourSequence for c in roi.ContourSequence]
    points = np.concatenate(points)
    return np.array([points.min(0), points.max(0)])


@pytest.mark.parametrize('plane', sorted(STORAGE))
def test_brainstem_model_gets_ras_storage_and_the_result_returns_to_the_series(tmp_path, plane):
    # The publisher: "axes orientation - has to be RAS+ or LAS+, otherwise will be reoriented to RAS+".
    expected = head(tmp_path, plane)
    (tmp_path / 'models/weights/nnunet-v1/model-zoo/3d_fullres/Task600_Brainstem').mkdir(parents=True)
    program(tmp_path / 'runtimes/envs/nnunet-v1/bin/nnUNet_predict', '''
image = nib.load(Path(sys.argv[sys.argv.index('-i') + 1]) / 'case_0000.nii.gz')
if nib.aff2axcodes(image.affine) != ('R', 'A', 'S'): sys.exit(f'stored as {nib.aff2axcodes(image.affine)}')
labels = (np.asarray(image.dataobj) > 40).astype(np.uint8)
nib.save(nib.Nifti1Image(labels, image.affine), Path(sys.argv[sys.argv.index('-o') + 1]) / 'case.nii.gz')
''')
    found = box(run_task(tmp_path, 'mars_brainstem_t1_mr'))
    assert np.abs(found - expected).max() <= 1.01  # contours run along the voxel edges


def test_rano_model_gets_its_atlas_registration(tmp_path):
    # Its transforms neither resample nor reorient; run_inference.md: "if a test image is NOT registered, the reg
    # argument needs to be set to true". The program brings the labels back to the image itself.
    expected = head(tmp_path, 'sagittal')
    program(tmp_path / 'runtimes/envs/segmentation-modern/bin/hd-bet', '''
import shutil
shutil.copyfile(sys.argv[sys.argv.index('-i') + 1], sys.argv[sys.argv.index('-o') + 1])
''')
    interpreter(tmp_path / 'runtimes/envs/rano2/bin/python')
    program(tmp_path / 'models/sources/rano2.0-assist/dynunet_pipeline/src/inference.py', '''
if '--reg' not in sys.argv or '--no-reg' in sys.argv or '--input_is_bet' not in sys.argv: sys.exit(f'no registration: {sys.argv}')
case, = json.loads(Path(sys.argv[sys.argv.index('--inference_files_path') + 1]).read_text())
image = nib.load(case['images']['t1c'])
out = Path(sys.argv[sys.argv.index('--out_dir') + 1]) / 'unmerged_model/fold0' / case['save_path']
out.parent.mkdir(parents=True)
nib.save(nib.Nifti1Image((np.asarray(image.dataobj) > 40).astype(np.uint8) * 3, image.affine), out)
''')
    found = box(run_task(tmp_path, 'rano2_assist_t1c_mr'))
    assert np.abs(found - expected).max() <= 1.01


@pytest.mark.parametrize('modality', ['CT', 'MR'])
def test_synthseg_gets_its_ct_flag_only_for_ct(tmp_path, modality):
    # The publisher's flag clips to 0..80 HU before the percentiles of the whole image are taken.
    expected = head(tmp_path, 'axial', modality)
    interpreter(tmp_path / 'runtimes/envs/synthseg/bin/python')
    program(tmp_path / 'models/sources/SynthSeg/scripts/commands/SynthSeg_predict.py', f'''
if ('--ct' in sys.argv) != ({modality!r} == 'CT'): sys.exit(f'wrong flag: {{sys.argv}}')
image = nib.load(sys.argv[sys.argv.index('--i') + 1])
labels = (np.asarray(image.dataobj) > 40).astype(np.uint8) * 16
nib.save(nib.Nifti1Image(labels, image.affine), sys.argv[sys.argv.index('--o') + 1])
''')
    found = box(run_task(tmp_path, 'synthseg_v1_brain'))
    assert np.abs(found - expected).max() <= 1.01


def test_fastsurfer_makes_a_thick_slice_series_isotropic(tmp_path):
    # Its README: "resolution should be between 1mm and 0.7mm isotropic (slice thickness should not exceed 1.5mm)".
    expected = head(tmp_path, 'axial', step=(1, 1, 3))
    interpreter(tmp_path / 'runtimes/envs/segmentation-modern/bin/python')
    source = tmp_path / 'models/sources/FastSurfer'
    program(source / 'FastSurferCNN/run_prediction.py', '''
option = lambda name: sys.argv[sys.argv.index(name) + 1]
if option('--vox_size') != 'min': sys.exit(f'the model would get anisotropic voxels: {option("--vox_size")}')
from nibabel.processing import resample_to_output
image = resample_to_output(nib.load(option('--t1')), (1, 1, 1), order=0)
labels = (np.asarray(image.dataobj) > 40).astype(np.int32) * 16
out = Path(option('--sd')) / option('--sid') / 'mri/aparc.DKTatlas+aseg.deep.mgz'
out.parent.mkdir(parents=True)
nib.save(nib.MGHImage(labels, image.affine), out)
''')
    (source / 'FastSurferCNN/config').mkdir()
    (source / 'FastSurferCNN/config/FreeSurferColorLUT.txt').write_text('16 Brain-Stem 119 159 176 0\n')
    found = box(run_task(tmp_path, 'fastsurfervinn_t1_mr'))
    assert np.abs(found - expected).max() <= 1.01


def test_hd_ctbet_runs_all_five_folds_with_mirroring(tmp_path):
    # The publisher's default; "-mode fast" and "-tta 0" are its options for a processor without a graphics card.
    sys.path.insert(0, str(ROOT))
    from model_preflight import REQUIREMENTS
    expected = head(tmp_path, 'axial', 'CT')
    folds = [name for name in REQUIREMENTS['hd_ctbet_ct'] if '/hd-bet_params/' in name]
    assert len(folds) == 10
    for name in folds:
        (tmp_path / 'models' / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / 'models' / name).touch()
    program(tmp_path / 'runtimes/envs/nnunet-v1/bin/hd-ctbet', '''
option = lambda name: sys.argv[sys.argv.index(name) + 1]
if (option('-mode'), option('-tta')) != ('accurate', '1'): sys.exit(f'not the full model: {sys.argv}')
missing = [i for i in range(5) if not (Path.home() / f'hd-bet_params/CT_{i}.model').is_file()]
if missing: sys.exit(f'the program would download folds {missing} from the internet')
image = nib.load(option('-i'))
mask = nib.Nifti1Image((np.asarray(image.dataobj) > 40).astype(np.uint8), image.affine)
nib.save(mask, option('-o')[:-7] + '_mask.nii.gz')
''')
    found = box(run_task(tmp_path, 'hd_ctbet_ct'))
    assert np.abs(found - expected).max() <= 1.01
