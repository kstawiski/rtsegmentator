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


def head(tmp_path, plane, step=(2, 2, 2), rows=32, low=20, high=26):
    """A series with one bright box in the left front part of the head; its corners in patient millimetres."""
    data = np.full((24, 28, rows), 20, np.int16)  # R, A, S
    data[4:9, 15:22, low:high] = 60
    affine = np.diag([*step, 1.0])
    affine[:3, 3] = [-20, -30, -15]
    image = nib.Nifti1Image(data, affine)
    wanted = nib.orientations.axcodes2ornt(STORAGE[plane])
    image = image.as_reoriented(nib.orientations.ornt_transform(nib.orientations.io_orientation(affine), wanted))
    source = tmp_path / 'head.nii.gz'
    nib.save(image, source)
    subprocess.run([sys.executable, str(ROOT / 'nifti_to_reference_dicom.py'), str(source), str(tmp_path / 'job/input'),
                    '--modality', 'MR', '--preserve-storage'], check=True, capture_output=True)
    corners = nib.affines.apply_affine(affine, [[4, 15, low], [8, 21, high - 1]]) * [-1, -1, 1]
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


FASTSURFER = '''
option = lambda name: sys.argv[sys.argv.index(name) + 1]
if option('--vox_size') != 'min': sys.exit(f'the model would get anisotropic voxels: {option("--vox_size")}')
if option('--image_size') != 'fov': sys.exit('the model would get only the middle 256 mm')
from nibabel.processing import resample_to_output
image = nib.load(option('--t1'))
size = np.array(image.shape) * image.header.get_zooms()
if size.max() > 256: sys.exit(f'the deep layers would see only the first 256 mm of {size}')
image = resample_to_output(image, (1, 1, 1), order=0)
labels = (np.asarray(image.dataobj) > 40).astype(np.int32) * 16
if option('--sid') == 'case1': labels[:3, :3, :3] = 16  # a false label in the neck
out = Path(option('--sd')) / option('--sid') / 'mri/aparc.DKTatlas+aseg.deep.mgz'
out.parent.mkdir(parents=True)
nib.save(nib.MGHImage(labels, image.affine), out)
'''


def fastsurfer(tmp_path):
    interpreter(tmp_path / 'runtimes/envs/segmentation-modern/bin/python')
    source = tmp_path / 'models/sources/FastSurfer'
    program(source / 'FastSurferCNN/run_prediction.py', FASTSURFER)
    (source / 'FastSurferCNN/config').mkdir()
    (source / 'FastSurferCNN/config/FreeSurferColorLUT.txt').write_text('16 Brain-Stem 119 159 176 0\n')


def test_fastsurfer_makes_a_thick_slice_series_isotropic_and_keeps_its_whole_field_of_view(tmp_path):
    # Its README: "resolution should be between 1mm and 0.7mm isotropic (slice thickness should not exceed 1.5mm)".
    # With --image_size auto its conform.py cuts a 1 mm image to the middle 256 voxels in every direction.
    expected = head(tmp_path, 'axial', step=(1, 1, 3))
    fastsurfer(tmp_path)
    found = box(run_task(tmp_path, 'fastsurfervinn_t1_mr'))
    assert np.abs(found - expected).max() <= 1.01


@pytest.mark.parametrize('rows,low,high', [(160, 136, 156), (160, 4, 24), (300, 200, 220)])
def test_fastsurfer_gets_a_window_of_256_mm_around_the_brain(tmp_path, rows, low, high):
    # Rows of 2 mm. The middle 256 mm hold only a part of the brain, so the window has to move.
    expected = head(tmp_path, 'sagittal', rows=rows, low=low, high=high)
    fastsurfer(tmp_path)
    found = box(run_task(tmp_path, 'fastsurfervinn_t1_mr'))
    assert np.abs(found - expected).max() <= 1.01


def test_fastsurfer_keeps_a_brain_that_just_fits_into_the_window(tmp_path):
    expected = head(tmp_path, 'sagittal', rows=160, low=17, high=143)  # One empty row at both ends
    fastsurfer(tmp_path)
    program(tmp_path / 'models/sources/FastSurfer/FastSurferCNN/run_prediction.py', FASTSURFER.replace('= 16  #', '= 0  #'))
    assert np.abs(box(run_task(tmp_path, 'fastsurfervinn_t1_mr')) - expected).max() <= 1.01


def test_fastsurfer_stops_when_the_labels_reach_both_ends_of_the_window(tmp_path):
    head(tmp_path, 'sagittal', rows=160, low=10, high=150)
    fastsurfer(tmp_path)
    with pytest.raises(AssertionError, match='could not find a window of 256 mm that holds the whole brain'):
        run_task(tmp_path, 'fastsurfervinn_t1_mr')


def test_fastsurfer_stops_when_a_long_image_shows_no_brain(tmp_path):
    head(tmp_path, 'sagittal', rows=160, low=70, high=70)
    fastsurfer(tmp_path)
    program(tmp_path / 'models/sources/FastSurfer/FastSurferCNN/run_prediction.py', FASTSURFER.replace('= 16  #', '= 0  #'))
    with pytest.raises(AssertionError, match='FastSurfer found no brain'):
        run_task(tmp_path, 'fastsurfervinn_t1_mr')
