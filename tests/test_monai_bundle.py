"""CPU-only configuration/command regressions; no model assets or torch imports."""
import copy
import json
from pathlib import Path

import pytest
import yaml

from monai_bundle import bundle_command, compatible_config


@pytest.mark.parametrize('extension', ['json', 'yaml'])
@pytest.mark.parametrize('cpu', [None, False, True])
@pytest.mark.parametrize('remove_size', [False, True])
def test_job_local_config_preserves_inference_and_official_file(tmp_path, extension, cpu, remove_size):
    bundle = tmp_path / 'bundle'
    (bundle / 'configs').mkdir(parents=True)
    source = bundle / f'configs/inference.{extension}'
    original = {'device': "$torch.device('cuda:0')", 'network': '$@network_def.to(@device)',
                'network_def': {'_target_': 'SwinUNETR', 'img_size': 96, 'out_channels': 14},
                'inferer': {'_target_': 'SlidingWindowInferer', 'device': '@device', 'sw_batch_size': 4},
                'postprocessing': {'_target_': 'Compose', 'transforms': [
                    {'_target_': 'Activationsd', 'keys': 'pred', 'softmax': True},
                    {'_target_': 'Invertd', 'keys': 'pred', 'transform': '@preprocessing',
                     'nearest_interp': False, 'to_tensor': True, 'device': '@device'},
                    {'_target_': 'AsDiscreted', 'keys': 'pred', 'argmax': True},
                    {'_target_': 'SaveImaged', 'keys': 'pred', 'output_dir': '@output_dir'}]}}
    source.write_text(json.dumps(original) if extension == 'json' else yaml.safe_dump(original))
    before = source.read_bytes()
    spec = {'config': str(source.relative_to(bundle)), 'remove_network_img_size': remove_size}
    if cpu is not None:
        spec['postprocess_on_cpu'] = cpu
    work = tmp_path / 'job'
    target = compatible_config(bundle, spec, work)
    expected = copy.deepcopy(original)
    if remove_size:
        del expected['network_def']['img_size']
    if cpu:
        expected['postprocessing']['transforms'][1]['device'] = 'cpu'
        expected['postprocessing']['transforms'].insert(1,
            {'_target_': 'EnsureTyped', 'keys': 'pred', 'device': 'cpu'})
    assert yaml.safe_load(target.read_text()) == expected
    assert source.read_bytes() == before
    if cpu or remove_size:
        assert target == work / 'bundle-overlay/configs/inference-compatible.json'
    else:
        assert target == source and not work.exists()


def test_cpu_flag_refuses_changed_pipeline_without_inversion(tmp_path):
    source = tmp_path / 'inference.json'
    source.write_text(json.dumps({'postprocessing': {'transforms': [
        {'_target_': 'AsDiscreted', 'keys': 'pred', 'argmax': True}]}}))
    with pytest.raises(ValueError, match='inversion/resampling'):
        compatible_config(tmp_path, {'config': source.name, 'postprocess_on_cpu': True}, tmp_path / 'job')
    assert not (tmp_path / 'job').exists()


def test_cpu_transfer_precedes_first_resampling_and_accepts_qualified_target(tmp_path):
    source = tmp_path / 'inference.json'
    source.write_text(json.dumps({'postprocessing': {'transforms': [
        {'_target_': 'monai.transforms.Spacingd', 'keys': ['pred'], 'pixdim': [1, 1, 1]},
        {'_target_': 'monai.transforms.Invertd', 'keys': ['pred'], 'device': 'cuda:0'}]}}))
    output = compatible_config(tmp_path, {'config': source.name, 'postprocess_on_cpu': True}, tmp_path / 'job')
    transforms = json.loads(output.read_text())['postprocessing']['transforms']
    assert transforms[0] == {'_target_': 'EnsureTyped', 'keys': 'pred', 'device': 'cpu'}
    assert transforms[1] == {'_target_': 'monai.transforms.Spacingd', 'keys': ['pred'], 'pixdim': [1, 1, 1]}
    assert transforms[2]['device'] == 'cpu'


@pytest.mark.parametrize('records', [False, True])
def test_command_is_unchanged_apart_from_config_path(records):
    spec = {'datalist_records': records, 'run_id': 'evaluating',
            'overrides': {'displayable_configs#highres': False, 'n': 2, 'values': [1, 2], 'word': 'example'}}
    for cpu in [False, True]:
        config = Path('/job/inference-compatible.json' if cpu else '/bundle/configs/inference.yaml')
        command = bundle_command('/runtime/python', Path('/bundle'), {**spec, 'postprocess_on_cpu': cpu},
                                 config, Path('/job/input.nii.gz'), Path('/job/inference'))
        assert command == ['/runtime/python', '-m', 'monai.bundle', 'run', '--config_file', str(config),
            '--bundle_root', '/bundle', '--datalist', repr([{'image': '/job/input.nii.gz'}] if records else ['/job/input.nii.gz']),
            '--output_dir', '/job/inference', '--dataloader#num_workers', '0', '--run_id', 'evaluating', '--displayable_configs#highres', 'False', '--n', '2',
            '--values', '[1, 2]', '--word', 'example']


def test_catalog_cpu_decisions():
    catalog = json.loads((Path(__file__).parents[1] / 'catalog/monai-bundles.json').read_text())
    enabled = {'monai_spleen_ct', 'monai_multi_organ_ct', 'monai_pancreas_dints_ct',
               'monai_pediatric_abdominal_ct', 'monai_renal_unest_ct', 'monai_swin_unetr_btcv_ct'}
    assert {name for name, spec in catalog.items() if spec.get('postprocess_on_cpu')} == enabled
    assert {name for name, spec in catalog.items() if not spec.get('postprocess_on_cpu')} == {
        'monai_whole_body_ct', 'monai_prostate_anatomy_mr',
        'monai_ventricular_short_axis_mr', 'monai_whole_brain_unest_mr'}


def test_gpu_comparison_label_metrics_and_empty_labels():
    import numpy as np
    from scripts.compare_monai_postprocessing import compare_arrays
    result = compare_arrays(np.array([0, 1, 1, 2]), np.array([0, 1, 2, 2]), {'1': 'A', '2': 'B', '3': 'Absent'})
    assert result['exact_voxel_agreement'] == .75
    labels = {r['label']: r for r in result['labels']}
    assert labels[1]['dice'] == pytest.approx(2 / 3)
    assert labels[1]['voxel_agreement'] == .75
    assert labels[1]['voxels_off'] == 2 and labels[1]['voxels_on'] == 1
    assert labels[3]['dice'] == labels[3]['voxel_agreement'] == 1
    with pytest.raises(ValueError, match='integer labels'):
        compare_arrays(np.array([0, .5]), np.array([0, 1]), {})


def test_gpu_comparison_rejects_different_physical_grids(tmp_path):
    import nibabel as nib
    import numpy as np
    from scripts.compare_monai_postprocessing import compare_files
    a, b = tmp_path / 'off.nii.gz', tmp_path / 'on.nii.gz'
    nib.save(nib.Nifti1Image(np.zeros((2, 3, 4), dtype=np.uint8), np.eye(4)), a)
    affine = np.eye(4)
    affine[0, 3] = 1
    nib.save(nib.Nifti1Image(np.zeros((2, 3, 4), dtype=np.uint8), affine), b)
    with pytest.raises(ValueError, match='affine mismatch'):
        compare_files(a, b, {})


@pytest.mark.parametrize('baseline_fails', [False, True])
def test_gpu_harness_runs_both_flags_and_keeps_failure_evidence(tmp_path, monkeypatch, baseline_fails):
    """Exercise manager orchestration with subprocess doubles, never a real GPU."""
    import sys
    from types import SimpleNamespace
    import nibabel as nib
    import numpy as np
    from scripts import compare_monai_postprocessing as compare
    bundle = tmp_path / 'models/weights/monai-bundles/synthetic'
    (bundle / 'configs').mkdir(parents=True)
    source = bundle / 'configs/inference.json'
    source.write_text(json.dumps({'postprocessing': {'transforms': [
        {'_target_': 'Invertd', 'keys': 'pred', 'transform': '@preprocessing'},
        {'_target_': 'AsDiscreted', 'keys': 'pred', 'argmax': True}]}}))
    original_bytes = source.read_bytes()
    catalog_dir = tmp_path / 'app/catalog'
    catalog_dir.mkdir(parents=True)
    (catalog_dir / 'monai-bundles.json').write_text(json.dumps({'synthetic': {
        'bundle': 'synthetic', 'config': 'configs/inference.json',
        'postprocess_on_cpu': True, 'labels': {'1': 'Example'}}}))
    monkeypatch.setattr(compare, 'APP_ROOT', catalog_dir.parent)
    dicom = tmp_path / 'dicom'
    dicom.mkdir()
    output = tmp_path / 'output'
    monkeypatch.setattr(sys, 'argv', ['compare', '--dicom', str(dicom), '--model-root', str(tmp_path / 'models'),
                                    '--runtime-python', sys.executable, '--output', str(output)])
    requests = []
    def run(command, **kwargs):
        if '--worker' not in command:
            Path(command[-1]).touch()  # Synthetic conversion double.
            return SimpleNamespace(returncode=0)
        request = json.loads(Path(command[-1]).read_text())
        requests.append(request)
        mode = Path(request['metrics']).parent.name
        failed = baseline_fails and mode == 'off'
        Path(request['metrics']).write_text(json.dumps({'status': 'failed' if failed else 'ok',
            'peak_allocated_mib': 64, 'peak_reserved_mib': 128, 'bundle_wall_seconds': 1}))
        if not failed:
            pred = Path(request['metrics']).parent / 'inference/input/input_trans.nii.gz'
            pred.parent.mkdir()
            nib.save(nib.Nifti1Image(np.ones((2, 3, 4), dtype=np.uint8), np.eye(4)), pred)
        return SimpleNamespace(returncode=1 if failed else 0)
    monkeypatch.setattr(compare.subprocess, 'run', run)
    assert compare.main() == int(baseline_fails)
    assert len(requests) == 2
    off, on = [r['command'] for r in requests]
    # Identical flags except the config and output path specific to each run.
    for key in ('--config_file', '--output_dir'):
        off[off.index(key) + 1] = on[on.index(key) + 1] = '<run-specific>'
    assert off == on
    summary = json.loads((output / 'summary.json').read_text())
    result = summary['tasks'][0]
    assert result['runs']['on']['status'] == 'ok'
    if baseline_fails:
        assert result['comparison']['status'] == 'unavailable'
        assert result['runs']['off']['returncode'] == 1
    else:
        assert result['comparison']['exact_voxel_agreement'] == 1
        assert all(r['dice'] == 1 for r in result['comparison']['labels'])
    assert source.read_bytes() == original_bytes


def test_overlay_keeps_bundle_code_and_metadata_importable(tmp_path):
    bundle = tmp_path / 'bundle'
    (bundle / 'configs').mkdir(parents=True)
    (bundle / 'scripts/networks').mkdir(parents=True)
    (bundle / 'scripts/__init__.py').write_text('')
    (bundle / 'scripts/networks/__init__.py').write_text('VALUE = 7\n')
    (bundle / 'configs/metadata.json').write_text('{}')
    (bundle / 'configs/inference.json').write_text(json.dumps({'postprocessing': {'transforms': [
        {'_target_': 'Invertd', 'keys': 'pred'}]}}))
    target = compatible_config(bundle, {'config': 'configs/inference.json', 'postprocess_on_cpu': True},
                               tmp_path / 'job')
    # MONAI adds the parent of a directory named "configs" to sys.path.
    assert target.parent.name == 'configs'
    root = target.parent.parent
    assert (root / 'scripts').resolve() == (bundle / 'scripts').resolve()
    assert (target.parent / 'metadata.json').resolve() == (bundle / 'configs/metadata.json').resolve()
    assert (target.parent / 'inference.json').resolve() == (bundle / 'configs/inference.json').resolve()
    import subprocess, sys
    probe = subprocess.run([sys.executable, '-c', 'import sys; sys.path.insert(1, sys.argv[1]); '
                            'import scripts.networks as n; print(n.VALUE)', str(root)],
                           capture_output=True, text=True, check=True)
    assert probe.stdout.strip() == '7'


def test_whole_brain_bundle_gets_its_training_storage_and_is_not_offered(portal):
    # The bundle has no Orientationd: with L,P,S storage it mirrored 55 of 61 left/right pairs on a template head.
    # It also needs a head aligned to MNI305. Without this, 22 to 82% of the labels of four public heads lay in the air.
    root = Path(__file__).resolve().parents[1]
    task = 'monai_whole_brain_unest_mr'
    spec = json.loads((root / 'catalog/monai-bundles.json').read_text())[task]
    assert spec['input_axcodes'] == 'RAS'
    branch = (root / 'run_task.py').read_text().split('elif task in MONAI_BUNDLE_TASKS:')[1].split('elif task in')[0]
    assert 'reorient_nifti.py' in branch and 'resample_label_to_reference.py' in branch
    for check in (None, {'ready': True, 'orientation_ready': True}):
        item = {'name': task, 'enabled': True, 'blocked_status': portal.EXTERNAL_TASKS[task]['blocked_status']}
        portal.apply_model_gates(item, check, None)
        assert item['enabled'] is False and 'MNI305' in item['status']


@pytest.mark.parametrize('task', ['monai_whole_brain_unest_mr', 'medlsam_structseg_han_oars'])
def test_a_withdrawn_model_is_not_offered_and_not_downloaded(portal, task):
    item = {**portal.EXTERNAL_TASKS[task], 'name': task, 'enabled': True}
    portal.apply_model_gates(item, {'ready': True, 'orientation_ready': True}, None)
    assert item['enabled'] is False and item['status'].startswith('Not offered: ')
    downloads = json.loads((Path(__file__).resolve().parents[1] / 'catalog/downloads.json').read_text())
    assert list(downloads['models'][task]) == ['unavailable']


def test_the_catalog_page_does_not_show_the_runner_fields(portal):
    for task in ('monai_whole_brain_unest_mr', 'monai_prostate_anatomy_mr'):
        assert not {'input_axcodes', 'center_crop', 'nearest_labels'} & set(portal.EXTERNAL_TASKS[task])


def test_reorient_and_restore_are_exact(tmp_path):
    import subprocess, sys
    import nibabel as nib
    import numpy as np
    root = Path(__file__).resolve().parents[1]
    affine = np.diag([-1.0, -1.0, 2.0, 1.0]); affine[:3, 3] = [10, 20, 30]  # L,P,S storage
    labels = np.zeros((6, 5, 4), np.uint8); labels[:2, 1:3, 1] = 7; labels[4:, :, 3] = 3
    source = tmp_path / 'input.nii.gz'; nib.save(nib.Nifti1Image(labels, affine), source)
    ras = tmp_path / 'ras.nii.gz'; restored = tmp_path / 'restored.nii.gz'
    subprocess.run([sys.executable, str(root / 'reorient_nifti.py'), str(source), str(ras), 'RAS'], check=True)
    assert ''.join(nib.aff2axcodes(nib.load(ras).affine)) == 'RAS'
    subprocess.run([sys.executable, str(root / 'resample_label_to_reference.py'), str(ras), str(source), str(restored)], check=True)
    back = nib.load(restored)
    assert np.allclose(back.affine, affine) and np.array_equal(np.asarray(back.dataobj), labels)


def prostate_transforms():
    return [{'_target_': 'AsDiscreted', 'keys': 'pred', 'argmax': True},
            {'_target_': 'KeepLargestConnectedComponentd', 'keys': 'pred', 'applied_labels': [1, 2]},
            {'_target_': 'Invertd', 'keys': 'pred', 'transform': '@preprocessing', 'nearest_interp': False},
            {'_target_': 'SaveImaged', 'keys': 'pred'}]


def test_finished_labels_are_mapped_back_without_interpolation(tmp_path):
    source = tmp_path / 'inference.json'
    source.write_text(json.dumps({'postprocessing': {'transforms': prostate_transforms()}}))
    before = source.read_bytes()
    output = compatible_config(tmp_path, {'config': source.name, 'nearest_labels': True}, tmp_path / 'job')
    expected = prostate_transforms()
    expected[2]['nearest_interp'] = True
    assert json.loads(output.read_text())['postprocessing']['transforms'] == expected
    assert source.read_bytes() == before


@pytest.mark.parametrize('order', [[0, 1, 3], [2, 0, 3], [1, 2, 3]], ids=['no inversion', 'inversion first', 'no argmax'])
def test_nearest_labels_refuse_a_changed_pipeline(tmp_path, order):
    source = tmp_path / 'inference.json'
    steps = prostate_transforms()
    source.write_text(json.dumps({'postprocessing': {'transforms': [steps[i] for i in order]}}))
    with pytest.raises(ValueError, match='Invertd step for pred after the argmax'):
        compatible_config(tmp_path, {'config': source.name, 'nearest_labels': True}, tmp_path / 'job')
    assert not (tmp_path / 'job').exists()


def test_prostate_bundle_gets_the_publishers_crop_and_whole_labels():
    catalog = json.loads((Path(__file__).parents[1] / 'catalog/monai-bundles.json').read_text())
    assert catalog['monai_prostate_anatomy_mr']['center_crop'] == 0.2
    assert catalog['monai_prostate_anatomy_mr']['nearest_labels'] is True
    assert {name for name, spec in catalog.items() if 'center_crop' in spec or 'nearest_labels' in spec} == {
        'monai_prostate_anatomy_mr'}
    from model_preflight import REQUIREMENTS
    assert {'@crop_nifti_indices.py', '@resample_label_to_reference.py'} <= set(REQUIREMENTS['monai_prostate_anatomy_mr'])


def oblique(axcodes, spacing=(0.5, 0.5, 3.0), angle=0.2):
    """Affine of an image that is stored in the given axis order and turned by ``angle`` around left-right."""
    import nibabel as nib
    import numpy as np
    ornt = nib.orientations.axcodes2ornt(axcodes)
    direction = np.zeros((3, 3))
    for column, (row, sign) in enumerate(ornt):
        direction[int(row), column] = sign
    turn = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]])
    return nib.affines.from_matvec(turn @ direction * np.array(spacing), [-40, 25, 60])


@pytest.mark.parametrize('axcodes, expected', [
    ('LPS', [102, 410, 102, 410, 0, 30]),   # axial slices, as center_crop.py cuts 512 x 512 x 30
    ('RAS', [102, 410, 102, 410, 0, 30]),
    ('PSR', [102, 410, 0, 512, 6, 24]),     # sagittal slices: the second axis runs head-feet
    ('LSA', [102, 410, 0, 512, 6, 24])])    # coronal slices
def test_the_crop_follows_the_geometry_and_not_the_storage(tmp_path, axcodes, expected):
    import nibabel as nib
    import numpy as np
    from monai_bundle import center_crop_bounds
    source = tmp_path / 'image.nii.gz'
    nib.save(nib.Nifti1Image(np.zeros((512, 512, 30), np.uint8), oblique(axcodes)), source)
    assert center_crop_bounds(source, 0.2) == expected


def run_bundle_branch(tmp_path, task, bundle_config, image, affine):
    """The real dispatcher branch and helper scripts. Only the DICOM conversion and the network are replaced.

    The network double returns the image that it gets as its labels.
    """
    import ast
    import os
    import shutil
    import subprocess
    import sys
    import nibabel as nib
    import numpy as np
    from monai_bundle import center_crop_bounds
    root = Path(__file__).resolve().parents[1]
    spec = json.loads((root / 'catalog/monai-bundles.json').read_text())[task]
    bundle = tmp_path / 'models/weights/monai-bundles' / spec['bundle']
    (bundle / 'configs').mkdir(parents=True)
    (bundle / 'configs/inference.json').write_text(json.dumps(bundle_config))
    job, seen = tmp_path / 'job', {}

    def run(command, env=None):
        command = [str(part) for part in command]
        if command[1].endswith('dicom_series_to_nifti.py'):
            nib.save(nib.Nifti1Image(image, affine), command[3])
        elif 'monai.bundle' in command:
            given = nib.load(ast.literal_eval(command[command.index('--datalist') + 1])[0])
            seen['config'] = json.loads(Path(command[command.index('--config_file') + 1]).read_text())
            seen['input'] = np.asarray(given.dataobj), given.affine
            target = Path(command[command.index('--output_dir') + 1]) / 'input/input_trans.nii.gz'
            target.parent.mkdir(parents=True)
            nib.save(nib.Nifti1Image(np.rint(seen['input'][0]).astype(np.float32), given.affine), target)
        elif command[1].endswith('convert_validate_rtstruct.py'):
            result = nib.load(command[command.index('--prediction') + 1])
            seen['labels'] = np.asarray(result.dataobj), result.affine
            assert command[command.index('--model-input') + 1].endswith(f'external/{task}/input.nii.gz')
        else:
            subprocess.run(command, check=True)

    branch = next(node for node in ast.walk(ast.parse((root / 'run_task.py').read_text()))
                  if isinstance(node, ast.If) and ast.unparse(node.test) == 'task in MONAI_BUNDLE_TASKS')
    exec(compile(ast.Module(body=branch.body, type_ignores=[]), 'run_task.py', 'exec'), dict(
        job=job, task=task, output=job / 'out.dcm', APP_ROOT=root, MODEL_ROOT=tmp_path / 'models', RUNTIME_ROOT=tmp_path,
        os=os, sys=sys, shutil=shutil, json=json, Path=Path, run=run, MONAI_BUNDLE_TASKS={task: spec},
        spec_labels=lambda *_: {'1': 'A', '2': 'B'}, bundle_command=bundle_command,
        compatible_config=compatible_config, center_crop_bounds=center_crop_bounds))
    return seen


@pytest.mark.parametrize('axcodes', ['LPS', 'PSR'])
def test_the_prostate_runner_returns_labels_on_the_input_grid(tmp_path, axcodes):
    import numpy as np
    truth = np.random.default_rng(0).integers(0, 3, (40, 30, 20)).astype(np.uint8)
    affine = oblique(axcodes)
    seen = run_bundle_branch(tmp_path, 'monai_prostate_anatomy_mr',
                             {'postprocessing': {'transforms': prostate_transforms()}}, truth, affine)
    inner = (slice(8, 32), slice(6, 24), slice(None)) if axcodes == 'LPS' else (slice(8, 32), slice(None), slice(4, 16))
    expected = np.zeros_like(truth)
    expected[inner] = truth[inner]
    labels, grid = seen['labels']
    assert seen['config']['postprocessing']['transforms'][2]['nearest_interp'] is True
    assert seen['input'][0].shape == expected[inner].shape
    assert np.allclose(grid, affine, atol=1e-4) and np.array_equal(labels, expected)
