"""Regression tests for defects found in the 1.2.0 review of the portal core. Synthetic data only."""
import asyncio
import errno
import hashlib
import http.server
import io
import json
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import pydicom
import pytest
import SimpleITK as sitk
from fastapi.testclient import TestClient
from pydicom.uid import generate_uid

import rtseg_client
from dicom_series import ordered_dicom_files, series_reader


def make_job(portal, name, created=1, status='queued', **extra):
    job = portal.BASE / name
    (job / 'input').mkdir(parents=True)
    (job / 'input/synthetic.txt').write_text('synthetic input')
    (job / 'output').mkdir()
    (job / 'job.json').write_text(json.dumps(dict(
        id=name, models=['total'], status=status, created=created, updated=created,
        input_manifest=portal.job_input_manifest(job), **extra)))
    return job


def upload(client, files):
    """Send {name: bytes} through a session, assess it and return the final session state."""
    sid = client.post('/api/v1/upload-sessions').json()['session_id']
    for index, (name, payload) in enumerate(files.items()):
        reply = client.put(f'/api/v1/upload-sessions/{sid}/files/{index}',
                           params={'name': name, 'offset': 0, 'size': len(payload)}, content=payload)
        assert reply.status_code == 200, reply.text
    assert client.post(f'/api/v1/upload-sessions/{sid}/assess').status_code == 202
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        state = client.get(f'/api/v1/upload-sessions/{sid}').json()
        if state['status'] != 'assessing':
            return state
        time.sleep(.02)
    pytest.fail('Assessment did not finish')


def edited(path, **changes):
    """The bytes of a DICOM file with some attributes changed."""
    ds = pydicom.dcmread(path)
    for name, value in changes.items(): setattr(ds, name, value)
    if 'SOPInstanceUID' in changes: ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
    stream = io.BytesIO(); ds.save_as(stream)
    return stream.getvalue()


@pytest.mark.parametrize('failure', [subprocess.TimeoutExpired('ssh', 30), FileNotFoundError('ssh')])
def test_recovery_survives_an_unreachable_worker(portal, monkeypatch, failure):
    # Startup runs recovery. An exception here kept the whole portal from starting.
    jobs = [make_job(portal, f'interrupted-{i}', i + 1, 'processing') for i in range(2)]
    queued = []
    monkeypatch.setattr(portal, 'WORKER_MODE', 'ssh')
    monkeypatch.setattr(portal, 'enqueue_jobs', lambda jobs, **kw: queued.extend(jobs))
    def run(*args, **kwargs): raise failure
    monkeypatch.setattr(portal.subprocess, 'run', run)
    portal.recover_interrupted_jobs()
    assert queued == jobs
    assert [portal.metadata(job)['status'] for job in jobs] == ['queued', 'queued']


@pytest.mark.parametrize('mode,orchestrator', [('auto', 'nfs'), ('colab', 'nfs'), ('colab', 'worker')])
def test_recovery_survives_a_missing_colab_cli(portal, monkeypatch, mode, orchestrator):
    job = make_job(portal, 'interrupted-colab', 1, 'processing')
    queued = []
    monkeypatch.setattr(portal, 'WORKER_MODE', mode)
    monkeypatch.setattr(portal, 'COLAB_ORCHESTRATOR', orchestrator)
    monkeypatch.setattr(portal, 'enqueue_jobs', lambda jobs, **kw: queued.extend(jobs))
    def run(*args, **kwargs): raise FileNotFoundError('colab')
    monkeypatch.setattr(portal.subprocess, 'run', run)
    portal.recover_interrupted_jobs()
    assert queued == [job]


def test_ssh_recovery_stops_the_abandoned_model_on_the_worker(portal, monkeypatch):
    # The portal's SSH client died with the portal, the model did not: it kept the GPU while the job started again.
    job = make_job(portal, 'interrupted-ssh', 1, 'processing', current_task='total')
    commands = []
    monkeypatch.setattr(portal, 'WORKER_MODE', 'ssh')
    monkeypatch.setattr(portal, 'enqueue_jobs', lambda jobs, **kw: None)
    def run(command, **kwargs):
        commands.append(command[-1])
        return subprocess.CompletedProcess(command, 0, '', '')
    monkeypatch.setattr(portal.subprocess, 'run', run)
    portal.recover_interrupted_jobs()
    remote = f'{portal.REMOTE_BASE}/{job.name}'
    assert len(commands) == 2
    assert 'SIGTERM' in commands[0] and commands[0].endswith(f'{remote} total')
    assert commands[1] == f'rm -rf -- {remote}'


def test_restart_fails_an_interrupted_assessment(portal, monkeypatch):
    # The client polls "assessing" until it changes, and assess itself is idempotent, so it never ended.
    client = TestClient(portal.app)
    sid = client.post('/api/v1/upload-sessions').json()['session_id']
    waiting = client.post('/api/v1/upload-sessions').json()['session_id']
    record = portal.BASE / sid / 'session.json'
    record.write_text(json.dumps({**json.loads(record.read_text()), 'status': 'assessing', 'operation': 'assess'}))
    monkeypatch.setattr(portal, 'refresh_catalog_in_background', lambda: None)
    monkeypatch.setattr(portal, 'cleanup_loop', lambda: None)
    portal.startup()
    try:
        state = client.get(f'/api/v1/upload-sessions/{sid}').json()
        assert state['status'] == 'failed' and 'upload the files again' in state['error']
        assert client.get(f'/api/v1/upload-sessions/{waiting}').json()['status'] == 'receiving'
    finally:
        portal.stop_watchdog()


def test_watchdog_ignores_folders_that_are_not_jobs(portal, caplog):
    client = TestClient(portal.app)
    client.post('/api/v1/upload-sessions')
    (portal.BASE / '20200101-000000-0123abcd/input').mkdir(parents=True)  # a direct upload still arriving
    (portal.BASE / 'quotes').mkdir()
    portal.watchdog_once(time.time() + 10 * portal.RTSEG_STALL_SECONDS)
    assert 'watchdog could not inspect' not in caplog.text


@pytest.mark.parametrize('route', ['/api/v1/jobs', '/api/uploads', '/api/v1/tools/prostate-sbrt-crop'])
def test_direct_uploads_do_not_block_other_requests(portal, synthetic_ct, monkeypatch, route):
    # A cold catalog can take minutes and unpacking a study can too; the portal must keep answering meanwhile.
    entered, release, answered = threading.Event(), threading.Event(), []
    def slow(*args, **kwargs):
        entered.set()
        answered.append(release.wait(3))
        raise ValueError('synthetic end')
    monkeypatch.setattr(portal, 'tasks', (lambda: slow()) if route.endswith('jobs') else (lambda: {'tasks': []}))
    monkeypatch.setattr(portal, 'inspect_upload', slow)
    monkeypatch.setattr(portal, 'safe_extract', slow)
    archive = shutil.make_archive(str(portal.BASE / '.synthetic'), 'zip', synthetic_ct)
    import httpx
    async def scenario():
        transport = httpx.ASGITransport(app=portal.app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url='http://portal') as client:
            with open(archive, 'rb') as handle:
                payload = handle.read()
            pending = asyncio.create_task(client.post(route, data={'models': 'total'}, files=[('files', ('s.zip', payload))]))
            while not entered.is_set():
                await asyncio.sleep(.01)
            assert (await client.get('/api/v1/config')).status_code == 200
            release.set()
            await pending
    asyncio.run(scenario())
    assert answered == [True], 'the event loop was blocked'


def test_expanded_size_limit_covers_all_archives_of_an_upload(portal, monkeypatch, tmp_path):
    client = TestClient(portal.app)
    monkeypatch.setattr(portal, 'MAX_BYTES', 1_000_000)
    archive = tmp_path / 'zeros.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as target:
        target.writestr('a.dcm', bytes(700_000))
    payload = archive.read_bytes()
    peak = []
    original = portal.safe_extract
    def watched(source, destination, *args):
        try: return original(source, destination, *args)
        finally: peak.append(sum(p.stat().st_size for p in destination.iterdir()))
    monkeypatch.setattr(portal, 'safe_extract', watched)
    state = upload(client, {'a.zip': payload, 'b.zip': payload, 'c.zip': payload})
    assert state['status'] == 'failed' and 'limit' in state['error']
    assert max(peak) <= 1_000_000
    peak.clear()
    files = [('files', (name, payload)) for name in ('a.zip', 'b.zip', 'c.zip')]
    assert client.post('/api/uploads', files=files).status_code == 400
    assert max(peak) <= 1_000_000
    peak.clear()
    monkeypatch.setattr(portal, 'tasks', lambda: {'tasks': [{'name': 'total', 'enabled': True, 'modality': 'CT'}]})
    assert client.post('/api/v1/jobs', data={'models': 'total'}, files=files).status_code == 400
    assert max(peak) <= 1_000_000


def test_empty_slice_thickness_does_not_stop_the_viewer(portal, synthetic_ct):
    # Slice Thickness is a Type 2 attribute: it may be present without a value.
    for path in synthetic_ct.iterdir():
        ds = pydicom.dcmread(path)
        ds.SliceThickness = None
        ds.save_as(path, enforce_file_format=True)
    from viewer import index_series
    series = index_series(sorted(synthetic_ct.iterdir()))
    assert series.info['slices'] == 12 and series.info['slice_spacing'] == 2


def second_phase(files):
    return {f'phase2-{p.name}': edited(p, SOPInstanceUID=generate_uid()) for p in files}


def localizer(files):
    return {'localizer.dcm': edited(files[5], SOPInstanceUID=generate_uid(), ImageOrientationPatient=[1, 0, 0, 0, 0, -1])}


def multi_frame(files):
    return {'multi.dcm': edited(files[0], SOPInstanceUID=generate_uid(), NumberOfFrames=2,
                                PixelData=bytes(2 * 2 * 32 * 32))}


def repeated_uid(files):
    return {'again.dcm': edited(files[0], ImagePositionPatient=[0, 0, 100])}


def other_size(files):
    return {'small.dcm': edited(files[0], SOPInstanceUID=generate_uid(), ImagePositionPatient=[0, 0, 100], Rows=16,
                                PixelData=bytes(2 * 16 * 32))}


def other_spacing(files):
    return {'coarse.dcm': edited(files[0], SOPInstanceUID=generate_uid(), ImagePositionPatient=[0, 0, 100],
                                 PixelSpacing=[2, 2])}


def repeated_uid_with_other_spacing(files):
    return {'again.dcm': edited(files[0], PixelSpacing=[2, 2])}


@pytest.mark.parametrize('extra,reason', [
    (other_spacing, 'different pixel spacing'), (repeated_uid_with_other_spacing, 'SOP Instance UID'),
    (second_phase, '24 images but only 12 slice positions'), (localizer, 'image orientations'),
    (multi_frame, 'multi-frame'), (repeated_uid, 'SOP Instance UID'), (other_size, 'different size')])
def test_a_series_that_is_not_one_volume_is_refused_before_a_job_starts(portal, synthetic_ct, monkeypatch, extra, reason):
    # Two phases gave an RTSTRUCT on a distorted volume; the others failed only after the model had run.
    monkeypatch.setattr(portal, 'enqueue_jobs', lambda *a, **k: None)
    files = sorted(synthetic_ct.iterdir())
    payload = {**{p.name: p.read_bytes() for p in files}, **extra(files)}
    client = TestClient(portal.app)
    series, = upload(client, payload)['result']['series']
    assert reason in series['unavailable_reason']
    reply = client.post('/api/v1/jobs', data={'models': 'total'},
                        files=[('files', (name, data)) for name, data in payload.items()])
    assert reply.status_code == 400 and reason in reply.json()['detail']
    assert not list(portal.BASE.glob('*/job.json'))


@pytest.mark.parametrize('change', [
    {'ImageOrientationPatient': [1, 0, 0, 0, -1, 0]}, {'PixelSpacing': [2, 2]}, {'FrameOfReferenceUID': '1.2.3'}])
def test_conversion_refuses_images_that_are_not_one_volume(synthetic_ct, change):
    # The first image gave all others its orientation and pixel size.
    path = sorted(synthetic_ct.iterdir())[5]
    path.write_bytes(edited(path, **change))
    with pytest.raises(ValueError, match='mixes images'):
        ordered_dicom_files(synthetic_ct)


@pytest.mark.parametrize('first,second', [
    ((-5, '<i2'), (50000, '<u2')), ((5, '<u2'), (-5, '<i2')), ((5, 'u1'), (500, '<u2'))])
def test_images_that_store_their_pixels_differently_keep_their_values(synthetic_ct, first, second):
    files = sorted(synthetic_ct.iterdir())[:2]
    for path, (value, kind) in zip(files, (first, second)):
        pixels = np.full((32, 32), value, kind)
        bits = pixels.itemsize * 8
        path.write_bytes(edited(path, BitsAllocated=bits, BitsStored=bits, HighBit=bits - 1,
                                PixelRepresentation=int(kind == '<i2'), PixelData=pixels.tobytes()))
    volume = sitk.GetArrayFromImage(series_reader([str(path) for path in files]).Execute())
    assert [volume[0].max(), volume[1].max()] == [first[0], second[0]]


@pytest.mark.parametrize('b_values', [False, True])
def test_mixed_mr_images_are_refused_as_a_volume_but_stay_available_as_diffusion(portal, synthetic_ct, b_values):
    inp = synthetic_ct.parent / 'mr'; inp.mkdir()
    for index, path in enumerate(sorted(synthetic_ct.iterdir())):
        for b in (0, 1000):
            (inp / f'{b}-{path.name}').write_bytes(edited(path, Modality='MR', SOPInstanceUID=generate_uid(),
                                                          **({'DiffusionBValue': float(b)} if b_values else {})))
    series, = portal.inspect_upload(inp)['series']
    assert '24 images but only 12 slice positions' in series['volume_problem']
    assert not series.get('unavailable_reason')
    assert bool(series['hbv_options']) == b_values
    with pytest.raises(ValueError, match='slice positions'):
        portal.validate_job_series(['total_mr'], series)


@pytest.mark.parametrize('route', ['direct', 'session', 'assessed'])
def test_files_that_do_not_belong_to_the_series_do_not_reach_the_model(portal, synthetic_ct, monkeypatch, route):
    # A second copy of the images, an RTSTRUCT or a text file made the job fail after the upload was accepted.
    monkeypatch.setattr(portal, 'enqueue_jobs', lambda *a, **k: None)
    files = sorted(synthetic_ct.iterdir()); archive = io.BytesIO()
    with zipfile.ZipFile(archive, 'w') as z:
        for path in files: z.write(path, 'copy/' + path.name)
    plan = edited(files[0], Modality='RTSTRUCT', SeriesInstanceUID=generate_uid(), SOPInstanceUID=generate_uid())
    payload = {**{p.name: p.read_bytes() for p in files}, 'copy.zip': archive.getvalue(), 'rs.dcm': plan, 'readme.txt': b'text'}
    client = TestClient(portal.app)
    if route == 'direct':
        reply = client.post('/api/v1/jobs', data={'models': 'total'},
                            files=[('files', (name, data)) for name, data in payload.items()])
    elif route == 'session':
        sid = client.post('/api/v1/upload-sessions').json()['session_id']
        for index, (name, data) in enumerate(payload.items()):
            client.put(f'/api/v1/upload-sessions/{sid}/files/{index}',
                       params={'name': name, 'offset': 0, 'size': len(data)}, content=data)
        reply = client.post(f'/api/v1/upload-sessions/{sid}/jobs', data={'models': 'total'})
    else:
        result = upload(client, payload)['result']
        reply = client.post(f"/api/v1/uploads/{result['upload_id']}/jobs",
                            data={'models': 'total', 'series_keys': result['series'][0]['key']})
    assert reply.status_code == 202, reply.text
    job, = [p.parent for p in portal.BASE.glob('*/job.json')]
    deadline = time.monotonic() + 20
    while portal.metadata(job)['status'] == 'staging' and time.monotonic() < deadline: time.sleep(.02)
    data = portal.metadata(job)
    assert data['status'] == 'queued', data
    images = [pydicom.dcmread(p, stop_before_pixels=True) for p in (job / 'input').iterdir()]
    assert len(images) == data['series']['slices'] == 12
    assert len({ds.SOPInstanceUID for ds in images}) == 12
    assert portal.input_manifest_complete(job, data)


def test_client_does_not_choose_a_series_that_is_not_one_volume():
    # One such series in the batch makes the portal refuse all of them.
    series = [{'series_uid': '1', 'modality': 'MR'}, {'series_uid': '2', 'modality': 'MR', 'volume_problem': 'two b-values'}]
    assert rtseg_client.select_series(series, modalities=['MR']) == series[:1]
    with pytest.raises(rtseg_client.ClientError, match='unavailable: 2'):
        rtseg_client.select_series(series, series_uids=['2'])


def test_client_downloads_again_when_the_connection_closes_early(tmp_path):
    # A cut download was saved as the result.
    payload, served = b'result package ' * 200_000, []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args): pass

        def do_GET(self):
            served.append(self.path)
            self.send_response(200); self.send_header('Content-Length', str(len(payload))); self.end_headers()
            self.wfile.write(payload[:len(payload) // 2] if len(served) == 1 else payload)

    with http.server.HTTPServer(('127.0.0.1', 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        client = rtseg_client.RTsegClient(f'http://127.0.0.1:{server.server_port}', sleep=lambda _: None)
        try: package = client.download('job-1', tmp_path / 'out.zip')
        finally: server.shutdown()
    assert package.read_bytes() == payload and len(served) == 2


def test_client_reports_damaged_compressed_data_as_a_failed_check(tmp_path):
    # zlib.error escaped as a traceback.
    package = tmp_path / 'damaged.zip'; content = bytes(range(256)) * 400
    record = {'path': 'a.bin', 'size': len(content), 'sha256': hashlib.sha256(content).hexdigest()}
    with zipfile.ZipFile(package, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('a.bin', content)
        z.writestr(rtseg_client.MANIFEST_NAME, json.dumps(
            {'schema': rtseg_client.MANIFEST_SCHEMA, 'schema_version': '1.0', 'files': [record]}))
    assert rtseg_client.verify_result_zip(package)
    data = bytearray(package.read_bytes()); data[35:45] = b'\xff' * 10
    package.write_bytes(data)
    with pytest.raises(rtseg_client.ManifestError, match='a.bin'):
        rtseg_client.verify_result_zip(package)


def test_client_reports_every_job_when_one_download_is_damaged(monkeypatch, tmp_path, capsys):
    class Client:
        def upload_files(self, files, progress): return 'session-1'
        def assess(self, session): return {'upload_id': 'upload-1', 'series': [{'key': 'a', 'modality': 'CT'}]}
        def submit(self, *args, **kwargs): return {'batch_id': 'b', 'jobs': [{'id': 'one'}, {'id': 'two'}]}
        def wait(self, job_id, **kwargs): return {'id': job_id, 'status': 'complete'}
        def download(self, job_id, target): target.write_bytes(b'not a ZIP')
    monkeypatch.setattr(rtseg_client, '_client', lambda args: Client())
    image = tmp_path / 'image.dcm'; image.write_bytes(b'x')
    code = rtseg_client.main(['submit', str(image), '--model', 'total', '--modality', 'CT', '--out', str(tmp_path)])
    jobs = json.loads(capsys.readouterr().out)['jobs']
    assert code == 1 and [job['id'] for job in jobs] == ['one', 'two']
    assert all('zip' in job['error'] for job in jobs)


@pytest.mark.parametrize('route', ['direct', 'assessed'])
def test_hidden_files_of_a_mac_do_not_make_an_mr_series_unavailable(portal, synthetic_ct, monkeypatch, route):
    # macOS adds an unreadable ._IMAGE.dcm beside an image.
    monkeypatch.setattr(portal, 'enqueue_jobs', lambda *a, **k: None)
    payload = {p.name: edited(p, Modality='MR') for p in sorted(synthetic_ct.iterdir())}
    payload['._slice-00.dcm'] = b'\x00\x05\x16\x07' + bytes(200)
    client = TestClient(portal.app)
    if route == 'direct':
        reply = client.post('/api/v1/jobs', data={'models': 'total_mr'},
                            files=[('files', (name, data)) for name, data in payload.items()])
        assert reply.status_code == 202, reply.text
    else:
        series, = upload(client, payload)['result']['series']
        assert not series.get('unavailable_reason') and series['slices'] == 12


@pytest.mark.parametrize('zipped', [False, True])
def test_images_with_very_long_names_can_be_uploaded(portal, synthetic_ct, zipped):
    # A stored name is longer than the uploaded one, so a name near the limit of the file system failed.
    payload = {'n' * 243 + p.name: p.read_bytes() for p in sorted(synthetic_ct.iterdir())}
    if zipped:
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, 'w') as z:
            for name, data in payload.items(): z.writestr(name, data)
        payload = {'ct.zip': archive.getvalue()}
    state = upload(TestClient(portal.app), payload)
    assert state['status'] == 'ready', state
    assert state['result']['series'][0]['slices'] == 12


@pytest.mark.parametrize('prompt', ['{"text": "liver", "note": NaN}', '{"text": "liver \\ud800"}'])
def test_a_prompt_that_the_job_record_cannot_show_is_refused(portal, prompt):
    # The job was accepted, and every request for its status then answered 500.
    items = {'voxtell_v1_1_text_prompted': {'prompt': 'text'}}
    with pytest.raises(portal.HTTPException) as refused:
        portal.validate_assessed_prompt(list(items), items, {'modality': 'CT', 'rows': 32, 'columns': 32, 'slices': 12}, prompt)
    assert refused.value.status_code == 400


def test_the_job_list_leaves_out_the_record_of_every_mr_image(portal):
    # About 900 bytes for each slice, in every refresh of the list, for up to 100 jobs.
    series = {'key': 'k', 'modality': 'MR', 'description': 'T2', 'hbv_options': [], 'instances': [{'sop_uid': '1.2.3'}]}
    make_job(portal, 'mr-job', series=series)
    client = TestClient(portal.app)
    assert client.get('/api/v1/jobs').json()['jobs'][0]['series'] == {'key': 'k', 'modality': 'MR', 'description': 'T2'}
    assert client.get('/api/v1/jobs/mr-job').json()['series'] == series


def test_staging_a_series_keeps_images_with_the_same_name_in_different_folders(synthetic_ct, tmp_path):
    # Media exports restart their names in every folder; the later images were lost, and the count hid it.
    source = tmp_path / 'media'
    for index, path in enumerate(sorted(synthetic_ct.iterdir())):
        folder = source / f'DIR{index // 6}'; folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, folder / f'IM{index % 6}')
    uid = pydicom.dcmread(source / 'DIR0/IM0', stop_before_pixels=True).SeriesInstanceUID
    script = Path(__file__).parents[1] / 'stage_dicom_series.py'
    for _ in range(2):  # A second run into the same folder adds nothing.
        done = subprocess.run([sys.executable, script, source, tmp_path / 'staged', uid], capture_output=True, text=True, check=True)
        assert done.stdout.strip() == '12'
        staged = [pydicom.dcmread(p, stop_before_pixels=True) for p in (tmp_path / 'staged').iterdir()]
        assert len({ds.SOPInstanceUID for ds in staged}) == len(staged) == 12


def test_one_model_that_cannot_be_checked_does_not_disable_the_others(monkeypatch):
    import model_preflight
    before = model_preflight.audit()
    def unreadable(task, *args, **kwargs): raise PermissionError(13, 'Permission denied', f'weights/{task}')
    monkeypatch.setattr(model_preflight, 'gtrc_verify_weights', unreadable)
    after = model_preflight.audit()
    broken = set(model_preflight.GTRC_TASKS)
    assert after.keys() == before.keys()
    assert {name: after[name] for name in after.keys() - broken} == {name: before[name] for name in before.keys() - broken}
    for name in broken:
        assert not after[name]['ready'] and 'Permission denied' in after[name]['missing'][0]


def test_a_manual_retry_does_not_count_from_the_failed_attempt(portal, monkeypatch):
    # The time between failure and retry counted as model time, and the automatic retry after a stall was spent.
    old = time.time() - 9000
    job = make_job(portal, 'stalled', status='failed', task_timings={'total': {'started': old, 'attempts': 2, 'status': 'failed'}},
                   stall_events=[{'task': 'total', 'action': 'retry', 'time': old}, {'task': 'total', 'action': 'failed', 'time': old}])
    monkeypatch.setattr(portal, 'enqueue_jobs', lambda *a, **k: None)
    monkeypatch.setattr(portal, 'TASK_MONITOR_SECONDS', .02)
    monkeypatch.setattr(portal, 'RTSEG_STALL_SECONDS', .1)
    assert TestClient(portal.app).post('/api/v1/jobs/stalled/retry').status_code == 202
    flag = job / 'second-attempt'
    code = f"import pathlib,time; p=pathlib.Path({str(flag)!r}); seen=p.exists(); p.touch(); time.sleep(0 if seen else 60)"
    portal.run_monitored_task(job, 'total', 1, 1, [sys.executable, '-c', code])
    data = portal.metadata(job)
    assert [event['action'] for event in data['stall_events']] == ['retry']
    assert data['task_timings']['total']['attempts'] == 2 and data['task_timings']['total']['duration'] < 1000


def test_a_full_disk_is_named_during_an_upload_and_the_upload_can_continue(portal, monkeypatch):
    # The browser showed "Internal Server Error".
    client = TestClient(portal.app, raise_server_exceptions=False)
    sid = client.post('/api/v1/upload-sessions').json()['session_id']
    send = lambda: client.put(f'/api/v1/upload-sessions/{sid}/files/0', params={'name': 'a.dcm', 'offset': 0, 'size': 3}, content=b'abc')
    original = Path.open
    def full(self, mode='r', *args, **kwargs):
        if mode == 'ab': raise OSError(errno.ENOSPC, 'No space left on device')
        return original(self, mode, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'open', full)
        reply = send()
    assert reply.status_code == 507 and 'disk' in reply.json()['detail']
    assert send().json() == {'received': 3, 'complete': True}
