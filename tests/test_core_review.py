"""Regression tests for defects found in the 1.2.0 review of the portal core. Synthetic data only."""
import asyncio
import json
import shutil
import subprocess
import threading
import time
import zipfile

import pydicom
import pytest
from fastapi.testclient import TestClient
from pydicom.uid import generate_uid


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
