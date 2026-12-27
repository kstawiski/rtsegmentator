"""CPU tests: SSH and model processes are replaced by deterministic fakes."""
import json
import shlex
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from nv_reason_ct_report import TASK, write_report
from system_helpers import write_program

ROOT = Path(__file__).parents[1]


def job_at(portal, models):
    job = portal.BASE / 'remote-test'
    (job / 'input').mkdir(parents=True)
    (job / 'output').mkdir()
    (job / 'input/image.dcm').write_bytes(b'synthetic input')
    (job / 'job.json').write_text(json.dumps({'id':job.name, 'models':models, 'status':'queued',
                                              'input_manifest':portal.job_input_manifest(job)}))
    return job


VERSION_FILE = (ROOT / 'rtseg_version.py').read_text()


def draft(job):
    write_report(job / 'output/report', dict(status='not_generated', reason='Synthetic refusal',
                 coverage={}, regions=[], segmentation_summary=[]))


@pytest.mark.parametrize('mode', ['local', 'auto'])
def test_routes_report_last_and_keeps_other_tasks_local(portal, monkeypatch, mode):
    monkeypatch.setattr(portal, 'WORKER_MODE', mode)
    monkeypatch.setattr(portal, 'REMOTE_GPU_TASKS', {TASK})
    job = job_at(portal, [TASK, 'total', 'body'])
    calls = []
    def local(job, task, *args):
        calls.append(('local', task))
        (job / 'output' / (task + '_RTSTRUCT.dcm')).write_bytes(task.encode())
    def remote(job, task, *args):
        calls.append(('remote', task))
        assert (job / 'output/total_RTSTRUCT.dcm').exists()
        draft(job)
    monkeypatch.setattr(portal, 'run_local_task', local)
    monkeypatch.setattr(portal, 'run_remote_gpu_task', remote)
    portal.process(job)
    assert calls == [('local','total'), ('local','body'), ('remote',TASK)]
    assert portal.metadata(job)['status'] == 'complete'
    assert portal.metadata(job)['report_status'] == 'not_generated'
    assert (job / 'output/total_RTSTRUCT.dcm').read_bytes() == b'total'


def test_transfer_and_task_scoped_retrieval_cleanup(portal, monkeypatch):
    job = job_at(portal, ['total', TASK])
    (job / 'input_ct').mkdir()
    (job / 'prompt.json').write_text('{}')
    contour = job / 'output/total_RTSTRUCT.dcm'; contour.write_bytes(b'keep me')
    (job / 'output/prostate_sbrt_crop').mkdir()
    (job / 'output/report').mkdir()
    assert portal.worker_archive_members(job, [TASK]) == ['input','input_ct','job.json','prompt.json','output/total_RTSTRUCT.dcm']
    assert portal.worker_archive_members(job, ['body']) == ['input','input_ct','job.json','prompt.json']
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if command[0] == 'scp': draft(job)
        return SimpleNamespace(returncode=0, stdout=VERSION_FILE)
    monkeypatch.setattr(portal.subprocess, 'run', run)
    monkeypatch.setattr(portal, 'transfer_to_worker', lambda *args: calls.append(['transfer', args[2]]))
    monkeypatch.setattr(portal, 'run_worker_task', lambda *args: calls.append(['inference', args[2]]))
    portal.run_remote_gpu_task(job, TASK, 2, 2)
    tar = next(c for c in calls if c[0] == 'tar')
    assert tar[5:] == portal.worker_archive_members(job, [TASK])
    retrieval = next(i for i,c in enumerate(calls) if c[0] == 'scp')
    # The first rm -rf resets this task's output before the transfer; the last removes the worker job.
    cleanup = max(i for i,c in enumerate(calls) if c[0] == 'ssh' and 'rm -rf' in c[-1])
    assert calls[retrieval][-2].endswith('/output/report')
    assert retrieval < cleanup
    assert contour.read_bytes() == b'keep me'
    assert not (job / 'selected-series.tar').exists()
    assert not portal.metadata(job)['remote_results_retained']
    calls.clear()
    portal.retrieve_worker_results(job, '/jobs/test', 'body')
    assert next(c for c in calls if c[0] == 'scp')[-2].endswith('/output/body_RTSTRUCT.dcm*')


def test_failed_retrieval_retains_remote_directory(portal, monkeypatch):
    job = job_at(portal, [TASK]); (job / 'output/total_RTSTRUCT.dcm').write_bytes(b'keep')
    monkeypatch.setattr(portal, 'reset_task_output', lambda *args: None)
    monkeypatch.setattr(portal, 'prepare_worker_job', lambda *args: None)
    monkeypatch.setattr(portal, 'run_worker_task', lambda *args: None)
    def fail(*args): raise RuntimeError('worker disconnected')
    monkeypatch.setattr(portal, 'retrieve_worker_results', fail)
    deletions = []
    monkeypatch.setattr(portal, 'remove_worker_job', lambda *args: deletions.append(args))
    with pytest.raises(RuntimeError, match='disconnected'): portal.run_remote_gpu_task(job, TASK, 1, 1)
    assert not deletions
    assert portal.metadata(job)['remote_results_retained']
    assert portal.metadata(job)['remote_task_active'] == TASK
    assert (job / 'output/total_RTSTRUCT.dcm').read_bytes() == b'keep'


def test_ssh_command_quotes_paths_and_times_out_with_remote_stop(portal, monkeypatch):
    job = job_at(portal, [TASK])
    monkeypatch.setattr(portal, 'REMOTE_RUNNER', '/app with spaces/run_task.py')
    monkeypatch.setattr(portal, 'REMOTE_MODEL_ROOT', '/models with spaces')
    monkeypatch.setattr(portal, 'REMOTE_NV_REASON_CT_COVERAGE_MODE', 'full')
    monkeypatch.setattr(portal, 'TASK_TIME_LIMIT_SECONDS', 1)
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(portal, 'time', SimpleNamespace(time=portal.time.time, monotonic=lambda: clock.now))
    calls = []
    class Process:
        def __init__(self, command, **kwargs):
            self.args = command; calls.append(('popen',command))
            clock.now = 2.  # Expire the budget after the SSH client has started.
        def poll(self): return None
    monkeypatch.setattr(portal.subprocess, 'Popen', Process)
    monkeypatch.setattr(portal, 'stop_remote_task', lambda *args: calls.append(('remote_stop',args)))
    monkeypatch.setattr(portal, 'stop_process_tree', lambda *args: calls.append(('local_stop',args)))
    with pytest.raises(subprocess.TimeoutExpired): portal.run_worker_task(job, '/jobs/example', TASK, 1, 1)
    assert [x[0] for x in calls] == ['popen','remote_stop','local_stop']
    command = calls[0][1]
    assert 'BatchMode=yes' in command
    remote = shlex.split(command[-1])
    assert 'RTSEG_MODEL_ROOT=/models with spaces' in remote
    assert 'RTSEG_NV_REASON_CT_COVERAGE_MODE=full' in remote
    assert remote[-3:] == ['/app with spaces/run_task.py','/jobs/example',TASK]
    assert calls[1][1] == ('/jobs/example', TASK)


def preflight_mock(portal, monkeypatch, remote_value=None, remote_error=None, version=None):
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if command[0] == 'ssh':
            if remote_error: raise remote_error
            return SimpleNamespace(stdout=json.dumps({'@version': version or portal.__version__, **remote_value}), returncode=0)
        if any('model_preflight.py' in x for x in command):
            # Local acceptance must have no effect on the routed report's gate.
            value = {'@version': portal.__version__, TASK: {'ready':True,'acceptance_ready':True, 'orientation_ready':True}}
        else: value = {'tasks':['total'], 'licensed':[]}
        return SimpleNamespace(stdout=json.dumps(value), returncode=0)
    monkeypatch.setattr(portal.subprocess, 'run', run)
    monkeypatch.setattr(portal, 'ENABLED_EXTERNAL_MODELS', {TASK})
    monkeypatch.setattr(portal, 'REMOTE_GPU_TASKS', {TASK})
    return calls


def test_remote_preflight_cached_and_separate_acceptance(portal, monkeypatch):
    calls = preflight_mock(portal, monkeypatch, {TASK:{'ready':True,'acceptance_ready':False, 'orientation_ready':True}})
    for _ in range(3):
        items = {x['name']:x for x in portal.tasks()['tasks']}
        assert not items[TASK]['enabled']
        assert items[TASK]['status'] == 'report_acceptance_pending'
        assert items['total']['enabled']
    assert len([c for c in calls if c[0] == 'ssh']) == 1
    preflight_mock(portal, monkeypatch, {TASK:{'ready':True,'acceptance_ready':True, 'orientation_ready':False}})
    assert next(x for x in portal.refresh_catalog()['tasks'] if x['name'] == TASK)['enabled']


@pytest.mark.parametrize('failure', [OSError('unreachable'), subprocess.TimeoutExpired('ssh', 1), ValueError('bad JSON')])
def test_unreachable_remote_disables_only_routed_task(portal, monkeypatch, failure):
    preflight_mock(portal, monkeypatch, remote_error=failure)
    items = {x['name']:x for x in portal.tasks()['tasks']}
    assert not items[TASK]['enabled']
    assert items[TASK]['status'] == 'remote_worker_unreachable_or_preflight_failed'
    assert items['total']['enabled']


@pytest.mark.parametrize('reachable', [True, False])
def test_health_reports_remote_worker(portal, monkeypatch, reachable):
    monkeypatch.setattr(portal, 'REMOTE_GPU_TASKS', {TASK})
    monkeypatch.setattr(portal, 'gpu_memory_mb', lambda: (100,200))
    def run(*args, **kwargs):
        if not reachable: raise subprocess.TimeoutExpired('ssh', 5)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(portal.subprocess, 'run', run)
    response = TestClient(portal.app).get('/api/v1/health')
    assert response.status_code == 200
    value = response.json()
    assert value['remote_worker_reachable'] is reachable
    assert value['remote_gpu_tasks'] == [TASK]
    assert value['status'] == ('ok' if reachable else 'degraded')
    assert value['worker_reachable']  # Local runtime status is independent.


@pytest.mark.parametrize('mode', ['colab', 'auto'])
def test_health_reports_a_silent_colab(portal, monkeypatch, mode):
    monkeypatch.setattr(portal, 'WORKER_MODE', mode)
    monkeypatch.setattr(portal, 'gpu_memory_mb', lambda: (None, None))
    def run(command, **kwargs):
        if command[0] == 'nvidia-smi': return SimpleNamespace(returncode=0)
        raise subprocess.TimeoutExpired('colab', 20)
    monkeypatch.setattr(portal.subprocess, 'run', run)
    value = portal.health()
    assert value['status'] == 'degraded' and value['worker_reachable'] is False


def test_cleanup_continues_after_an_error(portal, monkeypatch):
    calls = []
    def cleanup():
        calls.append(1)
        raise OSError('disk full')
    def sleep(seconds):
        if len(calls) == 2: raise KeyboardInterrupt
    monkeypatch.setattr(portal, 'cleanup_once', cleanup)
    monkeypatch.setattr(portal.time, 'sleep', sleep)
    with pytest.raises(KeyboardInterrupt): portal.cleanup_loop()
    assert len(calls) == 2


def test_no_remote_configuration_makes_no_ssh_calls(portal, monkeypatch):
    monkeypatch.setattr(portal, 'REMOTE_GPU_TASKS', set())
    monkeypatch.setattr(portal, 'gpu_memory_mb', lambda: (None,None))
    def fail(*args, **kwargs): raise AssertionError('Unexpected SSH call')
    monkeypatch.setattr(portal.subprocess, 'run', fail)
    assert portal.health()['remote_worker_reachable'] is None
    job = job_at(portal, ['total'])
    monkeypatch.setattr(portal, 'run_local_task', lambda *args: (job / 'output/total_RTSTRUCT.dcm').write_bytes(b'result'))
    portal.process(job)
    assert portal.metadata(job)['status'] == 'complete'


@pytest.mark.parametrize('resuming', [False, True])
def test_auto_colab_fallback_finishes_before_remote_report(portal, monkeypatch, resuming):
    monkeypatch.setattr(portal, 'WORKER_MODE', 'auto')
    monkeypatch.setattr(portal, 'REMOTE_GPU_TASKS', {TASK})
    monkeypatch.setattr(portal, 'GPU_RELEASE_COMMAND', '')
    job = job_at(portal, ['total',TASK])
    if resuming: portal.save_metadata(job, fallback_reason='gpu_oom', app_version=portal.__version__)
    calls = []
    def oom(*args): calls.append('local'); raise RuntimeError('CUDA out of memory')
    def colab(job, tasks, finalize):
        calls.append('colab'); assert tasks == ['total'] and not finalize
        (job / 'output/total_RTSTRUCT.dcm').write_bytes(b'colab')
    def remote(job, *args): calls.append('report'); draft(job)
    monkeypatch.setattr(portal, 'run_local_task', oom)
    monkeypatch.setattr(portal, 'run_colab_job_on_nfs_worker', colab)
    monkeypatch.setattr(portal, 'run_remote_gpu_task', remote)
    portal.process(job)
    assert calls == (['colab','report'] if resuming else ['local','colab','report'])
    assert portal.metadata(job)['status'] == 'complete'


def test_colab_does_not_advertise_report_even_if_allowlisted(portal, monkeypatch):
    monkeypatch.setattr(portal, 'COLAB_EXTERNAL_TASKS', {TASK})
    assert not portal.colab_capable(TASK)


def test_restart_stops_remote_before_retrieval_and_preserves_contours(portal, monkeypatch):
    monkeypatch.setattr(portal, 'REMOTE_GPU_TASKS', {TASK})
    job = job_at(portal, ['total',TASK]); contour = job / 'output/total_RTSTRUCT.dcm'; contour.write_bytes(b'kept')
    portal.save_metadata(job, status='processing', remote_task_active=TASK, completed_models=['total'])
    calls = []
    monkeypatch.setattr(portal, 'stop_remote_task', lambda *args: calls.append('stop'))
    def recover(job, *args): calls.append('retrieve'); draft(job)
    monkeypatch.setattr(portal, 'recover_remote_results', recover)
    monkeypatch.setattr(portal.threading, 'Thread', lambda **kwargs: SimpleNamespace(start=lambda: calls.append('requeue')))
    portal.recover_interrupted_jobs()
    assert calls == ['stop','retrieve','requeue']
    assert contour.read_bytes() == b'kept'
    assert portal.metadata(job)['report_status'] == 'pending'


@pytest.mark.parametrize('orchestrator,method', [('direct','run_colab_job'),('worker','run_colab_job_via_worker'),('nfs','run_colab_job_on_nfs_worker')])
def test_non_report_colab_routing_preserved(portal, monkeypatch, orchestrator, method):
    job=job_at(portal,['total'])
    monkeypatch.setattr(portal,'WORKER_MODE','colab')
    monkeypatch.setattr(portal,'COLAB_ORCHESTRATOR',orchestrator)
    monkeypatch.setattr(portal,'REMOTE_GPU_TASKS',{TASK})
    calls=[]
    monkeypatch.setattr(portal,method,lambda *args: calls.append(method))
    monkeypatch.setattr(portal,'run_remote_gpu_task',lambda *args: pytest.fail('Unexpected SSH route'))
    portal.process(job)
    assert calls == [method]


def test_non_report_local_empty_prediction_and_crop_note_preserved(portal, monkeypatch):
    job=job_at(portal,['total'])
    portal.save_metadata(job,postprocess=['prostate_sbrt_crop'])
    monkeypatch.setattr(portal,'REMOTE_GPU_TASKS',{TASK})
    def empty(*args): raise RuntimeError('empty prediction: no RTSTRUCT created')
    monkeypatch.setattr(portal,'run_local_task',empty)
    portal.process(job)
    data=portal.metadata(job)
    assert data['status']=='complete' and data['no_structures_found']==['total']
    assert 'no prostate ROI' in data['postprocess_notes'][0]


def test_remote_native_preflight_is_authoritative(portal,monkeypatch):
    calls=preflight_mock(portal,monkeypatch,{'total':{'ready':False,'missing':['TotalSegmentator runtime'],'native':True}})
    monkeypatch.setattr(portal,'REMOTE_GPU_TASKS',{'total'})
    item=next(x for x in portal.tasks()['tasks'] if x['name']=='total')
    assert not item['enabled'] and item['status']=='dependencies_missing'
    command=next(c for c in calls if c[0]=='ssh')
    assert shlex.split(command[-1])[-2:]==['--tasks','total']


def test_slow_worker_cleanup_after_retrieval_does_not_fail_task(portal, monkeypatch):
    job = job_at(portal, [TASK])
    monkeypatch.setattr(portal, 'prepare_worker_job', lambda *args: None)
    monkeypatch.setattr(portal, 'reset_task_output', lambda *args: None)
    monkeypatch.setattr(portal, 'run_worker_task', lambda *args: None)
    retrieved = []
    monkeypatch.setattr(portal, 'retrieve_worker_results', lambda *args: retrieved.append(args) or draft(job))
    def slow(*args, **kwargs): raise subprocess.TimeoutExpired('ssh', kwargs.get('timeout', 30))
    monkeypatch.setattr(portal, 'remove_worker_job', slow)
    portal.run_remote_gpu_task(job, TASK, 1, 1)
    assert len(retrieved) == 1
    meta = portal.metadata(job)
    assert meta['remote_cleanup_pending'] and not meta['remote_results_retained']
    assert meta['remote_task_active'] is None


def test_cleanup_uses_the_longer_post_retrieval_timeout(portal, monkeypatch):
    job = job_at(portal, [TASK]); calls = []
    monkeypatch.setattr(portal.subprocess, 'run', lambda command, **kw: calls.append(kw) or SimpleNamespace(returncode=0))
    portal.cleanup_worker_job(job, '/jobs/test')
    assert calls[0]['timeout'] == portal.REMOTE_CLEANUP_TIMEOUT_SECONDS >= 300
    assert portal.metadata(job)['remote_cleanup_pending'] is False


def test_retention_removes_pending_worker_copies_and_requeues_failures(portal, monkeypatch):
    job = job_at(portal, [TASK])
    # Retention removes only finished jobs; active ones are left to recovery and the watchdog.
    portal.save_metadata(job, created=0, status='complete', remote_cleanup_pending=True)
    attempts = []
    def run(command, **kw):
        attempts.append(command)
        raise subprocess.TimeoutExpired('ssh', kw['timeout'])
    monkeypatch.setattr(portal.subprocess, 'run', run)
    portal.cleanup_once()
    assert not job.exists()
    remote = f"{portal.REMOTE_BASE}/{job.name}"
    assert remote in attempts[0][-1] or remote in attempts[0]
    queue = portal.BASE / portal.REMOTE_CLEANUP_QUEUE
    assert json.loads(queue.read_text()) == [remote]
    monkeypatch.setattr(portal.subprocess, 'run', lambda command, **kw: SimpleNamespace(returncode=0))
    portal.cleanup_once()
    assert not queue.exists()


def test_retention_queues_the_worker_copy_of_a_leftover_before_deleting_it(portal, monkeypatch):
    leftover = portal.BASE / portal.EXPIRED_DIR / 'interrupted'
    leftover.mkdir(parents=True)
    (leftover / 'job.json').write_text('{"remote_results_retained": true}')
    remote = f"{portal.REMOTE_BASE}/interrupted"
    removed, commands, rmtree = [], [], portal.shutil.rmtree
    def delete(path, **kwargs):
        removed.append(json.loads((portal.BASE / portal.REMOTE_CLEANUP_QUEUE).read_text()))
        rmtree(path, **kwargs)
    monkeypatch.setattr(portal.shutil, 'rmtree', delete)
    monkeypatch.setattr(portal.subprocess, 'run', lambda command, **kw: commands.append(command[-1]))
    portal.cleanup_once()
    assert removed == [[remote]] and not leftover.exists()
    assert len(commands) == 1 and remote in commands[0]


@pytest.mark.parametrize('task_name', ['gtrc_psma_petct_ttb', 'gtrc_fdg_petct_ttb'])
def test_routed_gtrc_petct_task_retrieves_rtstruct_and_prefixed_sidecars(portal, monkeypatch, task_name):
    job = job_at(portal, [task_name])
    (job / 'input_ct').mkdir()
    assert 'input_ct' in portal.worker_archive_members(job, [task_name])
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        if command[0] == 'scp':
            for suffix in ('', '.lesions.json', '.provenance.json', '.ttb_mask.nii.gz'):
                (job / 'output' / f'{task_name}_RTSTRUCT.dcm{suffix}').write_bytes(b'gtrc-out')
        return SimpleNamespace(returncode=0, stdout=VERSION_FILE)
    monkeypatch.setattr(portal.subprocess, 'run', run)
    monkeypatch.setattr(portal, 'transfer_to_worker', lambda *args: calls.append(['transfer', args[2]]))
    monkeypatch.setattr(portal, 'run_worker_task', lambda *args: calls.append(['inference', args[2]]))
    portal.run_remote_gpu_task(job, task_name, 1, 1)
    scp_cmd = next(c for c in calls if c[0] == 'scp')
    assert scp_cmd[-2].endswith(f'/output/{task_name}_RTSTRUCT.dcm*')
    for suffix in ('', '.lesions.json', '.provenance.json', '.ttb_mask.nii.gz'):
        assert (job / 'output' / f'{task_name}_RTSTRUCT.dcm{suffix}').is_file()


def test_routed_gtrc_petct_empty_prediction_retrieves_prefixed_sidecars_and_records_note(portal, monkeypatch):
    task_name = 'gtrc_fdg_petct_ttb'
    job = job_at(portal, [task_name])
    monkeypatch.setattr(portal, 'REMOTE_GPU_TASKS', {task_name})
    monkeypatch.setattr(portal, 'prepare_worker_job', lambda *args: None)
    monkeypatch.setattr(portal, 'reset_task_output', lambda *args: None)
    def run_empty(*args):
        raise RuntimeError(f'{task_name}: empty prediction: no RTSTRUCT created')
    monkeypatch.setattr(portal, 'run_worker_task', run_empty)
    def retrieve_sidecars(j, remote_job, t):
        (j / 'output' / f'{t}_RTSTRUCT.dcm.lesions.json').write_text('{"empty_prediction": true}\n')
        (j / 'output' / f'{t}_RTSTRUCT.dcm.ttb_mask.nii.gz').write_bytes(b'empty-mask')
    monkeypatch.setattr(portal, 'retrieve_worker_results', retrieve_sidecars)
    monkeypatch.setattr(portal, 'cleanup_worker_job', lambda *args: None)
    portal.process(job)
    meta = portal.metadata(job)
    assert meta['status'] == 'complete'
    assert meta['no_structures_found'] == [task_name]
    assert (job / 'output' / f'{task_name}_RTSTRUCT.dcm.lesions.json').is_file()
    assert (job / 'output' / f'{task_name}_RTSTRUCT.dcm.ttb_mask.nii.gz').is_file()


def worker_answers(portal, monkeypatch, *answers):
    """SSH probes give each answer in turn. An Event holds the probe until the test sets it."""
    calls, answers = [], list(answers)
    def run(command, **kwargs):
        calls.append(command)
        assert kwargs['timeout'] <= 10
        answer = answers.pop(0)
        if isinstance(answer, threading.Event):
            answer.wait(10)
            answer = subprocess.TimeoutExpired('ssh', 6)
        if isinstance(answer, Exception): raise answer
        return SimpleNamespace(returncode=answer[0], stdout=answer[1])
    monkeypatch.setattr(portal, 'WORKER_MODE', 'ssh')
    monkeypatch.setattr(portal.subprocess, 'run', run)
    return calls


@pytest.mark.parametrize('answer,expected', [
    ((0, '20123, 24564\n'), (True, 20123, 24564)),
    ((0, ''), (True, None, None)), ((0, '[N/A], [N/A]\n'), (True, None, None)),
    ((255, ''), (False, None, None)), (subprocess.TimeoutExpired('ssh', 6), (False, None, None))])
def test_health_reports_ssh_worker_gpu(portal, monkeypatch, answer, expected):
    calls = worker_answers(portal, monkeypatch, answer)
    health = portal.health()
    assert (health['worker_reachable'], health['gpu_free_mb'], health['gpu_total_mb']) == expected
    assert health['remote_worker_reachable'] is expected[0]
    assert len(calls) == 1 and 'nvidia-smi' in calls[0][-1]
    # The GPU a job would get: the first one CUDA offers it.
    assert '-i "${gpu:-0}"' in calls[0][-1] and 'gpu=${CUDA_VISIBLE_DEVICES%%,*}' in calls[0][-1]
    portal.health()
    assert len(calls) == 1  # The answer is reused for a while.


def test_health_does_not_wait_for_a_slow_worker(portal, monkeypatch):
    held = threading.Event()
    calls = worker_answers(portal, monkeypatch, (0, '1000, 2000'), held)
    assert portal.health()['worker_reachable'] is True
    monkeypatch.setattr(portal, 'WORKER_PROBE_TTL', -1)
    monkeypatch.setattr(portal, 'WORKER_PROBE_WAIT', .05)
    try:
        started = time.monotonic()
        assert portal.health()['gpu_free_mb'] == 1000 and portal.health()['worker_reachable'] is True
        assert time.monotonic() - started < 3
        assert len(calls) == 2  # One probe at a time.
    finally:
        held.set()
    monkeypatch.setattr(portal, 'WORKER_PROBE_TTL', 60)
    portal.worker_probe['future'].result(5)
    assert portal.health()['worker_reachable'] is False


@pytest.mark.parametrize('answered_before', [False, True])
def test_health_answers_while_a_probe_hangs(portal, monkeypatch, answered_before):
    held = threading.Event()
    calls = worker_answers(portal, monkeypatch, *[(0, '1000, 2000')] * answered_before, held)
    if answered_before: assert portal.health()['worker_reachable'] is True
    monkeypatch.setattr(portal, 'WORKER_PROBE_TTL', -1)
    monkeypatch.setattr(portal, 'WORKER_PROBE_LIMIT', .2)
    try:
        started = time.monotonic()
        for _ in range(3):
            health = portal.health()
            assert health['worker_reachable'] is False and health['gpu_free_mb'] is None
        assert time.monotonic() - started < 3
        assert len(calls) == 1 + answered_before  # No second probe beside the hanging one.
    finally:
        held.set()


def test_a_probe_that_used_up_its_time_gives_no_answer(portal, monkeypatch):
    """The Windows clock moves in steps of 16 ms, so it can still show the time before the wait."""
    held = threading.Event()
    worker_answers(portal, monkeypatch, (0, '1000, 2000'), held)
    assert portal.health()['worker_reachable'] is True
    monkeypatch.setattr(portal, 'WORKER_PROBE_TTL', -1)
    monkeypatch.setattr(portal, 'WORKER_PROBE_LIMIT', .1)
    now = time.monotonic()
    monkeypatch.setattr(portal.time, 'monotonic', lambda: now)
    try: assert portal.health()['worker_reachable'] is False
    finally: held.set()


def test_an_old_worker_answer_is_not_reported(portal, monkeypatch):
    worker_answers(portal, monkeypatch, (0, '1000, 2000'), (255, ''))
    portal.health()
    portal.worker_probe['started'] -= 3600
    monkeypatch.setattr(portal, 'WORKER_PROBE_WAIT', 0)
    assert portal.health()['worker_reachable'] is False


@pytest.mark.parametrize('devices,expected', [(None, (1000, 24000)), ('', (1000, 24000)), ('1,0', (30000, 80000)), ('7', (None, None))])
def test_local_gpu_memory_is_that_of_the_gpu_a_job_uses(portal, monkeypatch, tmp_path, devices, expected):
    (tmp_path / 'bin').mkdir()
    tool = write_program(tmp_path / 'bin/nvidia-smi', """import sys
memory = {'0': '1000, 24000', '1': '30000, 80000'}
gpu = sys.argv[sys.argv.index('-i') + 1] if '-i' in sys.argv else None
print('\\n'.join(memory.values()) if gpu is None else memory.get(gpu, ''))
sys.exit(gpu not in (None, *memory))
""")
    monkeypatch.setenv('PATH', str(tool.parent), prepend=portal.os.pathsep)
    if portal.WINDOWS:  # It looks only for nvidia-smi.exe in PATH.
        run = subprocess.run
        monkeypatch.setattr(portal.subprocess, 'run', lambda command, **options: run([str(tool), *command[1:]], **options))
    if devices is None: monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    else: monkeypatch.setenv('CUDA_VISIBLE_DEVICES', devices)
    monkeypatch.setattr(portal, 'WORKER_MODE', 'local')
    monkeypatch.setattr(portal, 'REMOTE_GPU_TASKS', set())
    health = portal.health()
    assert (health['gpu_free_mb'], health['gpu_total_mb']) == expected


def test_release_waits_for_the_gpu_a_job_uses(portal, monkeypatch):
    # GPU 1 is free from the start. Only GPU 0 counts, and it frees at the second look.
    looks = []
    def run(command, **kwargs):
        if command[0] != 'nvidia-smi': return SimpleNamespace(returncode=0, stdout='', stderr='')
        looks.append(command)
        rows = [f'{23000 if len(looks) > 2 else 500}, 24000', '79000, 80000']
        return SimpleNamespace(returncode=0, stdout=rows[int(command[-1])] if '-i' in command else '\n'.join(rows))
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    monkeypatch.setattr(portal, 'GPU_RELEASE_COMMAND', 'release')
    monkeypatch.setattr(portal.subprocess, 'run', run)
    monkeypatch.setattr(portal.time, 'sleep', lambda seconds: None)
    job = job_at(portal, ['total'])
    portal.release_worker_gpu(job, 'total')
    assert portal.metadata(job)['gpu_free_mb'] == 23000 and len(looks) == 3


def oom_then_colab_outage(portal, monkeypatch, commands):
    """total succeeds on the worker GPU, body exhausts it, and the Colab orchestrator then fails."""
    monkeypatch.setattr(portal, 'WORKER_MODE', 'auto')
    monkeypatch.setattr(portal, 'GPU_RELEASE_COMMAND', '')
    def local(job, task, *args):
        if task == 'body': raise RuntimeError('CUDA out of memory')
        (job / 'output' / (task + '_RTSTRUCT.dcm')).write_bytes(task.encode())
    class Orchestrator:
        returncode = 1
        def __init__(self, command, **kwargs): commands.append(command)
        def poll(self): return 1
    monkeypatch.setattr(portal, 'run_local_task', local)
    monkeypatch.setattr(portal.subprocess, 'Popen', Orchestrator)


def test_failed_colab_fallback_keeps_the_requested_models_for_retry(portal, monkeypatch):
    job = job_at(portal, ['total', 'body']); commands = []
    oom_then_colab_outage(portal, monkeypatch, commands)
    portal.process(job)
    assert portal.metadata(job)['status'] == 'failed'
    assert commands[0][commands[0].index('--tasks'):] == ['--tasks', 'body']
    assert portal.metadata(job)['models'] == ['total', 'body']
    monkeypatch.setattr(portal, 'enqueue_jobs', lambda *args: None)
    monkeypatch.setattr(portal, 'run_local_task', lambda job, task, *args:
                        (job / 'output' / (task + '_RTSTRUCT.dcm')).write_bytes(task.encode()))
    portal.retry_job(job.name); portal.process(job)
    assert portal.metadata(job)['status'] == 'complete'
    assert {p.name for p in (job / 'output').iterdir()} == {'total_RTSTRUCT.dcm', 'body_RTSTRUCT.dcm'}


def test_resumed_colab_fallback_sends_only_unfinished_models(portal, monkeypatch):
    job = job_at(portal, ['total', 'lung_vessels', 'body'])
    (job / 'output/total_RTSTRUCT.dcm').write_bytes(b'finished on the worker')
    portal.save_metadata(job, fallback_reason='gpu_oom', completed_models=['total', 'lung_vessels'], app_version=portal.__version__)
    monkeypatch.setattr(portal, 'WORKER_MODE', 'auto')
    sent = []
    monkeypatch.setattr(portal, 'run_colab_job_on_nfs_worker', lambda job, tasks, finalize: sent.extend(tasks) or
                        (job / 'output/body_RTSTRUCT.dcm').write_bytes(b'colab'))
    portal.process(job)
    assert sent == ['body']
    assert portal.metadata(job)['no_structures_found'] == ['lung_vessels']


def test_a_failure_after_the_fallback_keeps_what_colab_brought(portal, monkeypatch):
    monkeypatch.setattr(portal, 'WORKER_MODE', 'auto')
    monkeypatch.setattr(portal, 'REMOTE_GPU_TASKS', {TASK})
    monkeypatch.setattr(portal, 'GPU_RELEASE_COMMAND', '')
    job = job_at(portal, ['total', TASK])
    def oom(*args): raise RuntimeError('CUDA out of memory')
    def report(*args): raise RuntimeError('Synthetic failure of the report')
    monkeypatch.setattr(portal, 'run_local_task', oom)
    monkeypatch.setattr(portal, 'run_colab_job_on_nfs_worker', lambda job, tasks, finalize:
                        (job / 'output/total_RTSTRUCT.dcm').write_bytes(b'colab'))
    monkeypatch.setattr(portal, 'run_remote_gpu_task', report)
    portal.process(job)
    record = portal.metadata(job)
    assert record['status'] == 'failed' and record['partial_results']
    assert record['completed_models'] == ['total']
    assert (job / 'output/total_RTSTRUCT.dcm').read_bytes() == b'colab'


@pytest.mark.parametrize('finished', [True, False])
def test_a_second_transfer_can_save_a_finished_model(portal, monkeypatch, finished):
    job = job_at(portal, ['total'])
    transfers = []
    def run(*args):
        if not finished: raise RuntimeError('The model failed')
    def recover(*args):
        transfers.append(args)
        if finished and len(transfers) == 1: raise OSError('connection lost')
    monkeypatch.setattr(portal, 'reset_task_output', lambda *args: None)
    monkeypatch.setattr(portal, 'prepare_worker_job', lambda *args: None)
    monkeypatch.setattr(portal, 'run_worker_task', run)
    monkeypatch.setattr(portal, 'recover_remote_results', recover)
    if finished:
        portal.run_remote_gpu_task(job, 'total', 1, 1)
        assert len(transfers) == 2
    else:
        with pytest.raises(RuntimeError, match='The model failed'):
            portal.run_remote_gpu_task(job, 'total', 1, 1)


def test_a_worker_with_other_program_files_offers_no_models(portal, monkeypatch):
    ready = {TASK: {'ready': True, 'acceptance_ready': True, 'orientation_ready': True}}
    preflight_mock(portal, monkeypatch, ready, version='1.2.0')
    items = {x['name']: x for x in portal.refresh_catalog()['tasks']}
    assert not items[TASK]['enabled'] and items['total']['enabled']
    assert 'version 1.2.0' in items[TASK]['remote_preflight_error']
    monkeypatch.setattr(portal, 'WORKER_MODE', 'ssh')
    monkeypatch.setattr(portal, 'REMOTE_GPU_TASKS', set())
    items = {x['name']: x for x in portal.refresh_catalog()['tasks']}
    assert not any(item['enabled'] for item in items.values())
    assert items['total']['status'] == 'worker_has_another_version'
    # Versions before 1.3 did not print their version.
    with pytest.raises(portal.WorkerVersionError, match='before 1.3.0'):
        portal.read_preflight('{"total": {"ready": true}}')


def old_job(portal, models, modality='CT', **changes):
    job = job_at(portal, models)
    portal.save_metadata(job, status='failed', series={'modality': modality}, **changes)
    return job


def test_a_job_of_an_earlier_version_runs_completely_again(portal, monkeypatch):
    job = old_job(portal, ['total', 'body'], completed_models=['total'], empty_models=['body'], app_version='1.2.0', remote_results_retained=True, remote_task_active='body')
    (job / 'output/total_RTSTRUCT.dcm').write_bytes(b'old')
    ran = []
    def run(job, task, *args):
        ran.append(task); (job / 'output' / f'{task}_RTSTRUCT.dcm').write_bytes(b'new')
    monkeypatch.setattr(portal, 'enqueue_jobs', lambda *args: None)
    monkeypatch.setattr(portal, 'run_local_task', run)
    portal.retry_job(job.name); portal.process(job)
    record = portal.metadata(job)
    assert ran == ['total', 'body'] and record['status'] == 'complete' and record['no_structures_found'] == []
    assert record['app_version'] == portal.__version__ and not record['remote_results_retained'] and record['remote_cleanup_pending']


@pytest.mark.parametrize('way', ['cancelled in the queue', 'retried and cancelled', 'interrupted too often', 'not fetched'])
def test_old_contours_never_get_into_a_package_of_this_version(portal, monkeypatch, way):
    job = old_job(portal, ['total', TASK], completed_models=['total'], app_version='1.2.0')
    (job / 'output/total_RTSTRUCT.dcm').write_bytes(b'old')
    monkeypatch.setattr(portal, 'enqueue_jobs', lambda jobs, **kwargs: portal.pending_jobs.extend((job, 1) for job in jobs))
    monkeypatch.setattr(portal, 'update_queue_details', lambda: None)
    monkeypatch.setattr(portal, 'stop_remote_task', lambda *args: None)
    def fetch(*args): raise OSError('no connection')
    monkeypatch.setattr(portal, 'recover_remote_results', fetch)
    if way == 'interrupted too often':
        portal.save_metadata(job, status='processing', recovery_count=3)
        portal.recover_interrupted_jobs()
    elif way == 'not fetched':
        portal.save_metadata(job, status='processing', remote_task_active=TASK)
        portal.recover_interrupted_jobs()
    else:
        if way == 'retried and cancelled': portal.retry_job(job.name)
        else:
            portal.save_metadata(job, status='queued')
            portal.pending_jobs.append((job, 1))
        portal.cancel_job(job.name)
    record = portal.metadata(job)
    assert record['status'] == ('cancelled' if 'cancelled' in way else 'failed'), record
    assert not record.get('partial_results') and record['completed_models'] == []
    assert not (job / 'rtstruct-results.zip').exists() and not (job / 'output/total_RTSTRUCT.dcm').exists()


def test_auto_mode_checks_the_program_files_that_it_runs(portal, monkeypatch, tmp_path):
    monkeypatch.setattr(portal, 'WORKER_MODE', 'auto')
    monkeypatch.setattr(portal, 'REMOTE_GPU_TASKS', set())
    monkeypatch.setattr(portal, 'REMOTE_APP_ROOT', str(tmp_path))
    ran = []
    def run(command, **kwargs):
        ran.append(command)
        return SimpleNamespace(stdout=json.dumps({'tasks': ['total'], 'licensed': []}), returncode=0)
    monkeypatch.setattr(portal.subprocess, 'run', run)
    assert not any(item['enabled'] for item in portal.build_catalog()['tasks'])
    assert [portal.REMOTE_PYTHON, str(tmp_path / 'model_preflight.py')] in ran
    # A job that waited during the update does not pass the model list.
    monkeypatch.setattr(portal, 'run_local_task', lambda *args: pytest.fail('The model ran'))
    job = job_at(portal, ['total'])
    for version, message in ((None, 'a version before 1.3.0'), ('1.2.0', 'version 1.2.0')):
        if version: (tmp_path / 'rtseg_version.py').write_text(f'"""Version."""\n\n__version__ = "{version}"\n')
        portal.process(job)
        assert portal.metadata(job)['status'] == 'failed' and message in portal.metadata(job)['error']
        with pytest.raises(portal.WorkerVersionError, match=message):
            portal.run_colab_job_on_nfs_worker(job)


def test_auto_mode_runs_the_program_files_that_it_checks(portal, monkeypatch):
    monkeypatch.setattr(portal, 'WORKER_MODE', 'auto')
    monkeypatch.setenv('RTSEG_APP_ROOT', '/files/of/another/version')
    seen = []
    monkeypatch.setattr(portal, 'run_monitored_task', lambda *args, environment: seen.append(environment))
    portal.run_local_task(job_at(portal, ['total']), 'total', 1, 1)
    monkeypatch.setattr(portal.subprocess, 'run', lambda command, env=None, **kwargs: seen.append(env) or SimpleNamespace(stdout='{}', returncode=0))
    monkeypatch.setattr(portal, 'REMOTE_GPU_TASKS', set())
    portal.build_catalog()
    assert [env['RTSEG_APP_ROOT'] for env in (seen[0], seen[-1])] == [portal.REMOTE_APP_ROOT] * 2


def test_a_job_is_not_sent_to_a_worker_with_other_program_files(portal, monkeypatch):
    job = job_at(portal, ['total'])
    # An older file, no such file, and a lost connection: ssh itself ends with 255.
    for status, text, error, message in ((0, '__version__ = "1.2.0"\n', portal.WorkerVersionError, 'version 1.2.0'),
                                         (1, '', portal.WorkerVersionError, 'a version before 1.3.0'),
                                         (255, '', RuntimeError, 'connection to the worker failed')):
        calls = []
        monkeypatch.setattr(portal.subprocess, 'run', lambda command, **kwargs:
                            calls.append(command) or SimpleNamespace(returncode=status, stdout=text))
        with pytest.raises(error, match=message):
            portal.prepare_worker_job(job, '/jobs/test', ['total'])
        assert len(calls) == 1 and calls[0][-1].endswith('/rtseg_version.py')
    # The runner can lie outside the folder of the other program files.
    monkeypatch.setattr(portal, 'REMOTE_RUNNER', '/old/run_task.py')
    monkeypatch.setattr(portal.subprocess, 'run', lambda command, **kwargs: SimpleNamespace(
        returncode=0, stdout='__version__ = "1.2.0"\n' if command[-1].endswith('/old/rtseg_version.py') else VERSION_FILE))
    with pytest.raises(portal.WorkerVersionError, match='version 1.2.0.*/old'):
        portal.prepare_worker_job(job, '/jobs/test', ['total'])
    portal.require_worker_version()  # Colab does not start it.


def test_the_folder_of_the_runner_is_read_with_both_kinds_of_separators(portal, monkeypatch):
    monkeypatch.setattr(portal, 'REMOTE_APP_ROOT', 'C:\\rtseg\\')
    for runner, folders in (('C:\\rtseg\\run_task.py', ['C:/rtseg']), ('C:\\old\\run_task.py', ['C:/rtseg', 'C:/old'])):
        monkeypatch.setattr(portal, 'REMOTE_RUNNER', runner)
        assert list(portal.program_folders(True)) == folders and list(portal.program_folders(False)) == ['C:/rtseg']
    portal.check_version_file(VERSION_FILE)  # The file of this version passes.


def test_direct_colab_lists_the_models_of_its_own_runtime(portal, monkeypatch):
    """It has no worker to ask, and a licensed model would fail there."""
    monkeypatch.setattr(portal, 'WORKER_MODE', 'colab')
    monkeypatch.setattr(portal, 'COLAB_ORCHESTRATOR', 'direct')
    def unreachable(*args, **kwargs): raise subprocess.CalledProcessError(255, 'ssh')
    monkeypatch.setattr(portal.subprocess, 'run', unreachable)
    tasks = {item['name']: item for item in portal.build_catalog()['tasks']}
    assert tasks['teeth']['enabled'] and tasks['total']['enabled']
    assert not tasks['heartchambers_highres']['enabled'] and tasks['heartchambers_highres']['licensed']


def test_colab_replaces_the_notes_of_an_earlier_attempt(portal, monkeypatch, tmp_path):
    monkeypatch.setattr(portal, 'WORKER_MODE', 'auto')
    job = job_at(portal, ['total', 'body'])
    note = lambda task, name: "RTSTRUCT_CONVERSION_NOTE " + json.dumps({'output': f'{task}_RTSTRUCT.dcm', 'omitted_rois': [
        {'name': name, 'voxels': 0, 'reason': 'empty'}]}) + "\n"
    (job / 'total.log').write_text(note('total', 'spleen')); (job / 'body.log').write_text(note('body', 'skin'))
    class Orchestrator:
        returncode = 0
        def __init__(self, command, **kwargs): (job / 'colab.log').write_text(note('total', 'liver'))
        def poll(self): return 0
    monkeypatch.setattr(portal.subprocess, 'Popen', Orchestrator)
    portal.run_colab_job_on_nfs_worker(job, tasks=['total'], finalize=False)
    assert {model: found[1] for model, found in portal.converter_log(job).items()} == {'total': ['liver'], 'body': ['skin']}

    # Without an orchestrator on a worker Colab runs all models of the job.
    for name in ('colab-models', 'colab-orchestrator'): (job / f'{name}.log').write_text(note('body', 'skin'))
    def no_session(*args, **kwargs): raise OSError('no session')
    monkeypatch.setattr(portal.subprocess, 'run', no_session)
    for run in (portal.run_colab_job, portal.run_colab_job_via_worker):
        (job / 'total.log').write_text(note('total', 'spleen'))
        monkeypatch.setattr(portal, 'require_worker_version', lambda: None)
        with pytest.raises(OSError, match='no session'): run(job)
        assert portal.converter_log(job) == {}


@pytest.mark.parametrize('model,modality', [('synthseg_v1_brain', 'CT'), ('monai_whole_brain_unest_mr', 'MR')])
def test_a_withdrawn_model_cannot_come_back_with_an_old_job(portal, monkeypatch, model, modality):
    job = old_job(portal, [model], modality)
    before = (job / 'job.json').read_bytes()
    response = TestClient(portal.app).post(f'/api/v1/jobs/{job.name}/retry')
    assert response.status_code == 409 and model in response.json()['detail']
    assert (job / 'job.json').read_bytes() == before
    # A job that was waiting during the update does not pass the retry route.
    monkeypatch.setattr(portal, 'run_local_task', lambda *args: pytest.fail('The model ran'))
    portal.process(job)
    record = portal.metadata(job)
    assert record['status'] == 'failed' and model in record['error']


def test_colab_orchestrator_packs_the_subset_without_changing_the_job(portal, tmp_path):
    job = job_at(portal, ['total', 'body']); before = (job / 'job.json').read_bytes()
    (tmp_path / 'app').mkdir()
    for path in [ROOT / 'catalog', ROOT / 'models', *ROOT.glob('*.json')]:
        (tmp_path / 'app' / path.name).symlink_to(path)
    colab = write_program(tmp_path / 'colab', """import shutil, sys
from pathlib import Path
if sys.argv[-1].endswith('rtseg-job.tar.gz'): shutil.copy(sys.argv[5], Path(__file__).with_name('sent.tar.gz'))
sys.exit('exec' in ' '.join(sys.argv))
""")
    subprocess.run([sys.executable, str(ROOT / 'run_colab_remote.py'), str(job), '--session', 's', '--tasks', 'body',
                    '--app-root', str(tmp_path / 'app'), '--model-root', str(tmp_path), '--runtime-root', str(tmp_path),
                    '--colab', str(colab)], capture_output=True, timeout=60)
    with tarfile.open(tmp_path / 'sent.tar.gz') as archive:
        assert json.load(archive.extractfile('job/job.json'))['models'] == ['body']
    assert (job / 'job.json').read_bytes() == before


def test_a_colab_session_that_does_not_stop_keeps_the_results(portal, tmp_path):
    job = job_at(portal, ['total'])
    source = (ROOT / 'run_colab_remote.py').read_text()
    end = source[source.rindex('finally:\n'):]  # The end of the program, run alone after a finished retrieval.
    colab = write_program(tmp_path / 'colab', 'import time\ntime.sleep(30)\n')
    (tmp_path / 'work').mkdir(); (tmp_path / 'progress').mkdir()  # A folder cannot be deleted like a file.
    script = tmp_path / 'end.py'
    script.write_text('import shutil, subprocess\nfrom pathlib import Path\nfrom types import SimpleNamespace\n'
                      f'a = SimpleNamespace(colab={str(colab)!r}, session="s")\n'
                      f'work, progress_file = Path({str(tmp_path / "work")!r}), Path({str(tmp_path / "progress")!r})\n'
                      'try:\n    print("results are here")\n' + end.replace('timeout=60', 'timeout=1'))
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert 'may still run' in result.stdout and 'Could not delete' in result.stdout and not (tmp_path / 'work').exists()


@pytest.mark.parametrize('orchestrator', ['direct', 'worker'])
def test_direct_colab_does_not_depend_on_the_files_of_a_worker(portal, monkeypatch, orchestrator):
    monkeypatch.setattr(portal, 'WORKER_MODE', 'colab')
    monkeypatch.setattr(portal, 'COLAB_ORCHESTRATOR', orchestrator)
    monkeypatch.setattr(portal, 'REMOTE_GPU_TASKS', set())
    monkeypatch.setattr(portal.subprocess, 'run', lambda command, **kwargs: SimpleNamespace(
        stdout=json.dumps({'tasks': ['total'], 'licensed': []}), returncode=0))
    total = next(item for item in portal.build_catalog()['tasks'] if item['name'] == 'total')
    assert total['enabled'] is (orchestrator == 'direct')


@pytest.mark.parametrize('worker', ['worker@[::1]', 'worker@::1'])
def test_remote_commands_quote_arguments_and_reach_an_ipv6_worker(request, monkeypatch, worker):
    monkeypatch.setenv('SEGMENTATION_WORKER', worker)
    portal = request.getfixturevalue('portal')
    job = job_at(portal, ['total']); commands = []
    monkeypatch.setattr(portal, 'REMOTE_BASE', '~/jobs; touch pwned')
    monkeypatch.setattr(portal, 'REMOTE_PYTHON', '~/venv/bin/python')
    monkeypatch.setattr(portal, 'transfer_to_worker', lambda *args: None)
    monkeypatch.setattr(portal.subprocess, 'run', lambda command, **kwargs:
                        commands.append(command) or SimpleNamespace(returncode=0, stdout=VERSION_FILE))
    class Orchestrator:
        returncode = 0
        def __init__(self, command, **kwargs): commands.append(command)
        def poll(self): return 0
    monkeypatch.setattr(portal.subprocess, 'Popen', Orchestrator)
    remote = f'{portal.REMOTE_BASE}/{job.name}'
    portal.stop_remote_task(remote, 'total')
    portal.retrieve_worker_results(job, remote, 'total')
    portal.run_colab_job_via_worker(job, finalize=False)
    portal.save_metadata(job, status='processing')
    monkeypatch.setattr(portal, 'WORKER_MODE', 'ssh')
    monkeypatch.setattr(portal, 'enqueue_jobs', lambda *args, **kwargs: None)
    portal.recover_interrupted_jobs()
    ssh = [command for command in commands if command[0] == 'ssh' and 'rtseg_version.py' not in command[-1]]
    assert len(ssh) == len([command for command in commands if command[0] == 'ssh']) - 1 == 7 and all(command[-2] == 'worker@::1' for command in ssh)
    for command in ssh:
        # The shell, not the program, sees ~/; everything after it stays one word.
        assert "~/'jobs; touch pwned/remote-test" in command[-1]
    assert any(command[-1].startswith('~/venv/bin/python -c') for command in ssh)
    probe = next(command for command in ssh if 'glob.glob' in command[-1])
    assert shlex.split(probe[-1])[-1] == f'{remote}/output/total_RTSTRUCT.dcm*'
    copies = [command for command in commands if command[0] == 'scp']
    assert copies[0][3] == f'worker@[::1]:{remote}/output/total_RTSTRUCT.dcm*'
    # Without this log the user would not see which structures need a check.
    assert ['scp', '-q', f'worker@[::1]:{remote}/colab.log', str(job / 'colab-models.log')] in copies
    assert portal.worker_rsync_command('a.tar', '/jobs/a.tar')[-1] == 'worker@[::1]:/jobs/a.tar'


def test_recovery_and_watchdog_skip_folders_that_are_not_jobs(portal, monkeypatch):
    job = job_at(portal, ['total']); portal.save_metadata(job, status='processing')
    foreign = job.rename(portal.BASE / 'job;touch pwned')
    before = (foreign / 'job.json').read_bytes()
    monkeypatch.setattr(portal, 'WORKER_MODE', 'ssh')
    monkeypatch.setattr(portal.subprocess, 'run', lambda *args, **kwargs: pytest.fail('unexpected remote command'))
    portal.recover_interrupted_jobs()
    portal.watchdog_once(time.time() + 10 * portal.RTSEG_STALL_SECONDS)
    assert (foreign / 'job.json').read_bytes() == before
