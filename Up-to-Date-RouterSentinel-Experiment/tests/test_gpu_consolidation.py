"""Consolidation checks use disposable CPU processes, never experiment workers."""
import importlib.util
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest


@pytest.fixture
def module():
    name = '_test_gpu_consolidation'
    path = Path(__file__).resolve().parents[1] / 'scripts/13_consolidate_gpu.py'
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    yield value
    sys.modules.pop(name, None)


def launch_parent(tmp_path, name, delay):
    finished = tmp_path / (name + '_finished')
    following = tmp_path / (name + '_next')
    child = 'import time;from pathlib import Path;time.sleep(%r);Path(%r).write_text("done")' % (delay, str(finished))
    parent = ('import subprocess,sys,time;from pathlib import Path;'
              'p=subprocess.Popen([sys.executable,"-c",%r]);print(p.pid,flush=True);'
              'p.wait();Path(%r).write_text("next");time.sleep(10)') % (child, str(following))
    process = subprocess.Popen([sys.executable, '-c', parent], stdout=subprocess.PIPE, text=True)
    child_pid = int(process.stdout.readline())
    return process, child_pid, finished, following


def cleanup(module, parents):
    for parent in parents:
        if parent.poll() is None:
            saved = module.H.process(parent.pid)
            module.H.signal_process(saved, signal.SIGCONT)
            parent.terminate()
            parent.wait(timeout=3)


def test_departing_worker_drains_while_retained_worker_continues(module, tmp_path, monkeypatch):
    departing, child_pid, finished, next_depart = launch_parent(tmp_path, 'depart', .5)
    retained, _, _, next_keep = launch_parent(tmp_path, 'keep', .06)
    unrelated = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(10)'])
    depart_process = module.H.process(departing.pid)
    keep_process = module.H.process(retained.pid)
    child_process = module.H.process(child_pid)
    entries = [{'process': depart_process, 'gpu': 2, 'jobs': []}, {'process': keep_process, 'gpu': 0, 'jobs': []}]
    seen = []
    def evaluation_child(worker, *_):
        if worker.pid == departing.pid:
            return child_process, {'name': 'current'}
        assert next_keep.exists(), 'Retained worker should advance while departing child finishes'
        assert module.H.same_process(keep_process).state in ('T', 't')
        return None, None
    monkeypatch.setattr(module.H, 'evaluation_child', evaluation_child)
    monkeypatch.setattr(module.H, 'wait_child', lambda c: _wait(module, c))
    monkeypatch.setattr(module.H, 'session_exists', lambda _: False)
    monkeypatch.setattr(module, 'complete', lambda *_: finished.exists())
    monkeypatch.setattr(module, 'stem', lambda _: 'current')
    record = {'to_session': 'test'}
    coordinator = module.Coordinator({}, entries, record, lambda: seen.append(record['status']))
    try:
        coordinator.run()
        assert departing.wait(timeout=3) == -signal.SIGTERM
        assert retained.wait(timeout=3) == -signal.SIGTERM
        assert not next_depart.exists()
        assert next_keep.exists()
        assert unrelated.poll() is None
        assert set(coordinator.retired) == {departing.pid, retained.pid}
        assert not coordinator.paused
    finally:
        cleanup(module, [departing, retained, unrelated])


def _wait(module, child):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        current = module.H.same_process(child)
        if current is None or current.state == 'Z':
            return
        time.sleep(.01)
    raise TimeoutError('Disposable child did not finish')


def test_invalid_result_resumes_original_parent(module, tmp_path, monkeypatch):
    parent, child_pid, _, following = launch_parent(tmp_path, 'invalid', .15)
    worker = module.H.process(parent.pid)
    child = module.H.process(child_pid)
    monkeypatch.setattr(module.H, 'evaluation_child', lambda *_: (child, {'name': 'bad'}))
    monkeypatch.setattr(module.H, 'wait_child', lambda c: _wait(module, c))
    monkeypatch.setattr(module, 'complete', lambda *_: False)
    monkeypatch.setattr(module, 'stem', lambda _: 'bad')
    record = {'to_session': 'test'}
    coordinator = module.Coordinator({}, [{'process': worker, 'gpu': 2, 'jobs': []}], record, lambda: None)
    try:
        with pytest.raises(RuntimeError, match='incomplete or invalid'):
            coordinator.run()
        deadline = time.monotonic() + 2
        while not following.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert following.exists()
        assert not coordinator.paused and not coordinator.retired
        assert record['replacement_started'] is False
    finally:
        cleanup(module, [parent])


def test_partial_failure_records_retirement_and_resumes_retained_worker(module, tmp_path, monkeypatch):
    first = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(10)'])
    second = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(10)'])
    workers = [module.H.process(first.pid), module.H.process(second.pid)]
    def child(worker, *_):
        if worker.pid == second.pid:
            raise ValueError('Diagnostic failure after first retirement')
        return None, None
    monkeypatch.setattr(module.H, 'evaluation_child', child)
    monkeypatch.setattr(module.H, 'session_exists', lambda _: False)
    record = {'to_session': 'test'}
    coordinator = module.Coordinator({}, [{'process': workers[0], 'gpu': 2, 'jobs': []},
                                         {'process': workers[1], 'gpu': 0, 'jobs': []}], record, lambda: None)
    try:
        with pytest.raises(ValueError, match='Diagnostic failure'):
            coordinator.run()
        assert first.wait(timeout=3) == -signal.SIGTERM
        deadline = time.monotonic() + 2
        while module.H.same_process(workers[1]).state == 'T' and time.monotonic() < deadline:
            time.sleep(.01)
        assert module.H.same_process(workers[1]).state not in ('T', 't')
        assert record['intentionally_retired_worker_pids'] == [first.pid]
        assert record['replacement_started'] is False
        assert 'pool is partial' in record['recovery_note']
    finally:
        cleanup(module, [first, second])
