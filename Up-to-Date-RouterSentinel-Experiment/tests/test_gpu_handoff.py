"""Bounded process-control checks, using only disposable CPU subprocesses."""
import importlib.util
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest


@pytest.fixture
def handoff():
    name = '_test_gpu_handoff_module'
    path = Path(__file__).resolve().parents[1] / 'scripts/12_switch_gpus.py'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(name, None)


def test_stop_queue_parent_preserves_current_child_and_prevents_next_job(handoff, tmp_path):
    marker = tmp_path / 'child_finished'
    following = tmp_path / 'unexpected_next_job'
    child_code = 'import time;from pathlib import Path;time.sleep(.4);Path(%r).write_text("done")' % str(marker)
    parent_code = ('import subprocess,sys;from pathlib import Path;'
                   'p=subprocess.Popen([sys.executable,"-c",%r]);'
                   'print(p.pid,flush=True);p.wait();Path(%r).write_text("started")') % (child_code, str(following))
    parent = subprocess.Popen([sys.executable, '-c', parent_code], stdout=subprocess.PIPE, text=True)
    worker = handoff.process(parent.pid)
    child_pid = int(parent.stdout.readline())
    child = handoff.process(child_pid)
    try:
        handoff.signal_process(worker, signal.SIGSTOP)
        handoff.wait_stopped(worker)
        handoff.wait_child(child, poll_seconds=.02)
        assert marker.read_text() == 'done'
        assert not following.exists()
        handoff.signal_process(worker, signal.SIGTERM)
        handoff.signal_process(worker, signal.SIGCONT)
        assert parent.wait(timeout=3) == -signal.SIGTERM
        assert not following.exists()
    finally:
        if parent.poll() is None:
            handoff.signal_process(worker, signal.SIGCONT)
            parent.terminate()
            parent.wait(timeout=3)


def test_refuses_changed_process_identity(handoff):
    current = handoff.process(__import__('os').getpid())
    wrong = handoff.Process(current.pid, current.ppid, current.state, current.start + 1)
    with pytest.raises(ProcessLookupError):
        handoff.signal_process(wrong, signal.SIGSTOP)


def test_exception_before_termination_resumes_parent(handoff, tmp_path, monkeypatch):
    parent = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(10)'])
    worker = handoff.process(parent.pid)
    fake_config = {'_config_path': '/tmp/test-config.json'}
    monkeypatch.setattr(handoff, 'load_config', lambda _: fake_config)
    monkeypatch.setattr(handoff, 'config_hash', lambda _: 'test-hash')
    monkeypatch.setattr(handoff, 'output_root', lambda _: tmp_path)
    monkeypatch.setattr(handoff, 'session_exists', lambda _: False)
    monkeypatch.setattr(handoff, 'find_worker', lambda *_: (worker, [], tmp_path / 'jobs/primary.json'))
    monkeypatch.setattr(handoff, 'command', lambda _: ['python', '--gpu', '2'])
    calls = []
    def child(*_):
        calls.append(True)
        if len(calls) == 2:
            raise ValueError('Diagnostic failure after pause')
        return None, None
    monkeypatch.setattr(handoff, 'evaluation_child', child)
    monkeypatch.setattr(sys, 'argv', ['handoff', '--from-session', 'old', '--to-session', 'new', '--gpus', '0', '2', '--execute'])
    old_term = signal.getsignal(signal.SIGTERM)
    old_int = signal.getsignal(signal.SIGINT)
    try:
        with pytest.raises(ValueError, match='Diagnostic failure'):
            handoff.main()
        deadline = time.monotonic() + 2
        while handoff.same_process(worker).state == 'T' and time.monotonic() < deadline:
            time.sleep(.01)
        assert handoff.same_process(worker).state not in ('T', 't')
    finally:
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGINT, old_int)
        parent.terminate()
        parent.wait(timeout=3)
