"""Finish in-flight jobs and consolidate a two-worker queue onto one GPU.

Inspection is the default. Departing-GPU workers drain first while the retained
GPU keeps working. Only this project's queue-parent PIDs receive signals.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from robustify.integration import PROJECT_ROOT, atomic_json, config_hash, load_config, output_root
from robustify.jobs import complete, read_queue, stem

_helper_name = '_robust_consolidation_process_helpers'
_spec = importlib.util.spec_from_file_location(_helper_name, Path(__file__).with_name('12_switch_gpus.py'))
H = importlib.util.module_from_spec(_spec)
sys.modules[_helper_name] = H
_spec.loader.exec_module(H)


def find_workers(session, config, keep_gpu):
    panes = subprocess.check_output(
        ['tmux', 'list-panes', '-s', '-t', '=' + session, '-F', '#{pane_pid}'], text=True).splitlines()
    if len(panes) != 1 or H.process(int(panes[0])) is None:
        raise ValueError('Expected one source pane owned by the current user')
    table = H.process_table()
    matches = []
    for pid in H.descendants(int(panes[0]), table):
        try:
            argv = H.command(pid)
        except (FileNotFoundError, PermissionError):
            continue
        if H.is_module(argv, 'robustify.jobs') and 'worker' in argv:
            matches.append((table[pid], argv))
    if len(matches) != 2:
        raise ValueError(f'Expected exactly two robustification queue workers, found {len(matches)}')
    workers = []
    for process, argv in matches:
        if Path(H.argument(argv, '--config')).resolve() != Path(config['_config_path']):
            raise ValueError('Source worker uses another configuration')
        if H.argument(argv, '--workers') != '2':
            raise ValueError('Source pool must have exactly two slots')
        proc = Path('/proc') / str(process.pid)
        if proc.joinpath('cwd').resolve() != PROJECT_ROOT:
            raise ValueError('Source worker belongs to another project')
        environment = dict(item.split('=', 1) for item in proc.joinpath('environ').read_bytes().decode().split('\0') if '=' in item)
        if Path(environment.get('ROBUST_OUTPUT_DIR', '')).resolve() != output_root(config):
            raise ValueError('Source worker uses another output directory')
        queue = Path(H.argument(argv, '--jobs')).resolve()
        if queue.parent != output_root(config) / 'jobs' or queue.stem not in ('clean', 'primary', 'ablations', 'adaptive'):
            raise ValueError('Source worker is not running this project\'s required queue')
        workers.append({'process': process, 'gpu': int(H.argument(argv, '--gpu')),
                        'index': int(H.argument(argv, '--index')), 'queue': queue,
                        'jobs': read_queue(queue, config)})
    if {w['index'] for w in workers} != {0, 1} or len({w['queue'] for w in workers}) != 1:
        raise ValueError('Source workers do not form one complete two-slot queue')
    if len({w['gpu'] for w in workers}) != 2 or keep_gpu not in {w['gpu'] for w in workers}:
        raise ValueError('Retained GPU must be one of the two distinct source GPUs')
    return sorted(workers, key=lambda w: w['gpu'] == keep_gpu)


class Coordinator:
    def __init__(self, config, workers, record, save):
        self.config, self.workers, self.record, self.save = config, workers, record, save
        self.paused = {}
        self.retired = {}
        self.events = record.setdefault('worker_events', [])

    def event(self, status, **values):
        item = dict(status=status, at_utc=dt.datetime.now(dt.timezone.utc).isoformat(), **values)
        self.events.append(item)
        self.record['status'] = status
        self.save()
        print(json.dumps(item), flush=True)

    def resume_paused(self):
        for pid, worker in list(self.paused.items()):
            current = H.same_process(worker)
            if current is not None and current.state != 'Z':
                try:
                    H.signal_process(worker, signal.SIGCONT)
                except ProcessLookupError:
                    pass
            self.paused.pop(pid, None)

    def drain(self, entry):
        worker = entry['process']
        current = H.same_process(worker)
        if current is None or current.state == 'Z':
            self.event('source_worker_already_ended', gpu=entry['gpu'], pid=worker.pid)
            return
        self.paused[worker.pid] = worker
        try:
            H.signal_process(worker, signal.SIGSTOP)
            H.wait_stopped(worker)
        except (ProcessLookupError, RuntimeError):
            current = H.same_process(worker)
            if current is None or current.state == 'Z':
                self.paused.pop(worker.pid, None)
                self.event('source_worker_ended_at_boundary', gpu=entry['gpu'], pid=worker.pid)
                return
            raise
        child, job = H.evaluation_child(worker, entry['jobs'], self.config)
        self.event('waiting_for_current_evaluation', gpu=entry['gpu'], worker_pid=worker.pid,
                   evaluation_pid=None if child is None else child.pid,
                   current_job=None if job is None else stem(job))
        if child is not None:
            H.wait_child(child)
            if not complete(self.config, job):
                raise RuntimeError('In-flight result is incomplete or invalid; do not retire its original worker')
            self.event('current_job_verified_complete', gpu=entry['gpu'], current_job=stem(job))
        if H.session_exists(self.record['to_session']):
            raise FileExistsError('Destination session appeared; no replacement will be launched')
        H.signal_process(worker, signal.SIGTERM)
        self.retired[worker.pid] = worker
        # SIGTERM remains pending while a queue parent is stopped. SIGCONT lets
        # that specific parent exit; the completed evaluation child is untouched.
        try:
            H.signal_process(worker, signal.SIGCONT)
        except ProcessLookupError:
            pass
        self.paused.pop(worker.pid, None)
        self.record['intentionally_retired_worker_pids'] = sorted(self.retired)
        self.event('source_worker_intentionally_stopped', gpu=entry['gpu'], pid=worker.pid)

    def run(self):
        try:
            # Do not freeze the retained GPU until the departing worker drains.
            for entry in self.workers:
                self.drain(entry)
        except BaseException as error:
            self.record.update(status='handoff_failed', error=repr(error),
                               intentionally_retired_worker_pids=sorted(self.retired),
                               replacement_started=False,
                               recovery_note=('Any paused parents are resumed. Retired workers cannot be restored automatically. '
                                              'If any were retired, the old pool is partial; inspect this record before resuming the full queue.'))
            self.save()
            raise
        finally:
            self.resume_paused()


def launch_replacement(args, workers, record, save):
    deadline = time.monotonic() + 120
    while H.session_exists(args.from_session):
        if time.monotonic() >= deadline:
            raise TimeoutError('Source session remains active; refusing an overlapping launch')
        time.sleep(1)
    for entry in workers:
        current = H.same_process(entry['process'])
        if current is not None and current.state != 'Z':
            raise RuntimeError('A source queue worker remains active')
    if H.session_exists(args.to_session):
        raise FileExistsError('Destination session already exists')
    launcher = ['bash', str(PROJECT_ROOT / 'scripts/09_tmux_job.sh'), args.to_session,
                'scripts/06_run_all_queues.sh', str(args.keep_gpu)]
    subprocess.run(launcher, cwd=PROJECT_ROOT, check=True)
    record.update(status='replacement_launcher_started', replacement_started=True,
                  replacement_command=launcher,
                  completed_at_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--from-session', required=True)
    parser.add_argument('--to-session', required=True)
    parser.add_argument('--keep-gpu', type=int, default=0)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if any(not re.fullmatch(r'[A-Za-z0-9_-]+', name) for name in (args.from_session, args.to_session)):
        parser.error('Invalid session name')
    if args.from_session == args.to_session or args.keep_gpu < 0:
        parser.error('Use distinct session names and a nonnegative GPU index')
    if H.session_exists(args.to_session):
        raise FileExistsError('Destination session already exists')
    config = load_config(args.config)
    workers = find_workers(args.from_session, config, args.keep_gpu)
    record = {'from_session': args.from_session, 'to_session': args.to_session,
              'checked_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
              'config_sha256': config_hash(config), 'source_queue': str(workers[0]['queue']),
              'keep_gpu': args.keep_gpu, 'replacement_started': False,
              'status': 'preparing' if args.execute else 'dry_run',
              'drain_order': [{'gpu': w['gpu'], 'pid': w['process'].pid,
                              'start_ticks': w['process'].start, 'slot': w['index']} for w in workers],
              'scope': 'Only the captured robustify.jobs parents inside the source session receive signals. Other projects and GPU evaluation children are untouched.',
              'old_exit_code_note': 'Nonzero old worker/launcher exit codes from the planned retirement are preserved.'}
    for entry, item in zip(workers, record['drain_order']):
        child, job = H.evaluation_child(entry['process'], entry['jobs'], config)
        item.update(current_evaluation_pid=None if child is None else child.pid,
                    current_job=None if job is None else stem(job))
    try:
        record['gpu_inventory_csv'] = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,name,uuid,memory.free', '--format=csv,noheader'], text=True, timeout=15).strip()
    except (OSError, subprocess.SubprocessError) as error:
        record['gpu_inventory_error'] = repr(error)
    print(json.dumps(record, indent=2), flush=True)
    if not args.execute:
        return
    lock_path = output_root(config) / 'locks/gpu_consolidation.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    record_path = output_root(config) / 'audits' / f'gpu_consolidation_{stamp}.json'
    def save():
        atomic_json(record_path, record)
    with lock_path.open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, H.interrupt)
        signal.signal(signal.SIGINT, H.interrupt)
        save()
        coordinator = Coordinator(config, workers, record, save)
        try:
            coordinator.run()
            launch_replacement(args, workers, record, save)
        except BaseException as error:
            record.update(status='handoff_failed', error=repr(error),
                          intentionally_retired_worker_pids=sorted(coordinator.retired))
            save()
            raise
    print(f'Consolidation complete. Saved record {record_path}', flush=True)


if __name__ == '__main__':
    main()
