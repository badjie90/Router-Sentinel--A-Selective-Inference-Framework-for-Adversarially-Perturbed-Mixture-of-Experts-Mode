"""Drain one evaluation worker at its current job, then resume on selected GPUs.

Dry-run is the default. Only the queue worker is paused and terminated. Its
running evaluation child is allowed to finish and its saved result is validated.
Existing launcher exit codes remain intact, including the intentional stop.
"""
from __future__ import annotations

import argparse
import datetime as dt
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from robustify.integration import PROJECT_ROOT, atomic_json, config_hash, load_config, output_root
from robustify.jobs import complete, job_command, read_queue, stem


@dataclass(frozen=True)
class Process:
    pid: int
    ppid: int
    state: str
    start: int


def process(pid):
    try:
        directory = Path('/proc') / str(pid)
        if directory.stat().st_uid != os.getuid():
            return None
        fields = (directory / 'stat').read_text().rsplit(')', 1)[1].split()
        return Process(int(pid), int(fields[1]), fields[0], int(fields[19]))
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def same_process(expected):
    current = process(expected.pid)
    return current if current is not None and current.start == expected.start else None


def command(pid):
    return (Path('/proc') / str(pid) / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')


def is_module(argv, name):
    return any(argv[i:i + 2] == ['-m', name] for i in range(len(argv) - 1))


def argument(argv, name):
    if argv.count(name) != 1:
        raise ValueError(f'Expected exactly one {name} argument')
    return argv[argv.index(name) + 1]


def process_table():
    return {entry.pid: entry for path in Path('/proc').iterdir()
            if path.name.isdigit() and (entry := process(int(path.name))) is not None}


def descendants(root_pid, table):
    found = {root_pid}
    while True:
        following = found | {p.pid for p in table.values() if p.ppid in found}
        if following == found:
            return found - {root_pid}
        found = following


def session_exists(name):
    return subprocess.run(['tmux', 'has-session', '-t', '=' + name],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def find_worker(session, config):
    panes = subprocess.check_output(
        ['tmux', 'list-panes', '-s', '-t', '=' + session, '-F', '#{pane_pid}'], text=True).splitlines()
    if len(panes) != 1:
        raise ValueError('Handoff requires exactly one pane in the source session')
    pane = int(panes[0])
    table = process_table()
    matches = []
    for pid in descendants(pane, table):
        try:
            argv = command(pid)
        except (FileNotFoundError, PermissionError):
            continue
        if is_module(argv, 'robustify.jobs') and 'worker' in argv:
            matches.append((table[pid], argv))
    if len(matches) != 1:
        raise ValueError(f'Expected one source queue worker, found {len(matches)}')
    worker, argv = matches[0]
    if Path(argument(argv, '--config')).resolve() != Path(config['_config_path']):
        raise ValueError('Source worker uses a different configuration')
    if argument(argv, '--workers') != '1' or argument(argv, '--index') != '0':
        raise ValueError('Only a single-worker source queue can use this handoff')
    if (Path('/proc') / str(worker.pid) / 'cwd').resolve() != PROJECT_ROOT:
        raise ValueError('Source worker has a different project directory')
    environment = dict(item.split('=', 1) for item in
                       (Path('/proc') / str(worker.pid) / 'environ').read_bytes().decode().split('\0')
                       if '=' in item)
    if Path(environment.get('ROBUST_OUTPUT_DIR', '')).resolve() != output_root(config):
        raise ValueError('Source worker uses a different output directory')
    queue = Path(argument(argv, '--jobs')).resolve()
    if queue.parent != output_root(config) / 'jobs' or queue.stem not in ('clean', 'primary', 'ablations', 'adaptive'):
        raise ValueError('Source worker is not running a required queue in this project')
    return worker, read_queue(queue, config), queue


def evaluation_child(worker, jobs, config):
    children = [p for p in process_table().values() if p.ppid == worker.pid]
    if len(children) > 1:
        raise ValueError('Unexpected multiple children of the queue worker')
    if not children:
        return None, None
    child = children[0]
    if child.state == 'Z':
        # The parent has not reaped its last child. No work remains in flight;
        # normal queue resume will validate or retry the saved result.
        return None, None
    argv = command(child.pid)
    if not is_module(argv, 'robustify.evaluate'):
        raise ValueError('Source worker child is not an evaluation process')
    matches = [job for job in jobs if job_command(config, job)[1:] == argv[1:]]
    if len(matches) != 1:
        raise ValueError('Current evaluation command does not match exactly one queue job')
    return child, matches[0]


def signal_process(expected, sig):
    if same_process(expected) is None:
        raise ProcessLookupError(f'PID {expected.pid} ended or changed identity')
    # pidfd avoids sending the signal to a recycled PID between checking and
    # signaling on supported Linux/Python versions.
    if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
        fd = os.pidfd_open(expected.pid)
        try:
            if same_process(expected) is None:
                raise ProcessLookupError(f'PID {expected.pid} changed identity')
            signal.pidfd_send_signal(fd, sig)
        finally:
            os.close(fd)
    else:
        # Some Python 3.9 builds omit pidfd APIs. Recheck both ownership and the
        # captured start time immediately before signaling the individual PID.
        if same_process(expected) is None:
            raise ProcessLookupError(f'PID {expected.pid} changed identity')
        os.kill(expected.pid, sig)


def wait_stopped(worker, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        current = same_process(worker)
        if current is None or current.state == 'Z':
            raise RuntimeError('Source worker ended before the handoff pause')
        if current.state in ('T', 't'):
            return
        time.sleep(.05)
    raise TimeoutError('Source queue worker did not stop')


def wait_child(child, poll_seconds=5):
    last_message = 0.
    while True:
        current = same_process(child)
        if current is None or current.state == 'Z':
            return
        if time.monotonic() - last_message >= 60:
            print(f'Waiting for current evaluation PID {child.pid}; it continues on its original GPU.', flush=True)
            last_message = time.monotonic()
        time.sleep(poll_seconds)


def interrupt(signum, frame):
    raise SystemExit(f'Handoff interrupted by signal {signum}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--from-session', required=True)
    parser.add_argument('--to-session', required=True)
    parser.add_argument('--gpus', nargs='+', type=int, required=True)
    parser.add_argument('--execute', action='store_true', help='Perform the handoff; default only inspects it')
    args = parser.parse_args()
    for name in (args.from_session, args.to_session):
        if not re.fullmatch(r'[A-Za-z0-9_-]+', name):
            parser.error('Session names must use letters, digits, underscores, or hyphens')
    if args.from_session == args.to_session:
        parser.error('Use different source and destination session names to preserve the old log')
    if min(args.gpus) < 0 or len(set(args.gpus)) != len(args.gpus):
        parser.error('GPU indices must be unique nonnegative integers')
    if session_exists(args.to_session):
        raise FileExistsError('Destination tmux session already exists')
    config = load_config(args.config)
    worker, jobs, queue = find_worker(args.from_session, config)
    child, job = evaluation_child(worker, jobs, config)
    record = {'from_session': args.from_session, 'to_session': args.to_session,
              'checked_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
              'source_worker_pid': worker.pid, 'source_worker_start_ticks': worker.start,
              'source_queue': str(queue), 'new_gpus': args.gpus,
              'old_gpu': int(argument(command(worker.pid), '--gpu')),
              'config_sha256': config_hash(config),
              'current_evaluation_pid': None if child is None else child.pid,
              'current_job': None if job is None else stem(job),
              'status': 'dry_run' if not args.execute else 'preparing'}
    try:
        record['gpu_inventory_csv'] = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,name,uuid,memory.free', '--format=csv,noheader'],
            text=True, timeout=15).strip()
    except (OSError, subprocess.SubprocessError) as error:
        record['gpu_inventory_error'] = repr(error)
    print(json.dumps(record, indent=2), flush=True)
    if not args.execute:
        return
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    record_path = output_root(config) / 'audits' / f'gpu_handoff_{stamp}.json'
    paused = terminated = False
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    try:
        paused = True
        signal_process(worker, signal.SIGSTOP)
        wait_stopped(worker)
        # Inspect again after stopping the worker to close the between-jobs race.
        child, job = evaluation_child(worker, jobs, config)
        record.update(status='waiting_for_current_evaluation',
                      current_evaluation_pid=None if child is None else child.pid,
                      current_job=None if job is None else stem(job))
        atomic_json(record_path, record)
        if child is not None:
            wait_child(child)
            if not complete(config, job):
                raise RuntimeError('The current evaluation did not produce valid complete artifacts; source worker will resume')
            record['current_job_verified_complete'] = True
        if session_exists(args.to_session):
            raise FileExistsError('Destination session appeared during the wait; source worker will resume')
        signal_process(worker, signal.SIGTERM)
        terminated = True
        signal_process(worker, signal.SIGCONT)
        paused = False
        record.update(status='old_worker_intentionally_stopped',
                      old_exit_code_note='The old worker and launcher may record nonzero exit codes from this planned stop. They are preserved.')
        atomic_json(record_path, record)
        deadline = time.monotonic() + 120
        while session_exists(args.from_session):
            if time.monotonic() >= deadline:
                raise TimeoutError('Old tmux session remains active; no replacement was launched')
            time.sleep(1)
        current = same_process(worker)
        if current is not None and current.state != 'Z':
            raise RuntimeError('Old queue worker remains active; refusing an overlapping launch')
        launcher = ['bash', str(PROJECT_ROOT / 'scripts/09_tmux_job.sh'), args.to_session,
                    'scripts/06_run_all_queues.sh', *map(str, args.gpus)]
        subprocess.run(launcher, cwd=PROJECT_ROOT, check=True)
        record.update(status='replacement_launcher_started',
                      replacement_command=launcher,
                      replacement_log=str(output_root(config) / 'logs' / (args.to_session + '.log')))
        atomic_json(record_path, record)
        print(f'Handoff complete. Saved record {record_path}', flush=True)
    except BaseException as error:
        record.update(status='handoff_failed', error=repr(error))
        atomic_json(record_path, record)
        raise
    finally:
        if paused and same_process(worker) is not None:
            signal_process(worker, signal.SIGCONT)
            if not terminated:
                print('Original queue worker resumed after the unsuccessful handoff.', flush=True)


if __name__ == '__main__':
    main()
