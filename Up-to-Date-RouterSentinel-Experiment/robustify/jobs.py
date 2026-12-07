"""Generate, resume, and audit reproducible GPU evaluation queues."""
from __future__ import annotations
import argparse
import datetime as dt
import itertools
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import numpy as np
from .integration import (FRAMEWORK_ROOT, PROJECT_ROOT, atomic_json, config_hash, dataset_paths,
                          get_rows, load_config, output_root, sha256, split_hash)

PHASES=('clean','primary','ablations','adaptive')


def make_jobs(config,phase):
    if phase not in (*PHASES,'sensitivity'):
        raise ValueError('Unknown queue phase')
    jobs=[]
    for dataset,train_seed in itertools.product(config['datasets'],config['training_seeds']):
        if phase=='clean':
            conditions=[(v,'clean','fused',42,config['epsilon']) for v in ('baseline','advtrain','sentinel','full')]
        elif phase=='adaptive':
            conditions=[(v,a,'policy',s,config['epsilon']) for v,a,s in itertools.product(
                ('sentinel','full'),('square','hopskipjump','adaptive_pgd'),config['evaluation']['seeds'])]
        else:
            variants=('sentinel','advtrain') if phase=='ablations' else ('baseline','full')
            epsilons=[e for e in config['evaluation']['sensitivity_epsilons'] if abs(e-config['epsilon'])>1e-12] if phase=='sensitivity' else [config['epsilon']]
            conditions=list(itertools.product(variants,('square','hopskipjump','transfer_pgd'),('router','fused'),config['evaluation']['seeds'],epsilons))
        for variant,attack,target,seed,epsilon in conditions:
            jobs.append(dict(dataset=dataset,variant=variant,train_seed=train_seed,attack=attack,
                             target=target,seed=seed,epsilon=epsilon,query_budget=config['evaluation']['query_budget']))
    return jobs


def stem(job):
    return (f"{job['dataset']}__{job['variant']}__train-{job['train_seed']}__{job['attack']}__{job['target']}"
            f"__eps-{job['epsilon']:.8g}__seed-{job['seed']}")


def result_path(config,job):
    return output_root(config)/'raw_runs'/(stem(job)+'.npz')


def job_command(config,job,device='cuda:0'):
    command=[sys.executable,'-m','robustify.evaluate','--config',config['_config_path'],'--dataset',job['dataset'],
             '--variant',job['variant'],'--train-seed',str(job['train_seed']),'--attack',job['attack'],
             '--target',job['target'],'--seed',str(job['seed']),'--epsilon',str(job['epsilon']),
             '--queries',str(job['query_budget']),'--device',device]
    return command


def prefixes_complete(config,job,meta,parent_arrays=None):
    expected=sorted({int(q) for q in config['evaluation']['query_checkpoints']
                        if 0 < int(q) <= job['query_budget']} | {job['query_budget']}) if job['attack'] in ('square','hopskipjump') else []
    snapshots=meta.get('query_prefix_artifacts',[])
    if sorted(item.get('requested_query_budget') for item in snapshots)!=expected:
        return False
    for item in snapshots:
        q=item['requested_query_budget']
        path=output_root(config)/'query_budgets'/(stem(job)+f'__Q-{q}.npz')
        if item.get('path')!=str(path.relative_to(output_root(config))): return False
        if not path.is_file() or not path.with_suffix('.json').is_file(): return False
        if sha256(path)!=item['sha256']: return False
        if sha256(path.with_suffix('.json'))!=item.get('metadata_sha256'): return False
        try:
            prefix=json.loads(path.with_suffix('.json').read_text())
            if (prefix.get('npz_sha256')!=item['sha256'] or not prefix.get('completed')
                    or prefix.get('parent_provenance')!=meta.get('provenance')
                    or prefix.get('requested_query_budget')!=q
                    or prefix.get('query_budget')!=q): return False
            with np.load(path,allow_pickle=False) as archive:
                arrays={key:archive[key] for key in archive.files}
            from .report import validate_arrays
            validate_arrays(arrays,prefix)
            if np.any(arrays['queries']>q) or np.any(arrays['queries']<0): return False
            if parent_arrays is not None and (not np.array_equal(arrays['image_ids'],parent_arrays['image_ids'])
                                             or not np.array_equal(arrays['labels'],parent_arrays['labels'])): return False
        except (OSError,ValueError,EOFError,KeyError): return False
    return True


def quarantine_partial(config,job):
    path=result_path(config,job)
    artifacts=[p for p in (path,path.with_suffix('.json')) if p.exists()]
    artifacts.extend((output_root(config)/'query_budgets').glob(stem(job)+'__Q-*.npz'))
    artifacts.extend((output_root(config)/'query_budgets').glob(stem(job)+'__Q-*.json'))
    if not artifacts: return None
    stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    quarantine=output_root(config)/'failed_artifacts'/stamp/stem(job)
    for artifact in artifacts:
        destination=quarantine/artifact.parent.name/artifact.name
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.move(str(artifact),str(destination))
    return quarantine


def complete(config,job):
    path=result_path(config,job); meta_path=path.with_suffix('.json')
    if not path.is_file() or not meta_path.is_file(): return False
    try:
        meta=json.loads(meta_path.read_text())
    except (ValueError,OSError): return False
    if not meta.get('completed') or meta.get('npz_sha256')!=sha256(path): return False
    for key in ('dataset','variant','train_seed','attack','target','epsilon'):
        if meta.get(key)!=job[key]:
            raise ValueError(f'Conflicting completed result {path}: {key}')
    if meta.get('attack_seed')!=job['seed'] or meta.get('smoke'):
        raise ValueError(f'Conflicting result seed or smoke status {path}')
    if meta.get('config_sha256')!=config_hash(config) or meta.get('split_sha256')!=split_hash(config,job['dataset']):
        raise ValueError(f'Result uses a different configuration or split {path}')
    for name,digest in meta.get('source_sha256',{}).items():
        if sha256(PROJECT_ROOT/'robustify'/name)!=digest:
            raise ValueError(f'Result code changed after execution {path}: {name}')
    for name,digest in meta.get('framework_source_sha256',{}).items():
        if sha256(FRAMEWORK_ROOT/'revision'/name)!=digest:
            raise ValueError(f'Attack framework changed after execution {path}: {name}')
    variant=job['variant']
    if variant=='baseline':
        checkpoint=dataset_paths(config,job['dataset'])['run_dir']/'checkpoints/best.pt'
    else:
        mode='full' if variant in ('full','advtrain') else 'sentinel'
        checkpoint=output_root(config)/'models'/job['dataset']/f"{mode}_seed{job['train_seed']}"/'best.pt'
    if sha256(checkpoint)!=meta.get('checkpoint_sha256'):
        raise ValueError(f'Result checkpoint changed {path}')
    if variant in ('full','sentinel'):
        from .policy import get_calibration
        calibration=get_calibration(config,job['dataset'],variant,job['train_seed'])
        import hashlib
        fingerprint=hashlib.sha256(json.dumps(calibration,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if fingerprint!=meta.get('calibration_sha256'):
            raise ValueError(f'Result calibration changed {path}')
    if job['attack'] in ('square','hopskipjump') and meta.get('query_budget')!=job['query_budget']:
        raise ValueError(f'Query budget changed {path}')
    try:
        from .report import validate_arrays
        with np.load(path,allow_pickle=False) as archive:
            arrays={k:archive[k] for k in archive.files}
        validate_arrays(arrays,meta)
        expected=get_rows(config,job['dataset'],'test')[0]
        if arrays['image_ids'].tolist()!=[r['image_id'] for r in expected]:
            raise ValueError('Result cohort differs from fixed evaluation order')
        if not prefixes_complete(config,job,meta,arrays): return False
    except (OSError,ValueError,EOFError):
        return False
    return True


def read_queue(path,config):
    payload=json.loads(Path(path).read_text())
    if payload['config_sha256']!=config_hash(config):
        raise ValueError('Queue config changed. Use the original config or a separate output directory.')
    return payload['jobs']


def audit(path,config):
    jobs=read_queue(path,config)
    missing=[stem(job) for job in jobs if not complete(config,job)]
    result={'queue':str(path),'expected':len(jobs),'complete':len(jobs)-len(missing),'missing_or_invalid':missing}
    atomic_json(Path(path).with_suffix('.audit.json'),result)
    print(json.dumps(result,indent=2),flush=True)
    if missing: raise RuntimeError(f'{len(missing)} unfinished or invalid jobs')
    return result


def worker(args,config):
    jobs=read_queue(args.jobs,config)
    if not 0 <= args.index < args.workers:
        raise ValueError('Worker index must be between zero and workers-1')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(args.gpu),PYTHONUNBUFFERED='1')
    for position,job in enumerate(jobs):
        if position%args.workers!=args.index: continue
        command=job_command(config,job)
        if args.dry_run:
            print(shlex.join(command),flush=True);continue
        if complete(config,job):
            print(f'Verified complete {stem(job)}',flush=True);continue
        quarantine=quarantine_partial(config,job)
        if quarantine is not None:
            print(f'Preserved incomplete artifacts in {quarantine}',flush=True)
        print(shlex.join(command),flush=True)
        subprocess.run(command,env=env,cwd=PROJECT_ROOT,check=True)
        if not complete(config,job):
            raise RuntimeError(f'Job returned without valid complete outputs {stem(job)}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=str(PROJECT_ROOT/'configs/default.json'))
    commands=parser.add_subparsers(dest='command',required=True)
    generate=commands.add_parser('generate');generate.add_argument('--phase',choices=[*PHASES,'sensitivity'],required=True)
    inspect=commands.add_parser('audit');inspect.add_argument('--jobs',required=True)
    work=commands.add_parser('worker');work.add_argument('--jobs',required=True)
    work.add_argument('--index',type=int,required=True);work.add_argument('--workers',type=int,required=True)
    work.add_argument('--gpu',type=int,required=True);work.add_argument('--dry-run',action='store_true')
    args=parser.parse_args();config=load_config(args.config)
    if args.command=='generate':
        path=output_root(config)/'jobs'/(args.phase+'.json')
        payload={'phase':args.phase,'config_sha256':config_hash(config),'jobs':make_jobs(config,args.phase)}
        if path.exists() and json.loads(path.read_text())!=payload:
            raise FileExistsError(f'Refusing to replace a different queue {path}')
        atomic_json(path,payload);print(f'Wrote {len(payload["jobs"])} jobs to {path}')
    elif args.command=='audit': audit(args.jobs,config)
    else: worker(args,config)


if __name__=='__main__': main()
