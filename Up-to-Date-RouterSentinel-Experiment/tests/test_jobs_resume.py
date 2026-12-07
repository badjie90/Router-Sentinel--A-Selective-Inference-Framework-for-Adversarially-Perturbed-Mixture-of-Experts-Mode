import json
from pathlib import Path
import numpy as np
from robustify.integration import load_config,sha256
from robustify.jobs import make_jobs,quarantine_partial,result_path,prefixes_complete,stem


def test_required_queue_sizes_and_no_duplicate_jobs():
    config=load_config()
    expected={'clean':8,'primary':120,'ablations':120,'adaptive':60,'sensitivity':360}
    for phase,count in expected.items():
        jobs=make_jobs(config,phase)
        assert len(jobs)==count
        assert len(set(map(stem,jobs)))==count
    required=sum((make_jobs(config,phase) for phase in ('clean','primary','ablations','adaptive')),[])
    assert len(set(map(stem,required)))==308


def test_restart_quarantines_orphan_prefixes_with_parent(tmp_path,monkeypatch):
    monkeypatch.setenv('ROBUST_OUTPUT_DIR',str(tmp_path))
    config=load_config();job=make_jobs(config,'primary')[0]
    parent=result_path(config,job);parent.parent.mkdir(parents=True)
    parent.write_bytes(b'partial')
    prefix=tmp_path/'query_budgets'/(stem(job)+'__Q-100.npz')
    prefix.parent.mkdir();prefix.write_bytes(b'orphan')
    destination=quarantine_partial(config,job)
    assert not parent.exists() and not prefix.exists()
    assert (destination/'raw_runs'/parent.name).read_bytes()==b'partial'
    assert (destination/'query_budgets'/prefix.name).read_bytes()==b'orphan'


def test_completion_requires_all_expected_prefixes(tmp_path,monkeypatch):
    monkeypatch.setenv('ROBUST_OUTPUT_DIR',str(tmp_path))
    config=load_config();job=make_jobs(config,'primary')[0]
    assert not prefixes_complete(config,job,{'query_prefix_artifacts':[]})
    records=[]
    for q in config['evaluation']['query_checkpoints']:
        path=tmp_path/'query_budgets'/(stem(job)+f'__Q-{q}.npz')
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b'partial')
        records.append({'requested_query_budget':q,'path':str(path.relative_to(tmp_path)),'sha256':sha256(path)})
    assert not prefixes_complete(config,job,{'query_prefix_artifacts':records})
