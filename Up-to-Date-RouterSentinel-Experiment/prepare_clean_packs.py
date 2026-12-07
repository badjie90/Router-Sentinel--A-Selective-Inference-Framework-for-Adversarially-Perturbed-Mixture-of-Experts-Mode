"""Prepare immutable clean pixel packs and matched PyTorch reference outputs."""
import argparse
import gc
import json
from pathlib import Path
import sys
import tempfile
import os
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from export_models import Native, Defended, NATIVE, DEFENSE
from robustify.integration import (load_config, load_base, get_rows, sha256,
    split_hash, config_hash, atomic_json, output_root)
from robustify.training import load_sentinel
from robustify.policy import get_calibration
from revision.data import PixelDataset, class_names_for
from revision.metrics import entropy_and_collapse, weighted_prediction_metrics

DEP = ROOT / 'Jetson-Router-Sentinel'
VARIANTS = ('baseline', 'advtrain', 'sentinel', 'full')

def read_json(path):
    return json.loads(path.read_text())

def save_npz(path, **arrays):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as f:
        tmp = Path(f.name)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)

def load_wrapper(config, dataset, variant, device):
    cal = None
    if variant == 'baseline':
        adapter, info = load_base(config, dataset, device)
        wrapper = Native(adapter)
        checkpoint = Path(info['checkpoint_path'])
    else:
        mode = 'full' if variant == 'advtrain' else variant
        model, _ = load_sentinel(config, dataset, mode, 42, device)
        checkpoint = output_root(config) / 'models' / dataset / (mode+'_seed42') / 'best.pt'
        if variant == 'advtrain':
            wrapper = Native(model.adapter)
        else:
            cal = get_calibration(config, dataset, mode, 42)
            wrapper = Defended(model, cal)
    folder = DEP/'models'/dataset/variant
    manifest = read_json(folder/'manifest.json')
    names = NATIVE + (DEFENSE if cal is not None else ())
    assert manifest['dataset'] == dataset and manifest['variant'] == variant
    assert manifest['checkpoint_sha256'] == sha256(checkpoint)
    assert manifest['config_sha256'] == config_hash(config)
    assert manifest['split_sha256'] == split_hash(config,dataset)
    assert manifest['onnx_sha256'] == sha256(folder/'model.onnx')
    assert manifest['output_names'] == list(names)
    if cal is not None:
        assert cal == read_json(folder/'calibration.json')
        assert manifest['calibration_sha256'] == sha256(folder/'calibration.json')
    return wrapper.eval().requires_grad_(False), names, manifest

def scalar(v):
    x = float(v)
    return x if np.isfinite(x) else None

def summarize(data):
    y = data['labels']; n = len(y)
    p = data['native_probabilities']
    values = weighted_prediction_metrics(y, p, np.ones((1,n)))
    h,c = entropy_and_collapse(data['native_routing_probabilities'])
    out = {k:scalar(values[k][0]) for k in ('macro_f1','map','macro_auroc')}
    out.update(normalized_routing_entropy=scalar(h.mean()), routing_collapse=scalar(c.mean()))
    if 'policy_action' in data:
        action = data['policy_action']; auto = data['automatic_release'].astype(bool)
        assert np.array_equal(auto, np.isin(action,[0,1]))
        error = ((data['selected_probabilities'] >= .5) != y.astype(bool)).any(1)
        native_error = ((p >= .5) != y.astype(bool)).any(1)
        out.update(coverage=scalar(auto.mean()), erroneous_automatic_release=scalar((auto & error).mean()), correct_automatic_throughput=scalar((auto & ~error).mean()), selective_exact_error=scalar(error[auto].mean()) if auto.any() else None, same_subset_exact_error_reduction=scalar(native_error[auto].mean()-error[auto].mean()) if auto.any() else None)
        for code,name in enumerate(('accept','cautious_route','review','reject')):
            out[name+'_rate']=scalar((action==code).mean())
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['bdd100k','nuimages'],required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--threads',type=int,default=2)
    a=p.parse_args(); torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    config=load_config(ROOT/'configs/default.json'); config['_smoke']=False
    rows,bundle=get_rows(config,a.dataset,'test')
    manifest=read_json(DEP/'models'/a.dataset/'full'/'manifest.json')
    size=manifest['input_shape'][-1]
    ds=PixelDataset(rows,size,a.dataset,bundle)
    ids=np.asarray(ds.image_ids,dtype=str); n=len(ds)
    assert n==1000 and len(set(ids))==n
    pack=DEP/'packs'/a.dataset/'clean'; pack.mkdir(parents=True,exist_ok=True)
    pixels_path=pack/'pixels.npy'; labels_path=pack/'labels.npy'; ids_path=pack/'image_ids.npy'; meta_path=pack/'manifest.json'
    if meta_path.exists():
        meta=read_json(meta_path)
        assert meta['split_sha256']==split_hash(config,a.dataset)
        for f in (pixels_path,labels_path,ids_path): assert sha256(f)==meta['files'][f.name]
        assert np.array_equal(np.load(ids_path,allow_pickle=False),ids)
    else:
        if any(f.exists() for f in (pixels_path,labels_path,ids_path)):
            raise FileExistsError('Partial pack exists; inspect and move it before retrying')
        labels=np.empty((n,3),dtype=np.int8)
        pixels=np.lib.format.open_memmap(pixels_path,mode='w+',dtype=np.float32,shape=(n,3,size,size))
        for i in range(n):
            item=ds[i]; x=item['image'].numpy(); assert item['image_id']==ids[i]
            assert x.dtype==np.float32 and np.isfinite(x).all() and x.min()>=0 and x.max()<=1
            pixels[i]=x; labels[i]=item['labels'].numpy()
        pixels.flush(); del pixels
        np.save(labels_path,labels,allow_pickle=False); np.save(ids_path,ids,allow_pickle=False)
        meta={'dataset':a.dataset,'n_images':n,'class_names':class_names_for(a.dataset),'split_sha256':split_hash(config,a.dataset),'config_sha256':config_hash(config),'input_shape':[1,3,size,size],'dtype':'float32','input_range':[0,1],'files':{f.name:sha256(f) for f in (pixels_path,labels_path,ids_path)}}
        atomic_json(meta_path,meta)
    pixels=np.load(pixels_path,mmap_mode='r',allow_pickle=False); labels=np.load(labels_path,allow_pickle=False)
    # Fixed outcome-independent subset shared by every adversarial condition.
    subset=np.sort(np.random.default_rng(20261204).choice(n,200,replace=False))
    subset_meta={'selection_seed':20261204,'n_images':200,'indices':subset.tolist(),'image_ids':ids[subset].tolist(),'clean_manifest_sha256':sha256(meta_path)}
    subpath=pack.parent/'adversarial_subset.json'
    if subpath.exists(): assert read_json(subpath)==subset_meta
    else: atomic_json(subpath,subset_meta)
    for variant in VARIANTS:
        dest=DEP/'reference'/a.dataset/variant; dest.mkdir(parents=True,exist_ok=True)
        path=dest/'clean.npz'; report=dest/'clean.json'
        wrapper,names,model_manifest=load_wrapper(config,a.dataset,variant,a.device)
        provenance={'dataset':a.dataset,'variant':variant,'device':a.device,'torch':str(torch.__version__),'checkpoint_sha256':model_manifest['checkpoint_sha256'],'onnx_sha256':model_manifest['onnx_sha256'],'pack_manifest_sha256':sha256(meta_path),'n_images':n,'tf32':False}
        if path.exists() or report.exists():
            if not(path.exists() and report.exists()): raise FileExistsError('Partial reference output')
            saved=read_json(report); assert saved['provenance']==provenance and saved['npz_sha256']==sha256(path)
            print('Verified existing',a.dataset,variant,flush=True)
        else:
            outputs={k:[] for k in names}
            with torch.inference_mode():
                for i in range(n):
                    x=torch.from_numpy(np.array(pixels[i:i+1],copy=True)).to(a.device)
                    for k,v in zip(names,wrapper(x)):
                        value=v.detach().cpu().numpy(); assert np.isfinite(value).all(),k
                        outputs[k].append(value)
                    if (i+1)%100==0: print(a.dataset,variant,i+1,'/',n,flush=True)
            data={k:np.concatenate(v,axis=0) for k,v in outputs.items()}
            data.update(image_ids=ids,labels=labels)
            # Compare matched historical clean outputs, retaining discrepancies.
            historical=list((output_root(config)/'raw_runs').glob(f'{a.dataset}__{variant}__train-42__clean__fused*__seed-42.npz'))
            assert len(historical)==1, historical
            old_path=historical[0]; old_meta=read_json(old_path.with_suffix('.json'))
            assert old_meta['completed'] and old_meta['npz_sha256']==sha256(old_path)
            assert old_meta['checkpoint_sha256']==model_manifest['checkpoint_sha256']
            assert old_meta['split_sha256']==split_hash(config,a.dataset)
            historical_checks={}
            mapping={'native_routing_probabilities':'alpha_clean','native_probabilities':'probs_native_clean'}
            if 'policy_action' in data: mapping.update(policy_action='action_clean',automatic_release='automated_clean',selected_probabilities='probs_policy_clean',cautious_probabilities='probs_cautious_clean',detector_probability='detector_clean',native_risk='native_risk_clean',cautious_risk='cautious_risk_clean',selected_risk='selected_risk_clean')
            with np.load(old_path,allow_pickle=False) as old:
                assert np.array_equal(old['image_ids'],ids) and np.array_equal(old['labels'],labels)
                for k,v in mapping.items():
                    ref=old[v]; now=data[k]; assert ref.shape==now.shape
                    err=np.abs(now.astype(np.float64)-ref.astype(np.float64))
                    historical_checks[k]={'mae':float(err.mean()),'max_abs_error':float(err.max()),'allclose':bool(np.array_equal(ref,now) if ref.dtype.kind in 'biu' else np.allclose(now,ref,atol=2e-5,rtol=2e-4))}
                historical_checks['dominant_route_agreement']=float((data['native_routing_probabilities'].argmax(1)==old['alpha_clean'].argmax(1)).mean())
                historical_checks['native_label_vector_agreement']=float(((data['native_probabilities']>=.5)==(old['probs_native_clean']>=.5)).all(1).mean())
            save_npz(path,**data)
            summary={'provenance':provenance,'npz_sha256':sha256(path),'metrics':summarize(data),'historical_checks':historical_checks,'historical_raw_sha256':sha256(old_path)}
            atomic_json(report,summary); print(json.dumps(summary,indent=2),flush=True)
        del wrapper; gc.collect()
        if a.device.startswith('cuda'): torch.cuda.empty_cache()
    print('Clean pack and four reference outputs complete:',pack,flush=True)

if __name__=='__main__': main()
