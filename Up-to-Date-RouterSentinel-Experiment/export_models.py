"""Export existing Router-Sentinel checkpoints; no training or calibration."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from torch import nn
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from robustify.integration import load_config, load_base, get_rows, sha256, split_hash, config_hash, atomic_json, dataset_paths, output_root
from robustify.training import load_sentinel
from robustify.policy import get_calibration, apply_policy
from revision.data import PixelDataset, class_names_for

NATIVE = ('router_logits', 'native_routing_probabilities', 'native_logits', 'native_probabilities')
DEFENSE = ('cautious_routing_probabilities', 'cautious_logits', 'cautious_probabilities', 'detector_logits', 'risk_logits', 'detector_probability', 'native_risk', 'cautious_risk', 'selected_risk', 'selected_logits', 'selected_probabilities', 'policy_action', 'automatic_release')

class Native(nn.Module):
    def __init__(self, adapter):
        super().__init__(); self.adapter = adapter
    def forward(self, pixels):
        c = self.adapter.forward_components(pixels)
        return c['router_logits'], c['alpha'], c['fused_logits'], c['fused_logits'].sigmoid()

class Defended(nn.Module):
    def __init__(self, model, calibration):
        super().__init__(); self.model = model; self.calibration = calibration
    def forward(self, pixels):
        o = self.model(pixels)
        c = o['components']
        p = apply_policy(o, self.calibration)
        return (c['router_logits'], c['alpha'], o['native_logits'], o['native_logits'].sigmoid(),
                o['cautious_alpha'], o['cautious_logits'], o['cautious_logits'].sigmoid(),
                o['detector_logits'], o['risk_logits'], p['attack_probability'], p['native_risk'],
                p['cautious_risk'], p['selected_risk'], p['logits'], p['probabilities'],
                p['action'], p['automated'])

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset', choices=['bdd100k','nuimages'], required=True)
    ap.add_argument('--variant', choices=['baseline','advtrain','sentinel','full'], required=True)
    ap.add_argument('--pilot', type=int, default=8)
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    if a.pilot < 1 or a.threads < 1: ap.error('pilot and threads must be positive')
    torch.set_num_threads(a.threads)
    config = load_config(ROOT / 'configs/default.json'); config['_smoke'] = False
    cal = None
    if a.variant == 'baseline':
        adapter, info = load_base(config,a.dataset,'cpu')
        checkpoint = Path(info['checkpoint_path']); wrapper = Native(adapter)
        size = info['image_size']
    else:
        mode = 'full' if a.variant == 'advtrain' else a.variant
        model,payload = load_sentinel(config,a.dataset,mode,42,'cpu')
        checkpoint = output_root(config) / 'models' / a.dataset / (mode+'_seed42') / 'best.pt'
        size = payload['base_info']['image_size']
        if a.variant == 'advtrain': wrapper = Native(model.adapter)
        else:
            cal = get_calibration(config,a.dataset,mode,42)
            wrapper = Defended(model,cal)
    wrapper.eval().requires_grad_(False)
    names = NATIVE + (DEFENSE if cal is not None else ())
    rows,bundle = get_rows(config,a.dataset,'test')
    ds = PixelDataset(rows,size,a.dataset,bundle)
    # Fixed spread across original ordered test manifest; no outcome selection.
    indices = np.linspace(0,len(ds)-1,min(a.pilot,len(ds)),dtype=int)
    x = ds[int(indices[0])]['image'].unsqueeze(0).float().contiguous()
    dest = ROOT/'Jetson-Router-Sentinel'/'models'/a.dataset/a.variant
    dest.mkdir(parents=True,exist_ok=True)
    final = dest/'model.onnx'
    if final.exists(): raise FileExistsError(f'{final} exists; preserve the previous export before retrying')
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        path = Path(tmp)/'model.onnx'
        with torch.no_grad():
            torch.onnx.export(wrapper,x,str(path),input_names=['pixels'],output_names=list(names),opset_version=17,dynamo=False,do_constant_folding=True,external_data=False)
        onnx.checker.check_model(str(path))
        graph = onnx.load(str(path)); nodes = len(graph.graph.node); del graph; gc.collect()
        opts = ort.SessionOptions(); opts.intra_op_num_threads = a.threads; opts.inter_op_num_threads = 1
        session = ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
        stats = {k:{'max_abs_error':0.,'allclose':True} for k in names}
        agreements = {'dominant_route':0,'native_label_vector':0}
        if cal is not None: agreements.update(policy_action=0,automatic_release=0,selected_label_vector=0,cautious_label_vector=0)
        mismatches=[]
        for i in indices:
            item = ds[int(i)]; x = item['image'].unsqueeze(0).float().contiguous()
            with torch.no_grad(): ref = dict(zip(names,(v.cpu().numpy() for v in wrapper(x))))
            out = dict(zip(names,session.run(list(names),{'pixels':x.numpy()})))
            for k in names:
                r,s=ref[k],out[k]
                if r.shape != s.shape or not np.isfinite(r).all() or not np.isfinite(s).all(): raise ValueError(f'Invalid output {k}')
                err=float(np.max(np.abs(r.astype(np.float64)-s.astype(np.float64))))
                stats[k]['max_abs_error']=max(stats[k]['max_abs_error'],err)
                ok=np.array_equal(r,s) if r.dtype.kind in 'biu' else np.allclose(r,s,atol=2e-5,rtol=2e-4)
                stats[k]['allclose'] &= bool(ok)
            checks={'dominant_route':np.array_equal(ref['native_routing_probabilities'].argmax(1),out['native_routing_probabilities'].argmax(1)), 'native_label_vector':np.array_equal(ref['native_logits']>=0,out['native_logits']>=0)}
            if cal is not None:
                for k in ('policy_action','automatic_release'): checks[k]=np.array_equal(ref[k],out[k])
                for k in ('selected','cautious'): checks[k+'_label_vector']=np.array_equal(ref[k+'_logits']>=0,out[k+'_logits']>=0)
            for k,v in checks.items(): agreements[k]+=int(v)
            if not all(checks.values()):
                mismatches.append({'image_id':str(item['image_id']),'checks':{k:bool(v) for k,v in checks.items()},'reference':{k:v.tolist() for k,v in ref.items()},'onnx':{k:v.tolist() for k,v in out.items()}})
        report={'dataset':a.dataset,'variant':a.variant,'n_images':len(indices),'image_ids':[str(ds.image_ids[int(i)]) for i in indices], 'provider':session.get_providers(),'atol':2e-5,'rtol':2e-4,'outputs':stats,'agreement_counts':agreements,'hard_mismatches':mismatches,'passed':all(v['allclose'] for v in stats.values()) and all(v==len(indices) for v in agreements.values())}
        atomic_json(dest/'cpu_parity.json',report)
        print(json.dumps(report,indent=2),flush=True)
        if not report['passed']: raise RuntimeError('Pilot parity failed; inspect cpu_parity.json; no final model published')
        del session
        os.replace(path,final)
    if cal is not None: atomic_json(dest/'calibration.json',cal)
    atomic_json(dest/'manifest.json',{'dataset':a.dataset,'variant':a.variant,'training_seed':42,'checkpoint_sha256':sha256(checkpoint),'config_sha256':config_hash(config),'split_sha256':split_hash(config,a.dataset),'onnx_sha256':sha256(final),'onnx_bytes':final.stat().st_size,'onnx_nodes':nodes,'opset':17,'precision':'FP32','input_shape':[1,3,size,size],'input_range':[0,1],'class_names':class_names_for(a.dataset),'output_names':list(names),'calibration_sha256':sha256(dest/'calibration.json') if cal is not None else None,'torch':str(torch.__version__),'onnx':onnx.__version__,'onnxruntime':ort.__version__,'policy_semantics':'0 accept, 1 cautious route, 2 review, 3 reject; selected candidates for deferred inputs are diagnostics only' if cal is not None else 'native prediction only'})
    print('Exported',final,flush=True)

if __name__=='__main__': main()
