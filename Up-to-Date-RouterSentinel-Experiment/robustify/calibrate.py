"""Fit score temperatures and policy thresholds on separate held-out images."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from torch.utils.data import DataLoader
from .integration import (atomic_json, config_hash, get_rows, load_config,
                          output_root, sha256, split_hash)
from .policy import apply_policy
from revision.data import PixelDataset


def fit_temperature(logits, labels):
    logits, labels = np.asarray(logits, dtype=float), np.asarray(labels, dtype=float)
    if not np.isfinite(logits).all() or not np.isin(labels, [0,1]).all():
        raise ValueError('Invalid calibration inputs')
    if len(np.unique(labels)) < 2:
        return 1.0, {'status': 'single_class_unfitted', 'n': len(labels)}
    def objective(log_temperature):
        scaled = logits / np.exp(log_temperature)
        return np.mean(np.logaddexp(0, scaled) - labels*scaled)
    fit = minimize_scalar(objective, bounds=(-3., 3.), method='bounded')
    if not fit.success:
        raise RuntimeError('Temperature fit failed')
    return float(np.exp(fit.x)), {'status':'fitted', 'n':len(labels), 'nll':float(fit.fun)}


def select_thresholds(detector_clean, native_clean, cautious_clean, config):
    settings=config['calibration']
    probability=settings['detector_clean_acceptance']
    coverage=settings['clean_coverage_target']
    if not 0 < probability <= 1 or not 0 < coverage <= 1:
        raise ValueError('Calibration proportions must be in (0,1]')
    detector_threshold = float(np.quantile(detector_clean, probability, method='higher'))
    release_score = np.minimum(np.where(detector_clean <= detector_threshold, native_clean, np.inf), cautious_clean)
    threshold = float(np.quantile(release_score, coverage, method='higher'))
    return {'detector_threshold':detector_threshold, 'risk_threshold':threshold,
            'reject_threshold':max(float(settings['reject_detector_probability']), detector_threshold)}


def collect(config, dataset, model, partition, device, limit=0):
    from .pgd import pgd_attack
    rows,bundle=get_rows(config,dataset,partition)
    if limit:
        rows=rows[:limit]
    # The selected CSA configurations determine preprocessing, not the head size.
    from .integration import dataset_paths
    base_config=json.loads((dataset_paths(config,dataset)['run_dir']/'config.json').read_text())
    image_size=int(base_config.get('image_size',224))
    loader=DataLoader(PixelDataset(rows,image_size,dataset,bundle),
                      batch_size=1 if config.get('_smoke') else config['calibration']['batch_size'], shuffle=False)
    values={key:[] for key in ('image_ids','detector_logits','risk_logits','detection_target','risk_targets','clean','native_probs','cautious_probs','labels')}
    model.eval()
    for batch_index,batch in enumerate(loader):
        x=batch['image'].to(device)
        labels=batch['labels'].to(device)
        variants=[('clean',x)]
        for index,target in enumerate(('router','fused')):
            adv=pgd_attack(model.adapter,x,target=target,epsilon=config['epsilon'],
                           steps=1 if config.get('_smoke') else config['calibration']['pgd_steps'],
                           seed=config['split_seed']+2*batch_index+index)
            variants.append((target,adv))
        for name,pixels in variants:
            with torch.no_grad(): out=model(pixels)
            native_error=(out['native_logits'].ge(0)!=labels.bool()).any(-1)
            cautious_error=(out['cautious_logits'].ge(0)!=labels.bool()).any(-1)
            values['image_ids'].extend(batch['image_id'])
            values['detector_logits'].append(out['detector_logits'].cpu().numpy())
            values['risk_logits'].append(out['risk_logits'].cpu().numpy())
            values['detection_target'].append((pixels-x).flatten(1).abs().amax(1).gt(1e-7).cpu().numpy())
            values['risk_targets'].append(torch.stack([native_error,cautious_error],1).cpu().numpy())
            values['clean'].append(np.full(len(x), name=='clean'))
            values['native_probs'].append(out['native_logits'].sigmoid().cpu().numpy())
            values['cautious_probs'].append(out['cautious_logits'].sigmoid().cpu().numpy())
            values['labels'].append(labels.cpu().numpy())
        print(f'{dataset} {partition} batch {batch_index+1}/{len(loader)}',flush=True)
    return {key:np.asarray(value) if key=='image_ids' else np.concatenate(value) for key,value in values.items()}


def calibrate(config,dataset,mode,seed,device='cpu'):
    from .training import load_sentinel
    folder=output_root(config)/'models'/dataset/f'{mode}_seed{seed}'
    path=folder/'calibration.json'
    if path.exists():
        from .policy import get_calibration
        existing=get_calibration(config,dataset,mode,seed)
        if existing['config_sha256'] != config_hash(config):
            raise ValueError('Existing calibration uses different configuration')
        print(f'Calibration already complete {path}')
        return existing
    model,payload=load_sentinel(config,dataset,mode,seed,device)
    score=collect(config,dataset,model,'score_calibration',device,1 if config.get('_smoke') else 0)
    policy=collect(config,dataset,model,'policy_calibration',device,1 if config.get('_smoke') else 0)
    temperatures={}
    fits={}
    for name,logits,labels in [('detector',score['detector_logits'],score['detection_target']),
                              ('native',score['risk_logits'][:,0],score['risk_targets'][:,0]),
                              ('cautious',score['risk_logits'][:,1],score['risk_targets'][:,1])]:
        temperatures[name],fits[name]=fit_temperature(logits,labels)
    sigmoid=lambda x: 1./(1.+np.exp(-np.clip(x,-80,80)))
    clean=policy['clean'].astype(bool)
    detector=sigmoid(policy['detector_logits']/temperatures['detector'])
    native=sigmoid(policy['risk_logits'][:,0]/temperatures['native'])
    cautious=sigmoid(policy['risk_logits'][:,1]/temperatures['cautious'])
    thresholds=select_thresholds(detector[clean],native[clean],cautious[clean],config)
    release=(native<=thresholds['risk_threshold'])&(detector<=thresholds['detector_threshold'])
    release |= cautious<=thresholds['risk_threshold']
    value={'schema_version':1,'dataset':dataset,'mode':mode,'training_seed':seed,
           'smoke':bool(config.get('_smoke',False)), 'temperatures':temperatures,
           'temperature_fits':fits, **thresholds,
           'checkpoint_sha256':sha256(folder/'best.pt'), 'split_sha256':split_hash(config,dataset),
           'config_sha256':config_hash(config), 'clean_coverage_target':config['calibration']['clean_coverage_target'],
           'policy_calibration_clean_coverage':float(release[clean].mean()),
           'score_calibration_images':int(score['clean'].sum()),
           'policy_calibration_images':int(clean.sum()),
           'risk_target':'any incorrect class in the three-label prediction',
           'interpretation':'Empirical clean coverage on held-out policy calibration. No certified or deployment risk guarantee.'}
    np.savez_compressed(folder/'score_calibration.npz',**score)
    np.savez_compressed(folder/'policy_calibration.npz',**policy)
    atomic_json(path,value)
    print(json.dumps(value,indent=2),flush=True)
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--dataset',choices=['bdd100k','nuimages'],required=True)
    parser.add_argument('--mode',choices=['full','sentinel'],default='full')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    config=load_config(args.config);config['_smoke']=args.smoke
    calibrate(config,args.dataset,args.mode,args.seed,args.device)


if __name__=='__main__': main()
