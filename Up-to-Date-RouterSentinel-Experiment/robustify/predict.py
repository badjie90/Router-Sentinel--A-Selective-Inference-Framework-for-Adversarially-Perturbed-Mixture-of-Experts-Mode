"""Observed-image inference with explicit automatic-release semantics."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms
from .integration import dataset_paths, load_config
from .policy import ACTION_NAMES, apply_policy, get_calibration


def prediction_records(outputs,calibration,class_names):
    policy=apply_policy(outputs,calibration)
    records=[]
    for i,code in enumerate(policy['action'].tolist()):
        automatic=bool(policy['automated'][i])
        records.append({'action':ACTION_NAMES[code], 'automatic_release':automatic,
            'probabilities':dict(zip(class_names,policy['probabilities'][i].tolist())) if automatic else None,
            'predictions':dict(zip(class_names,policy['logits'][i].ge(0).tolist())) if automatic else None,
            'adversarial_state_score':float(policy['attack_probability'][i]),
            'estimated_native_error_risk':float(policy['native_risk'][i]),
            'estimated_cautious_error_risk':float(policy['cautious_risk'][i])})
    return records


def main():
    from .training import load_sentinel
    from revision.data import class_names_for
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--dataset',required=True,choices=['bdd100k','nuimages'])
    parser.add_argument('--mode',choices=['full','sentinel'],default='full')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--image',required=True,type=Path)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args();config=load_config(args.config);config['_smoke']=args.smoke
    model,_=load_sentinel(config,args.dataset,args.mode,args.seed,args.device)
    calibration=get_calibration(config,args.dataset,args.mode,args.seed)
    base=json.loads((dataset_paths(config,args.dataset)['run_dir']/'config.json').read_text())
    size=int(base.get('image_size',224))
    preprocess=transforms.Compose([transforms.Resize(int(size*1.14)),transforms.CenterCrop(size),transforms.ToTensor()])
    with Image.open(args.image) as source:
        pixels=preprocess(source.convert('RGB')).unsqueeze(0).to(args.device)
    with torch.no_grad():
        records=prediction_records(model.eval()(pixels),calibration,class_names_for(args.dataset))
    print(json.dumps(records[0],indent=2,allow_nan=False))


if __name__=='__main__': main()
