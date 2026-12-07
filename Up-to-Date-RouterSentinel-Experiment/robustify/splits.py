"""Build disjoint mitigation partitions without reading evaluation outcomes."""
from __future__ import annotations
import argparse
import hashlib
import json
import numpy as np
from .integration import (atomic_json, base_output_root, dataset_paths, load_config, sha256, split_path)
from revision.data import load_metadata, resolve_image_path


def partition_ids(train_ids, val_ids, test_ids, evaluation_ids, counts, seed):
    if any(len(ids) != len(set(ids)) for ids in (train_ids, val_ids, test_ids, evaluation_ids)):
        raise ValueError('Input partition contains duplicate IDs')
    train, val, test = set(train_ids), set(val_ids), set(test_ids)
    if train & test:
        raise ValueError('Original training and fixed test overlap')
    if not set(evaluation_ids) <= test or len(evaluation_ids) != 1000:
        raise ValueError('Use the released 1,000-image evaluation cohort')
    valid = sorted(val - train - test)
    train = sorted(train)
    rng = np.random.default_rng(seed)
    rng.shuffle(train)
    rng.shuffle(valid)
    required_train = counts['train'] + counts['acquisition']
    required_val = sum(counts[key] for key in ('selection', 'score_calibration', 'policy_calibration'))
    if required_train > len(train) or required_val > len(valid):
        raise ValueError('Requested partitions exceed available disjoint images')
    if any(not isinstance(n, int) or n < 1 for n in counts.values()):
        raise ValueError('Partition sizes must be positive integers')
    result = {'train': train[:counts['train']],
              'acquisition': train[counts['train']:required_train], 'test': list(evaluation_ids)}
    offset = 0
    for name in ('selection', 'score_calibration', 'policy_calibration'):
        result[name] = valid[offset:offset + counts[name]]
        offset += counts[name]
    for i, name in enumerate(result):
        for other in list(result)[i+1:]:
            if set(result[name]) & set(result[other]):
                raise AssertionError(f'Partition overlap {name}/{other}')
    return result, {'original_validation': len(val_ids), 'disjoint_validation_pool': len(valid),
                    'removed_validation_overlap': len(val_ids) - len(valid),
                    'reserved_test_pool': len(test), 'unused_disjoint_validation': len(valid)-required_val}


def prepare(config, dataset, validate_images=False):
    paths = dataset_paths(config, dataset)
    records = {name: load_metadata(dataset, str(paths['metadata_dir']), name)[0]
               for name in ('train', 'val', 'test_fixed')}
    source = json.loads(paths['manifest'].read_text())
    evaluation = source['image_ids']
    partitions, audit = partition_ids(*[[r['image_id'] for r in records[name]]
        for name in ('train', 'val', 'test_fixed')], evaluation, config['splits'], config['split_seed'])
    payload = {'schema_version': 1, 'dataset': dataset, 'split_seed': config['split_seed'],
               'source_manifest_sha256': sha256(paths['manifest']),
               'metadata_sha256': {name: sha256(paths['metadata_dir']/f'{name}.json') for name in records},
               'base_checkpoint_sha256': sha256(paths['run_dir']/'checkpoints/best.pt'),
               'partitions': partitions, 'audit': audit,
               'note': 'Calibration is disjoint from defense fitting and selection. The original base checkpoint used its historical validation pool for model selection.'}
    path = split_path(config, dataset)
    if path.exists() and json.loads(path.read_text()) != payload:
        raise FileExistsError(f'Different existing split file {path}; use a new output directory')
    atomic_json(path, payload)
    if validate_images:
        selected={image_id for values in partitions.values() for image_id in values}
        all_rows={row['image_id']:row for values in records.values() for row in values}
        failures=[]
        for image_id in sorted(selected):
            try:
                resolve_image_path(all_rows[image_id]['image_path'],dataset)
            except (FileNotFoundError,ValueError) as error:
                failures.append({'image_id':image_id,'error':str(error)})
        image_audit={'dataset':dataset,'checked_images':len(selected),'missing_or_ambiguous':len(failures),
                     'examples':failures[:20],'check':'File existence and unambiguous path resolution; no full image decoding'}
        atomic_json(base_output_root(config)/'audits'/f'{dataset}_image_paths.json',image_audit)
        if failures:
            raise FileNotFoundError(f'{len(failures)} required images could not be resolved; inspect the image-path audit')
    print(json.dumps({'dataset': dataset, 'sizes': {k: len(v) for k,v in partitions.items()}, **audit}), flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--dataset', choices=['bdd100k','nuimages','both'], default='both')
    parser.add_argument('--validate-images',action='store_true')
    args=parser.parse_args()
    config=load_config(args.config)
    for dataset in (config['datasets'] if args.dataset=='both' else [args.dataset]):
        prepare(config,dataset,args.validate_images)


if __name__ == '__main__':
    main()
