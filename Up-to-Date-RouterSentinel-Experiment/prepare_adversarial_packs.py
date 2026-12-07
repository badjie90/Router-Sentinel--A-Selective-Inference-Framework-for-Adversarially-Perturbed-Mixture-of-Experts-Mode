"""Prepare matched FP32 adversarial inputs and references without changing experiments."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DEP = ROOT / 'Jetson-Router-Sentinel'
os.environ.setdefault('MPLCONFIGDIR', str(DEP / 'environment' / 'matplotlib-cache'))
sys.path.insert(0, str(ROOT))
from robustify.evaluate import _attack, _image_seed, _fingerprint, _observe
from robustify.integration import (load_config, config_hash, split_hash, get_rows,
                                   output_root, activate_framework, dataset_paths)
from revision.data import stable_image_id, class_names_for
from prepare_clean_packs import load_wrapper
from adversarial_pack_io import (read_json, checksum, verify_clean_pack, validate_pixels,
                                  validate_outputs, attack_outcome, PackStore)
from adversarial_metrics import summarize, compare_outputs
from adversarial_surrogate import load_cached_surrogate

CONFIGURATIONS = (
    ('baseline', 'square', 'router'), ('baseline', 'square', 'fused'),
    ('baseline', 'hopskipjump', 'router'), ('baseline', 'transfer_pgd', 'fused'),
    ('full', 'square', 'router'), ('full', 'square', 'fused'),
    ('full', 'hopskipjump', 'router'), ('full', 'transfer_pgd', 'fused'),
    ('full', 'square', 'policy'), ('full', 'hopskipjump', 'policy'),
    ('full', 'adaptive_pgd', 'policy'),
)


def load_inputs(config, dataset, variant):
    rows, _ = get_rows(config, dataset, 'test')
    ids = np.asarray([stable_image_id(row, dataset) for row in rows])
    labels = np.asarray([[row[k] for k in ('car_present', 'pedestrian_present', 'traffic_sign_present')]
                         for row in rows])
    folder = DEP / 'models' / dataset / variant
    model = read_json(folder / 'manifest.json')
    if (model['dataset'] != dataset or model['variant'] != variant or model['training_seed'] != 42
            or model['precision'] != 'FP32' or model['config_sha256'] != config_hash(config)
            or model['split_sha256'] != split_hash(config, dataset)
            or model['onnx_sha256'] != checksum(folder / 'model.onnx')):
        raise ValueError('Exported model provenance mismatch')
    pack = DEP / 'packs' / dataset / 'clean'
    expected = dict(dataset=dataset, n_images=1000, class_names=class_names_for(dataset),
                    split_sha256=split_hash(config, dataset), config_sha256=config_hash(config),
                    input_shape=model['input_shape'], dtype='float32', input_range=[0, 1])
    data = verify_clean_pack(pack, pack.parent / 'adversarial_subset.json', ids, labels, expected)
    if len(data[0]) != 1000 or len(data[3]) != 200:
        raise ValueError('Expected the existing 1000-image clean pack and 200-image subset')
    return (*data, model)


def verify_history(config, args, model, ids, labels, calibration):
    stem = (f'{args.dataset}__{args.variant}__train-42__{args.attack}__{args.target}'
            f'__eps-{args.epsilon:.8g}__seed-42')
    path = output_root(config) / 'raw_runs' / (stem + '.npz')
    meta = read_json(path.with_suffix('.json'))
    p = meta['provenance']
    expected = dict(dataset=args.dataset, variant=args.variant, train_seed=42, attack=args.attack,
                    target=args.target, attack_seed=42, epsilon=args.epsilon, n_images=1000,
                    image_ids_sha256=_fingerprint(ids.tolist()), checkpoint_sha256=model['checkpoint_sha256'],
                    calibration_sha256=_fingerprint(calibration) if calibration is not None else None,
                    config_sha256=config_hash(config), split_sha256=split_hash(config, args.dataset),
                    query_budget=1000 if args.attack in ('square', 'hopskipjump') else None,
                    query_checkpoints=list(args.query_checkpoints) if args.attack in ('square', 'hopskipjump') else [],
                    pgd_steps=100, pgd_restarts=3, smoke=False)
    for key, value in expected.items():
        if p.get(key) != value:
            raise ValueError('Historical provenance mismatch: ' + key)
    for field, root in (('source_sha256', ROOT / 'robustify'),
                        ('framework_source_sha256', activate_framework(config) / 'revision')):
        for name, digest in p[field].items():
            if checksum(root / name) != digest:
                raise ValueError('Historical attack source changed: ' + name)
    if not meta.get('completed') or checksum(path) != meta['npz_sha256']:
        raise ValueError('Historical result missing completion marker or checksum mismatch')
    with np.load(path, allow_pickle=False) as history:
        if not np.array_equal(history['image_ids'], ids) or not np.array_equal(history['labels'], labels):
            raise ValueError('Historical image identity or label order mismatch')
    return path, meta


def runtime_info(device, threads):
    import onnx
    import onnxruntime
    import scipy
    import sklearn
    import torchvision
    info = dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                torchvision=torchvision.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                onnx=onnx.__version__, onnxruntime=onnxruntime.__version__,
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                device=str(device), threads=threads, tf32=False, cudnn_deterministic=True,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), platform=platform.platform())
    if device.type == 'cuda':
        props = torch.cuda.get_device_properties(device)
        info['gpu'] = dict(name=props.name, total_memory=props.total_memory,
                           capability=[props.major, props.minor], uuid=str(getattr(props, 'uuid', 'unavailable')))
    else:
        info['gpu'] = None
    return info


def source_hashes(config):
    files = list((ROOT / 'robustify').glob('*.py')) + list((activate_framework(config) / 'revision').glob('*.py'))
    files += [Path(__file__).parent / name for name in (
        'prepare_adversarial_packs.py', 'adversarial_pack_io.py', 'adversarial_metrics.py',
        'adversarial_surrogate.py', 'prepare_clean_packs.py', 'export_models.py', 'run_adversarial_suite.sh')]
    return {str(path): checksum(path) for path in sorted(files)}


def fresh_outputs(wrapper, names, pixels):
    with torch.no_grad():
        outputs = {name: value.detach().cpu().numpy()[0].copy()
                   for name, value in zip(names, wrapper(pixels))}
    validate_outputs(outputs)
    return outputs


def history_comparison(store, path, meta, indices):
    with np.load(path, allow_pickle=False) as history:
        comparison = compare_outputs(store.references('clean'), store.references('adv'), history, indices)
        comparison['attack_records'] = {}
        comparison['attack_records_allclose'] = True
        for key in ('eligible', 'attack_success', 'linf', 'queries', 'first_success_query', 'adversarial_state'):
            fresh = np.array([r[key] for r in store.state['records']])
            old = history[key][indices]
            same = np.isclose(fresh, old, atol=2e-5, rtol=2e-4) if key == 'linf' else fresh == old
            comparison['attack_records'][key] = dict(agreement=float(same.mean()),
                                                       differing_source_indices=indices[~same].tolist())
            comparison['attack_records_allclose'] &= bool(same.all())
        statuses = meta.get('attack_status', meta.get('attack_statuses'))
        if isinstance(statuses, list) and len(statuses) == 1000:
            comparison['attack_status_agreement'] = float(np.mean([
                r['status'] == statuses[int(index)] for r, index in zip(store.state['records'], indices)]))
    comparison['interpretation'] = 'Discrepancies are retained. Fresh references for saved tensors are the primary embedded comparison.'
    return comparison


def run(args):
    if (args.variant, args.attack, args.target) not in CONFIGURATIONS:
        raise ValueError('This combination is outside the 22 specified configurations')
    if args.threads < 1 or (args.pilot is not None and not 1 <= args.pilot <= 200):
        raise ValueError('threads must be positive; pilot must be between 1 and 200')
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    config = load_config(ROOT / 'configs/default.json')
    config['_smoke'] = False
    if output_root(config).resolve() != (ROOT / 'results').resolve():
        raise ValueError('Use production results; unset ROBUST_OUTPUT_DIR')
    settings = config['evaluation']
    if config['epsilon'] != 8 / 255 or any(settings[k] != v for k, v in
        (('query_budget', 1000), ('pgd_steps', 100), ('pgd_restarts', 3))):
        raise ValueError('Production settings differ from the requested evaluation')
    args.epsilon, args.queries, args.pgd_steps, args.pgd_restarts = 8 / 255, 1000, 100, 3
    args.query_checkpoints = tuple(sorted({int(q) for q in settings['query_checkpoints'] if 0 < int(q) <= 1000} | {1000}))
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in this process')
    namespace = 'adversarial' if args.pilot is None else f'adversarial_pilot_{args.pilot}'
    path = DEP / 'packs' / args.dataset / namespace / f'{args.variant}__{args.attack}__{args.target}__seed42'
    path.mkdir(parents=True, exist_ok=True)
    with (path / '.lock').open('a+') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another worker holds this configuration lock') from None
        pixels, ids, labels, all_indices, manifest = load_inputs(config, args.dataset, args.variant)
        indices = all_indices if args.pilot is None else all_indices[:args.pilot]
        # Reuse the export loader, including checkpoint, ONNX and calibration verification.
        wrapper, names, checked_manifest = load_wrapper(config, args.dataset, args.variant, device)
        if checked_manifest != manifest:
            raise ValueError('Exported manifest changed during verification')
        sentinel = wrapper.model if args.variant == 'full' else None
        adapter = sentinel.adapter if sentinel is not None else wrapper.adapter
        calibration = wrapper.calibration if sentinel is not None else None
        history_path, historical = verify_history(config, args, manifest, ids, labels, calibration)
        surrogate, transfer = None, None
        if args.attack == 'transfer_pgd':
            info = dict(image_size=manifest['input_shape'][-1], class_names=manifest['class_names'])
            surrogate, transfer = load_cached_surrogate(config, args.dataset, args.variant, info,
                manifest['checkpoint_sha256'], args.target, 42, device, ids.tolist())
            for key in ('bank_sha256', 'surrogate_sha256'):
                if transfer[key] != historical['transfer'][key]:
                    raise ValueError('Surrogate cache differs from historical generation: ' + key)
        clean_path = DEP / 'packs' / args.dataset / 'clean'
        model_path = DEP / 'models' / args.dataset / args.variant
        provenance = dict(schema_version=1, dataset=args.dataset, variant=args.variant,
            attack=args.attack, target=args.target, train_seed=42, attack_seed=42, epsilon=args.epsilon,
            query_budget=1000, pgd_steps=100, pgd_restarts=3, query_checkpoints=list(args.query_checkpoints),
            original_evaluation_settings=settings, pilot=args.pilot is not None, n_images=len(indices),
            source_indices=indices.tolist(), image_ids_sha256=_fingerprint(ids[indices].tolist()),
            clean_pixels_path=str(clean_path / 'pixels.npy'),
            clean_manifest_sha256=checksum(clean_path / 'manifest.json'),
            subset_sha256=checksum(clean_path.parent / 'adversarial_subset.json'),
            source_manifest_sha256=checksum(dataset_paths(config, args.dataset)['manifest']),
            split_sha256=split_hash(config, args.dataset), config_sha256=config_hash(config),
            config_file_sha256=checksum(ROOT / 'configs/default.json'),
            exported_manifest_sha256=checksum(model_path / 'manifest.json'), model=manifest,
            calibration_sha256=manifest['calibration_sha256'],
            historical_path=str(history_path), historical_sha256=checksum(history_path),
            historical_metadata_sha256=checksum(history_path.with_suffix('.json')),
            source_sha256=source_hashes(config), software=runtime_info(device, args.threads),
            transfer=transfer, ground_truth_used_for_attack=False, precision='FP32')
        x0 = torch.from_numpy(np.array(pixels[int(indices[0]):int(indices[0]) + 1], copy=True)).to(device)
        template = fresh_outputs(wrapper, names, x0)
        store = PackStore(path, provenance, ids[indices], labels[indices], indices, pixels, template, args.resume)
        if store.verify_final():
            print('Verified complete pack:', path, flush=True)
            return path
        start = len(store.state['records'])
        print(f'{args.dataset}/{args.variant}/{args.attack}/{args.target}: resume {start}/{len(indices)}', flush=True)
        for i in range(start, len(indices)):
            tick = time.perf_counter()
            source_index = int(indices[i])
            clean_array = np.array(pixels[source_index], copy=True)
            validate_pixels(clean_array, clean_array, args.epsilon, 0, args.queries)
            x = torch.from_numpy(clean_array[None]).to(device)
            clean = fresh_outputs(wrapper, names, x)
            _, _, clean_policy, _ = _observe(adapter, sentinel, calibration, x, config['model']['cautious_mix'])
            result, eligible, forwards = _attack(args, config, adapter, sentinel, calibration, x,
                clean_policy, surrogate, _image_seed(42, ids[source_index]))
            candidate = result.x_adv.detach().cpu().numpy()
            if candidate.shape != (1, *clean_array.shape):
                raise ValueError('Attack returned an invalid pixel shape')
            validate_pixels(clean_array, candidate[0], args.epsilon, result.queries, args.queries)
            saved = store.stage_pixels(i, candidate[0])
            if not np.array_equal(saved, candidate[0]):
                raise ValueError('Saved adversarial pixels differ from the generated tensor')
            # Always infer from the saved mmap row, never from an unsaved candidate.
            adv = fresh_outputs(wrapper, names, torch.from_numpy(saved[None]).to(device))
            linf, l2 = validate_pixels(clean_array, saved, args.epsilon, result.queries, args.queries)
            verified_eligible, success = attack_outcome(args.target, clean, adv)
            if bool(eligible) != verified_eligible or (not eligible and (linf != 0 or result.queries != 0)):
                raise ValueError('Original attack eligibility or deferred-image semantics mismatch')
            record = dict(eligible=verified_eligible, attack_success=success, linf=linf, l2=l2,
                queries=int(result.queries), first_success_query=-1 if result.first_success_query is None else int(result.first_success_query),
                adversarial_state=linf > 1e-7, status=result.status,
                outcome='ineligible' if not eligible else ('successful' if success else 'unsuccessful'),
                attack_reported_success=None if result.success is None else bool(result.success),
                reported_success_scope='target_not_queried' if args.attack == 'transfer_pgd' else 'target',
                attack_metadata=result.metadata, attack_endpoint_forwards=forwards,
                image_seed=_image_seed(42, ids[source_index]), elapsed_seconds=time.perf_counter() - tick)
            store.commit(i, clean, adv, record)
            print(f'{args.dataset}/{args.variant}/{args.attack}/{args.target}: {i + 1}/{len(indices)} {record["outcome"]}', flush=True)
            del result
        comparison = history_comparison(store, history_path, historical, indices)
        store.finalize(summarize(store.references('clean'), store.references('adv'), labels[indices],
                                 store.state['records']), comparison)
        print('Completed pilot pack:' if args.pilot else 'Completed evaluation pack:', path, flush=True)
        return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('bdd100k', 'nuimages'), required=True)
    parser.add_argument('--variant', choices=('baseline', 'full'), required=True)
    parser.add_argument('--attack', choices=('square', 'hopskipjump', 'transfer_pgd', 'adaptive_pgd'), required=True)
    parser.add_argument('--target', choices=('router', 'fused', 'policy'), required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--pilot', type=int, metavar='N', help='Use first N fixed-subset images in a separate validation directory')
    parser.add_argument('--resume', action='store_true')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
