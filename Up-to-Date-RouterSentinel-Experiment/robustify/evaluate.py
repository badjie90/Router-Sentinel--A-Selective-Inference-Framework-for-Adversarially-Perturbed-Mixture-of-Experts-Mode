"""Controlled task evaluation and deployment-policy attacks on fixed test IDs."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from .integration import (atomic_json, config_hash, get_rows, load_base, load_config,
                          output_root, sha256, split_hash, activate_framework, dataset_paths)
from .adaptive import PolicyOracle, adaptive_pgd
from .policy import apply_policy, get_calibration
from revision.adapters import controlled_conditions
from revision.attacks import AttackResult, hopskipjump_attack, square_attack
from revision.data import PixelDataset, class_names_for
from revision.surrogates import (AcquisitionData, IndependentSurrogate,
                                acquire_surrogate_targets, train_surrogate, transfer_pgd)


def _image_seed(seed, image_id):
    hashed = hashlib.blake2b(str(image_id).encode(), digest_size=8).digest()
    return (int(seed) ^ int.from_bytes(hashed, 'little')) % (2**63 - 1)


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _save_torch(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + f'.{os.getpid()}.tmp')
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _save_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.' + path.name + f'.{os.getpid()}.tmp')
    try:
        with temporary.open('wb') as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _components(outputs):
    return outputs.get('components', outputs)


def _verify_completed_result(npz_path, json_path, provenance, root):
    """Validate the complete artifact graph before skipping an existing run."""
    if not (npz_path.is_file() and json_path.is_file()):
        raise FileExistsError(f'Incomplete artifact pair requires inspection: {npz_path.stem}')
    old = json.loads(json_path.read_text())
    if (not old.get('completed') or old.get('provenance') != provenance
            or old.get('npz_sha256') != sha256(npz_path)):
        raise FileExistsError(f'Existing result has different provenance or corrupted arrays: {npz_path.stem}')
    snapshots = old.get('query_prefix_artifacts', [])
    budgets = [snapshot['requested_query_budget'] for snapshot in snapshots]
    if sorted(budgets) != sorted(provenance['query_checkpoints']):
        raise FileExistsError(f'Query-prefix inventory is incomplete: {npz_path.stem}')
    for snapshot in snapshots:
        prefix_path = (root / snapshot['path']).resolve()
        if root.resolve() not in prefix_path.parents:
            raise ValueError('Query-prefix artifact escapes the output directory')
        companion = prefix_path.with_suffix('.json')
        if (not prefix_path.is_file() or sha256(prefix_path) != snapshot['sha256']
                or not companion.is_file() or sha256(companion) != snapshot['metadata_sha256']):
            raise FileExistsError(f'Missing or corrupted query prefix: {prefix_path}')
        metadata = json.loads(companion.read_text())
        if (metadata.get('parent_provenance') != provenance
                or metadata.get('requested_query_budget') != snapshot['requested_query_budget']
                or metadata.get('npz_sha256') != snapshot['sha256']):
            raise FileExistsError(f'Query-prefix metadata does not match its parent: {prefix_path}')


def _load_variant(config, dataset, variant, train_seed, device):
    if variant == 'baseline':
        adapter, info = load_base(config, dataset, device)
        return adapter.eval(), None, info, Path(info['checkpoint_path'])
    from .training import load_sentinel
    mode = 'full' if variant in ('full', 'advtrain') else 'sentinel'
    model, payload = load_sentinel(config, dataset, mode, train_seed, device)
    checkpoint = output_root(config) / 'models' / dataset / f'{mode}_seed{train_seed}' / 'best.pt'
    original = json.loads((dataset_paths(config, dataset)['run_dir'] / 'config.json').read_text())
    info = {'image_size': int(original.get('image_size', 224)),
            'class_names': class_names_for(dataset)}
    return model.adapter.eval(), model.eval() if variant != 'advtrain' else None, info, checkpoint


@torch.no_grad()
def _observe(adapter, sentinel, calibration, pixels, cautious_mix):
    if sentinel is not None:
        outputs = sentinel(pixels)
        return _components(outputs), outputs, apply_policy(outputs, calibration), 3 * len(pixels)
    components = adapter.forward_components(pixels)
    from .model import audit_views
    routes = [adapter.attack_outputs(view, 'router').softmax(-1) for view in audit_views(pixels)]
    alpha = (1 - cautious_mix) * torch.stack(routes).mean(0) + cautious_mix / components['alpha'].shape[1]
    cautious = adapter.fuse(components['expert_features'], alpha)
    native = components['fused_logits']
    outputs = dict(components, native_logits=native, cautious_logits=cautious, cautious_alpha=alpha)
    nan = torch.full((len(pixels),), float('nan'), device=pixels.device)
    policy = {'logits': native, 'probabilities': native.sigmoid(),
              'action': torch.zeros(len(pixels), dtype=torch.long, device=pixels.device),
              'automated': torch.ones(len(pixels), dtype=torch.bool, device=pixels.device),
              'attack_probability': nan, 'native_risk': nan,
              'cautious_risk': nan, 'selected_risk': nan}
    return components, outputs, policy, 3 * len(pixels)


def _transfer_model(config, dataset, variant, adapter, info, checkpoint_hash,
                    target, seed, device, smoke, evaluation_ids):
    """Acquire a reserved, disjoint bank once and cache pixels as float32."""
    evaluation = config['evaluation']
    rows, bundle = get_rows(config, dataset, 'acquisition')
    requested = min(4, int(evaluation['acquisition_n'])) if smoke else int(evaluation['acquisition_n'])
    if len(rows) < requested:
        raise ValueError('The reserved acquisition split is smaller than acquisition_n')
    rows = rows[:requested]
    ds = PixelDataset(rows, info['image_size'], dataset, bundle)
    if set(ds.image_ids) & set(evaluation_ids):
        raise ValueError('Surrogate acquisition overlaps final evaluation images')
    provenance = {'dataset': dataset, 'variant': variant, 'checkpoint_sha256': checkpoint_hash,
                  'image_ids_sha256': _fingerprint(ds.image_ids), 'n_images': requested,
                  'split_sha256': split_hash(config, dataset), 'pixel_dtype': 'float32',
                  'image_size': info['image_size'],
                  'framework_sha256': {name: sha256(activate_framework(config) / 'revision' / name)
                                       for name in ('adapters.py', 'data.py', 'surrogates.py')},
                  'interface': 'joint native hard router labels and native fused probabilities'}
    root = output_root(config) / 'surrogates'
    root.mkdir(parents=True, exist_ok=True)
    stem = f'{dataset}__{variant}__{_fingerprint(provenance)[:16]}'
    bank_path = root / (stem + '__bank.pt')
    acquired_now = 0
    with bank_path.with_suffix('.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if bank_path.exists():
            saved = torch.load(bank_path, map_location='cpu', weights_only=True)
            if saved['provenance'] != provenance:
                raise ValueError('Surrogate bank provenance mismatch')
        else:
            images = torch.stack([ds[i]['image'] for i in range(len(ds))]).float()
            data = acquire_surrogate_targets(adapter.forward_components, images,
                                             batch_size=int(evaluation['batch_size']),
                                             device=device, image_ids=ds.image_ids)
            saved = {'provenance': provenance, 'images': data.images.float(),
                     'router_labels': data.router_labels,
                     'fused_probabilities': data.fused_probabilities.float(),
                     'num_routes': data.num_routes, 'target_queries': data.target_queries,
                     'image_ids': data.image_ids}
            _save_torch(bank_path, saved)
            acquired_now = requested
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    if saved['images'].dtype != torch.float32:
        raise ValueError('Transfer acquisition pixels must remain float32 on cache reuse')
    data = AcquisitionData(saved['images'], saved['router_labels'], saved['fused_probabilities'],
                           int(saved['target_queries']), int(saved['num_routes']),
                           int(saved['target_queries']), list(saved['image_ids']))
    epochs = 1 if smoke else int(evaluation['surrogate_epochs'])
    trained_now = False
    surrogate_provenance = dict(provenance, target=target, seed=seed, epochs=epochs,
                               batch_size=int(evaluation['batch_size']), width=32, lr=1e-3)
    checkpoint = root / (stem + f'__{target}__seed-{seed}__epochs-{epochs}.pt')
    with checkpoint.with_suffix('.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if state['provenance'] != surrogate_provenance:
                raise ValueError('Surrogate checkpoint provenance mismatch')
            model = IndependentSurrogate(**state['config']).to(device).eval()
            model.load_state_dict(state['model'], strict=True)
            model.target_kind = target
            diagnostics = state['diagnostics']
        else:
            model, diagnostics = train_surrogate(data, target_kind=target, seed=seed,
                                                epochs=epochs, batch_size=int(evaluation['batch_size']),
                                                device=device)
            _save_torch(checkpoint, {'model': model.state_dict(), 'config': model.config,
                                     'diagnostics': diagnostics, 'provenance': surrogate_provenance})
            trained_now = True
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    metadata = {'acquisition_n': requested, 'shared_acquisition_queries': requested,
                'acquisition_queries_this_run': acquired_now,
                'target_queries_during_generation': 0,
                'bank_sha256': sha256(bank_path), 'surrogate_sha256': sha256(checkpoint),
                'acquisition_interface': provenance['interface'],
                'acquisition_disjoint_from_evaluation': True, 'pixel_dtype': 'float32',
                'surrogate_training_image_forwards_this_run': requested * (epochs + 1) if trained_now else 0,
                'surrogate_training_backward_batches_this_run': epochs * ((requested + int(evaluation['batch_size']) - 1) // int(evaluation['batch_size'])) if trained_now else 0,
                'surrogate_diagnostics': diagnostics}
    return model, metadata


def _attack(args, config, adapter, sentinel, calibration, x, clean_policy, surrogate, seed):
    eligible = args.target != 'policy' or bool(clean_policy['automated'][0])
    if args.attack == 'clean' or not eligible:
        return AttackResult(x.detach().clone(), 0, None, False, [],
                            'clean' if args.attack == 'clean' else 'clean_deferred',
                            {'eligible': eligible}), eligible, 0
    if args.attack == 'adaptive_pgd':
        result = adaptive_pgd(sentinel, calibration, x, epsilon=args.epsilon,
                              steps=args.pgd_steps, restarts=args.pgd_restarts, seed=seed,
                              penalties=config['evaluation'].get('adaptive_penalties', [0., 1., 5.]))
        return result, eligible, 3 * result.metadata['endpoint_forward_evaluations']
    if args.attack == 'transfer_pgd':
        result = transfer_pgd(surrogate, x, epsilon=args.epsilon, steps=args.pgd_steps,
                              restarts=args.pgd_restarts, seed=seed, target_kind=args.target)
        result.metadata['surrogate_forward_evaluations'] = 2 + args.pgd_restarts * (args.pgd_steps + 1)
        result.metadata['surrogate_backward_evaluations'] = args.pgd_restarts * args.pgd_steps
        return result, eligible, 0
    if args.target == 'policy':
        oracle = PolicyOracle(sentinel, calibration, clean_policy['logits'] >= 0, eligible,
                              decision_only=args.attack == 'hopskipjump')
        target, kind, forwards_per_query = oracle, 'router', 3
    else:
        def target(pixels):
            values = adapter.attack_outputs(pixels, args.target)
            if args.attack == 'hopskipjump':
                if args.target == 'router':
                    values = torch.nn.functional.one_hot(values.argmax(-1), values.shape[-1]).to(values.dtype)
                else:
                    values = (values >= 0).to(values.dtype) * 2 - 1
            return {'router_logits' if args.target == 'router' else 'fused_logits': values}
        kind, forwards_per_query = args.target, 1
    if args.attack == 'square':
        result = square_attack(target, x, epsilon=args.epsilon, query_budget=args.queries,
                               target_kind=kind, seed=seed, checkpoints=args.query_checkpoints,
                               schedule_queries=max(1000, args.queries))
    elif args.attack == 'hopskipjump':
        result = hopskipjump_attack(target, x, epsilon=args.epsilon, query_budget=args.queries,
                                    target_kind=kind, seed=seed, checkpoints=args.query_checkpoints,
                                    steps=64, initial_gradient_evals=100,
                                    max_gradient_evals=10000, max_initialization=1000)
    else:
        raise ValueError(args.attack)
    return result, eligible, forwards_per_query * result.queries


def evaluate(args):
    config = load_config(args.config)
    config['_smoke'] = bool(args.smoke)
    args.epsilon = float(config['epsilon'] if args.epsilon is None else args.epsilon)
    args.queries = int(config['evaluation']['query_budget'] if args.queries is None else args.queries)
    args.pgd_steps = int(config['evaluation']['pgd_steps'] if args.pgd_steps is None else args.pgd_steps)
    args.pgd_restarts = int(config['evaluation']['pgd_restarts'] if args.pgd_restarts is None else args.pgd_restarts)
    if args.smoke:
        args.queries = min(args.queries, 4)
        args.pgd_steps = min(args.pgd_steps, 2)
        args.pgd_restarts = 1
        args.limit = min(args.limit or 2, 4)
    if args.limit and not args.smoke:
        raise ValueError('--limit requires --smoke so partial cohorts cannot become final results')
    args.query_checkpoints = tuple(sorted({int(q) for q in config['evaluation']['query_checkpoints']
                                          if 0 < int(q) <= args.queries} | {args.queries}))
    if not 0 <= args.epsilon <= 1 or args.queries < 1 or min(args.pgd_steps, args.pgd_restarts) < 1:
        raise ValueError('Invalid epsilon, query budget, PGD steps, or restarts')
    if args.target == 'policy' and args.variant not in ('sentinel', 'full'):
        raise ValueError('Policy attacks require the sentinel or full deployment model')
    if args.attack == 'adaptive_pgd' and args.target != 'policy':
        raise ValueError('adaptive_pgd requires --target policy')
    if args.attack == 'transfer_pgd' and args.target == 'policy':
        raise ValueError('Policy-aware transfer is not implemented. Use policy Square, HSJ, or adaptive_pgd.')
    if args.attack == 'clean' and args.target != 'fused':
        raise ValueError('Clean evaluation uses --target fused to avoid duplicate clean runs')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Use --device cpu for bounded smoke validation.')
    rows, bundle = get_rows(config, args.dataset, 'test')
    all_test_ids = [r['image_id'] for r in rows]
    if args.limit:
        rows = rows[:args.limit]
    adapter, sentinel, info, checkpoint = _load_variant(config, args.dataset, args.variant, args.train_seed, device)
    checkpoint_hash = sha256(checkpoint)
    calibration = None
    if sentinel is not None:
        calibration = get_calibration(config, args.dataset, args.variant, args.train_seed)
    dataset = PixelDataset(rows, info['image_size'], args.dataset, bundle)
    stem = (f'{args.dataset}__{args.variant}__train-{args.train_seed}__{args.attack}__{args.target}'
            f'__eps-{args.epsilon:.8g}__seed-{args.seed}')
    root = output_root(config) / 'raw_runs'
    root.mkdir(parents=True, exist_ok=True)
    npz_path, json_path = root / (stem + '.npz'), root / (stem + '.json')
    sources = {name: sha256(Path(__file__).with_name(name)) for name in
               ('evaluate.py', 'adaptive.py', 'policy.py', 'model.py')}
    framework_sources = {name: sha256(activate_framework(config) / 'revision' / name) for name in
                         ('adapters.py', 'attacks.py', 'data.py', 'surrogates.py')}
    provenance = {'schema_version': 2, 'dataset': args.dataset, 'variant': args.variant,
                  'train_seed': args.train_seed, 'attack': args.attack, 'target': args.target,
                  'attack_seed': args.seed, 'seed': args.seed, 'epsilon': args.epsilon,
                  'query_budget': args.queries if args.attack in ('square', 'hopskipjump') else None,
                  'query_checkpoints': list(args.query_checkpoints) if args.attack in ('square', 'hopskipjump') else [],
                  'pgd_steps': args.pgd_steps, 'pgd_restarts': args.pgd_restarts,
                  'n_images': len(dataset), 'image_ids_sha256': _fingerprint(dataset.image_ids),
                  'checkpoint_sha256': checkpoint_hash, 'checkpoint_path': str(checkpoint),
                  'calibration_sha256': _fingerprint(calibration) if calibration is not None else None,
                  'config_sha256': config_hash(config), 'split_sha256': split_hash(config, args.dataset),
                  'source_sha256': sources, 'framework_source_sha256': framework_sources,
                  'smoke': bool(args.smoke)}
    if npz_path.exists() or json_path.exists():
        _verify_completed_result(npz_path, json_path, provenance, output_root(config))
        print(f'Already complete and verified: {npz_path}', flush=True)
        return npz_path
    started = time.perf_counter()
    surrogate, transfer_metadata = None, None
    if args.attack == 'transfer_pgd':
        surrogate, transfer_metadata = _transfer_model(config, args.dataset, args.variant, adapter, info,
                                                       checkpoint_hash, args.target, args.seed, device,
                                                       args.smoke, all_test_ids)
    chunks, attack_status = {}, []
    prefix_chunks = {q: {} for q in args.query_checkpoints} if args.attack in ('square', 'hopskipjump') else {}
    attack_forwards = assessment_forwards = adaptive_backwards = 0
    query_clean_references = adaptive_clean_references = surrogate_forwards = surrogate_backwards = 0
    errors = {'CC': 0.0, 'AA': 0.0}
    def append(key, value, storage):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        storage.setdefault(key, []).append(np.asarray(value))
    for index in range(len(dataset)):
        item = dataset[index]
        pixels = item['image'].unsqueeze(0).to(device, dtype=torch.float32)
        clean, clean_out, clean_policy, cost = _observe(adapter, sentinel, calibration, pixels, config['model']['cautious_mix'])
        assessment_forwards += cost
        result, eligible, cost = _attack(args, config, adapter, sentinel, calibration, pixels,
                                         clean_policy, surrogate, _image_seed(args.seed, item['image_id']))
        attack_forwards += cost
        adaptive_backwards += result.metadata.get('backward_evaluations', 0)
        query_clean_references += result.metadata.get('phase_queries', {}).get('clean_reference', 0)
        adaptive_clean_references += int(args.attack == 'adaptive_pgd' and result.metadata.get('clean_reference_included', False))
        surrogate_forwards += result.metadata.get('surrogate_forward_evaluations', 0)
        surrogate_backwards += result.metadata.get('surrogate_backward_evaluations', 0)
        final_state = {'x_adv': result.x_adv, 'queries': result.queries,
                       'first_success_query': result.first_success_query}
        states = [(None, final_state, chunks)]
        for q, storage in prefix_chunks.items():
            if q in result.snapshots:
                state = result.snapshots[q]
            elif not eligible:
                state = final_state
            else:
                raise AssertionError('Missing same-trajectory query checkpoint')
            states.append((q, state, storage))
        for prefix, state, storage in states:
            adv, adv_out, adv_policy, cost = _observe(adapter, sentinel, calibration,
                                                      state['x_adv'].to(device), config['model']['cautious_mix'])
            assessment_forwards += cost
            with torch.no_grad():
                conditions = controlled_conditions(adapter, clean, adv)
            for condition, native in (('CC', clean), ('AA', adv)):
                errors[condition] = max(errors[condition], float((conditions[condition] - native['fused_logits']).abs().max()))
                if errors[condition] > 2e-5:
                    raise AssertionError('Controlled intervention differs from native inference')
            for condition in ('CC', 'CA', 'AC', 'AA'):
                append('probs_' + condition, conditions[condition].sigmoid(), storage)
            for suffix, components, outputs, policy in (('clean', clean, clean_out, clean_policy),
                                                         ('adv', adv, adv_out, adv_policy)):
                append('alpha_' + suffix, components['alpha'], storage)
                append('probs_native_' + suffix, outputs['native_logits'].sigmoid(), storage)
                append('probs_cautious_' + suffix, outputs['cautious_logits'].sigmoid(), storage)
                append('probs_policy_' + suffix, policy['probabilities'], storage)
                for name, source in (('action', 'action'), ('automated', 'automated'),
                                     ('detector', 'attack_probability'), ('native_risk', 'native_risk'),
                                     ('cautious_risk', 'cautious_risk'), ('selected_risk', 'selected_risk')):
                    append(name + '_' + suffix, policy[source], storage)
            delta = (state['x_adv'].to(device) - pixels).detach()
            linf, l2 = float(delta.abs().max()), float(delta.flatten(1).norm(dim=1)[0])
            if linf > args.epsilon + 2e-6 or not torch.isfinite(delta).all():
                raise AssertionError('Invalid perturbation')
            if args.attack in ('square', 'hopskipjump') and state['queries'] > (prefix or args.queries):
                raise AssertionError('Attack exceeded counted endpoint requests')
            if args.target == 'router':
                success = bool((clean['alpha'].argmax(1) != adv['alpha'].argmax(1))[0])
            elif args.target == 'fused':
                success = bool(((clean['fused_logits'] >= 0) != (adv['fused_logits'] >= 0)).any())
            else:
                success = bool(eligible and adv_policy['automated'][0] and
                               ((clean_policy['logits'] >= 0) != (adv_policy['logits'] >= 0)).any())
            changed = bool(((clean_policy['logits'] >= 0) != (adv_policy['logits'] >= 0)).any())
            append('image_ids', [item['image_id']], storage)
            append('labels', item['labels'][None].to(torch.int8), storage)
            first = state['first_success_query']
            for name, value in {'linf': linf, 'l2': l2, 'queries': state['queries'],
                                'first_success_query': -1 if first is None else first,
                                'attack_success': success, 'eligible': eligible,
                                'policy_prediction_changed': changed, 'adversarial_state': linf > 1e-7}.items():
                append(name, [value], storage)
        attack_status.append(result.status)
        if (index + 1) % 10 == 0 or index + 1 == len(dataset):
            print(f'{args.dataset}/{args.variant}/{args.attack}/{args.target}: {index + 1}/{len(dataset)}', flush=True)
    arrays = {key: np.concatenate(values, axis=0) for key, values in chunks.items()}
    for key, values in arrays.items():
        if key.startswith(('probs_', 'alpha_')):
            if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
                raise AssertionError(f'Invalid probabilities: {key}')
        if sentinel is not None and key.startswith(('detector_', 'native_risk_', 'cautious_risk_', 'selected_risk_')):
            if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
                raise AssertionError(f'Invalid calibrated scores: {key}')
    if np.any(arrays['first_success_query'] > arrays['queries']):
        raise AssertionError('First-success query exceeds total queries')
    for suffix in ('clean', 'adv'):
        if not np.array_equal(arrays['automated_' + suffix], np.isin(arrays['action_' + suffix], [0, 1])):
            raise AssertionError('Policy action and automatic-release masks disagree')
    if len(np.unique(arrays['image_ids'])) != len(dataset):
        raise AssertionError('Duplicate evaluated image IDs')
    _save_npz(npz_path, arrays)
    metadata = dict(provenance, provenance=provenance, npz_sha256=sha256(npz_path),
                    completed=True, elapsed_seconds=time.perf_counter() - started,
                    python=platform.python_version(), torch=str(torch.__version__), device=str(device),
                    class_names=info['class_names'], source_framework='controlled adversarial evaluation',
                    clean_reference='own clean deployed predictions' if args.target == 'policy' else 'own clean native predictions',
                    controlled_intervention_max_abs_error=errors, transfer=transfer_metadata,
                    attack_status_counts={key: attack_status.count(key) for key in sorted(set(attack_status))},
                    endpoint_queries_total=int(arrays['queries'].sum()),
                    endpoint_clean_reference_queries=query_clean_references,
                    base_forward_calls_attack=attack_forwards,
                    base_forward_calls_assessment=assessment_forwards,
                    base_forward_calls_acquisition=0 if transfer_metadata is None else transfer_metadata['acquisition_queries_this_run'],
                    base_forward_count_definition='Encoder evaluations per image, including transformed views and attack clean-reference calls. Controlled fusions reuse cached features.',
                    adaptive_clean_reference_endpoints=adaptive_clean_references,
                    surrogate_forward_calls_generation=surrogate_forwards,
                    surrogate_backward_calls_generation=surrogate_backwards,
                    backward_evaluations=adaptive_backwards, ground_truth_used_in_attack=False,
                    query_count_definition='one image evaluated by the requested endpoint',
                    deferred_outputs='Candidate probabilities are retained for analysis; review/reject release no prediction.')
    if args.target == 'policy':
        metadata['attack_interface'] = ('white-box differentiable model and policy' if args.attack == 'adaptive_pgd' else
                                       'binary released-prediction change only' if args.attack == 'hopskipjump' else
                                       'joint native/cautious logits and calibrated detector/risk scores')
        metadata['attack_success_definition'] = 'automatically released prediction differs from clean deployed pseudolabel'
        if args.attack == 'adaptive_pgd':
            metadata['adaptive_objective'] = 'BCE(selected logits, clean deployed pseudolabel) + joint change/release margin - penalty * relu(-release margin)'
            metadata['adaptive_penalties'] = config['evaluation'].get('adaptive_penalties', [0., 1., 5.])
            metadata['adaptive_penalty_schedule'] = 'cycled across restarts without additional restarts'
    else:
        metadata['attack_interface'] = ('independent surrogate with reserved acquisition queries' if args.attack == 'transfer_pgd' else
                                       'native hard decisions' if args.attack == 'hopskipjump' else 'native logits')
        metadata['attack_success_definition'] = 'native dominant route change' if args.target == 'router' else 'native multilabel prediction change'
    if 'policy_costs' in config:
        metadata['policy_costs'] = config['policy_costs']
    prefix_artifacts = []
    for q, storage in prefix_chunks.items():
        prefix_arrays = {key: np.concatenate(values, axis=0) for key, values in storage.items()}
        path = output_root(config) / 'query_budgets' / (stem + f'__Q-{q}.npz')
        if path.exists():
            companion = path.with_suffix('.json')
            if not companion.exists():
                raise FileExistsError(f'Incomplete query prefix requires inspection: {path}')
            previous = json.loads(companion.read_text())
            if previous.get('parent_provenance') != provenance or previous.get('npz_sha256') != sha256(path):
                raise FileExistsError(f'Query prefix has different provenance: {path}')
        _save_npz(path, prefix_arrays)
        prefix_meta = dict(metadata, parent_provenance=provenance,
                           requested_query_budget=q, trajectory_query_budget=args.queries,
                           query_budget=q, snapshot=True, npz_sha256=sha256(path),
                           elapsed_seconds=None,
                           endpoint_queries_total=int(prefix_arrays['queries'].sum()),
                           base_forward_calls_attack=int(prefix_arrays['queries'].sum()) * (3 if args.target == 'policy' else 1),
                           base_forward_calls_assessment=None,
                           cost_accounting='Attack cost is the shared trajectory prefix; assessment cost is recorded in the parent run.')
        atomic_json(path.with_suffix('.json'), prefix_meta)
        prefix_artifacts.append({'requested_query_budget': q,
                                 'path': str(path.relative_to(output_root(config))),
                                 'sha256': sha256(path), 'metadata_sha256': sha256(path.with_suffix('.json'))})
    metadata['query_prefix_artifacts'] = prefix_artifacts
    atomic_json(json_path, metadata)
    print(f'Wrote {npz_path}', flush=True)
    return npz_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--dataset', required=True, choices=('bdd100k', 'nuimages'))
    parser.add_argument('--variant', required=True, choices=('baseline', 'advtrain', 'sentinel', 'full'))
    parser.add_argument('--train-seed', type=int, default=42)
    parser.add_argument('--attack', required=True, choices=('clean', 'square', 'hopskipjump', 'transfer_pgd', 'adaptive_pgd'))
    parser.add_argument('--target', choices=('router', 'fused', 'policy'), default='fused')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epsilon', type=float)
    parser.add_argument('--queries', type=int)
    parser.add_argument('--pgd-steps', type=int)
    parser.add_argument('--pgd-restarts', type=int)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--device', default='cuda:0')
    evaluate(parser.parse_args())


if __name__ == '__main__':
    main()
