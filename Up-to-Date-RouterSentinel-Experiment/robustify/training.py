"""Train restricted CSA readouts, then observed-image detector and risk heads."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .integration import (atomic_json, config_hash, get_rows, load_base,
                          load_config, output_root, sha256, split_hash)
from .model import Sentinel, configure_trainable, training_targets
from .pgd import pgd_attack
from revision.data import PixelDataset


def source_hashes():
    directory = Path(__file__).resolve().parent
    return {name: sha256(directory / name) for name in ('model.py', 'pgd.py', 'training.py')}


def _atomic_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, suffix='.tmp', dir=path.parent)
    os.close(fd)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def frozen_state_hash(adapter, scope):
    """Hash every parameter and buffer outside the allowed readout update."""
    excluded = ('model.router.', 'model.fused_obj_head.') if scope == 'router_fused' else (
        ('model.router.',) if scope == 'router_only' else ())
    digest = hashlib.sha256()
    for name, value in sorted(adapter.state_dict().items()):
        if name.startswith(excluded):
            continue
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def macro_f1(labels, logits):
    labels = torch.cat(labels).bool()
    predictions = torch.cat(logits).ge(0)
    true_positive = (labels & predictions).sum(0).double()
    denominator = labels.sum(0) + predictions.sum(0)
    return float(torch.where(denominator > 0, 2 * true_positive / denominator.clamp_min(1), 0.).mean())


def robust_objective(clean, adversarial, labels, teacher_probabilities, route_weight):
    task = 0.5 * (F.binary_cross_entropy_with_logits(clean['fused_logits'], labels)
                  + F.binary_cross_entropy_with_logits(adversarial['fused_logits'], labels))
    route = 0.5 * (F.kl_div(clean['router_logits'].log_softmax(-1), teacher_probabilities,
                           reduction='batchmean')
                   + F.kl_div(adversarial['router_logits'].log_softmax(-1), teacher_probabilities,
                              reduction='batchmean'))
    return task + route_weight * route


def _loaders(config, dataset, image_size, seed):
    smoke = bool(config.get('_smoke'))
    loaders = {}
    for name in ('train', 'selection'):
        rows, bundle = get_rows(config, dataset, name)
        if smoke:
            rows = rows[:1]
        if not rows:
            raise ValueError(f'Empty {name} partition')
        ds = PixelDataset(rows, image_size, dataset, bundle)
        generator = torch.Generator().manual_seed(seed)
        loaders[name] = DataLoader(ds, batch_size=1 if smoke else int(config['training']['batch_size']),
                                   shuffle=name == 'train', generator=generator,
                                   num_workers=0 if smoke else int(config['training']['num_workers']))
    return loaders


def _progress(stage, index, batches, epoch):
    if index == 0 or (index + 1) % 25 == 0 or index + 1 == batches:
        print(json.dumps({'stage': stage, 'epoch': epoch, 'batch': index + 1,
                          'batches': batches}), flush=True)


def _select_adapter(adapter, loader, settings, epsilon, steps, seed, device, epoch):
    adapter.eval()
    labels_all = []
    predictions = {name: [] for name in ('clean', 'router', 'fused')}
    for index, batch in enumerate(loader):
        x, labels = batch['image'].to(device), batch['labels'].to(device)
        labels_all.append(labels.cpu())
        with torch.no_grad():
            predictions['clean'].append(adapter.attack_outputs(x, 'fused').cpu())
        for offset, target in enumerate(('router', 'fused')):
            adv = pgd_attack(adapter, x, labels if target == 'fused' else None,
                             target=target, epsilon=epsilon, steps=steps, seed=seed + 2*index + offset)
            with torch.no_grad():
                predictions[target].append(adapter.attack_outputs(adv, 'fused').cpu())
        _progress('readout_selection', index, len(loader), epoch)
    scores = {name + '_macro_f1': macro_f1(labels_all, values) for name, values in predictions.items()}
    scores['selection_score'] = 0.5 * scores['clean_macro_f1'] + 0.25 * (
        scores['router_macro_f1'] + scores['fused_macro_f1'])
    return scores


def _fit_readouts(adapter, loaders, config, seed, device):
    settings = config['training']
    epochs = 1 if config.get('_smoke') else int(settings['epochs'])
    steps = 1 if config.get('_smoke') else int(settings['pgd_steps'])
    parameters = configure_trainable(adapter, settings['train_scope'])
    teacher = copy.deepcopy(adapter.model.router).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(parameters, lr=float(settings['lr']), weight_decay=float(settings['weight_decay']))
    trainable_names = {name for name, parameter in adapter.named_parameters() if parameter.requires_grad}
    best_score, best_state, history = -float('inf'), None, []
    for epoch in range(epochs):
        adapter.eval()
        losses = []
        for batch_index, batch in enumerate(loaders['train']):
            x, labels = batch['image'].to(device), batch['labels'].to(device)
            target = ('router', 'fused')[(epoch * len(loaders['train']) + batch_index) % 2]
            adv = pgd_attack(adapter, x, labels if target == 'fused' else None,
                             target=target, epsilon=config['epsilon'], steps=steps,
                             seed=seed + epoch * len(loaders['train']) + batch_index)
            clean_out, adv_out = adapter.forward_components(x), adapter.forward_components(adv)
            with torch.no_grad():
                teacher_probability = teacher(clean_out['features'].detach()).softmax(-1)
            optimizer.zero_grad(set_to_none=True)
            loss = robust_objective(clean_out, adv_out, labels, teacher_probability, float(settings['route_weight']))
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite readout training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            _progress('readout_training', batch_index, len(loaders['train']), epoch + 1)
        selected = _select_adapter(adapter, loaders['selection'], settings, config['epsilon'], steps,
                                   seed + 1000000, device, epoch + 1)
        record = {'stage': 'readouts', 'epoch': epoch + 1, 'loss': float(np.mean(losses)), **selected}
        history.append(record)
        print(json.dumps(record), flush=True)
        if selected['selection_score'] > best_score:
            best_score = selected['selection_score']
            best_state = {name: value.detach().cpu().clone() for name, value in adapter.state_dict().items()
                          if name in trainable_names}
            best_epoch = epoch + 1
    if best_state is None:
        raise RuntimeError('No readout checkpoint selected')
    state = adapter.state_dict()
    state.update(best_state)
    adapter.load_state_dict(state, strict=True)
    return {'selected_epoch': best_epoch, 'selection_score': best_score, 'history': history}


def _head_epoch(model, loader, config, seed, device, optimizer=None, epoch=None):
    model.train(optimizer is not None)
    steps = 1 if config.get('_smoke') else int(config['training']['pgd_steps'])
    total, examples = 0., 0
    for batch_index, batch in enumerate(loader):
        x, labels = batch['image'].to(device), batch['labels'].to(device)
        variants = [x]
        for offset, target in enumerate(('router', 'fused')):
            variants.append(pgd_attack(model.adapter, x, target=target, epsilon=config['epsilon'],
                                       steps=steps, seed=seed + 2*batch_index + offset))
        for pixels in variants:
            with torch.set_grad_enabled(optimizer is not None):
                outputs = model(pixels)
                detection, risk = training_targets(outputs, labels, pixels, x)
                loss = (F.binary_cross_entropy_with_logits(outputs['detector_logits'], detection)
                        + F.binary_cross_entropy_with_logits(outputs['risk_logits'], risk))
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite detector/risk training loss')
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                                  1.0, error_if_nonfinite=True)
                    optimizer.step()
            total += float(loss.detach()) * len(x)
            examples += len(x)
        _progress('head_training' if optimizer is not None else 'head_selection',
                  batch_index, len(loader), epoch)
    return total / examples


def _fit_heads(model, loaders, config, seed, device):
    settings = config['training']
    epochs = 1 if config.get('_smoke') else int(settings['head_epochs'])
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=float(settings['head_lr']), weight_decay=float(settings['weight_decay']))
    best_score, best_state, history = float('inf'), None, []
    for epoch in range(epochs):
        train_loss = _head_epoch(model, loaders['train'], config, seed + 2000000 + epoch * 2 * len(loaders['train']),
                                 device, optimizer, epoch=epoch + 1)
        validation_loss = _head_epoch(model, loaders['selection'], config, seed + 3000000, device, epoch=epoch + 1)
        record = {'stage': 'detector_risk', 'epoch': epoch + 1, 'loss': train_loss,
                  'selection_bce': validation_loss}
        print(json.dumps(record), flush=True)
        history.append(record)
        if validation_loss < best_score:
            best_score, best_epoch = validation_loss, epoch + 1
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()
                          if not name.startswith('adapter.')}
    if best_state is None:
        raise RuntimeError('No detector/risk checkpoint selected')
    state = model.state_dict()
    state.update(best_state)
    model.load_state_dict(state, strict=True)
    model.eval()
    return {'selected_epoch': best_epoch, 'selection_bce': best_score, 'history': history}


def _folder(config, dataset, mode, seed):
    if mode not in ('full', 'sentinel'):
        raise ValueError('mode must be full or sentinel')
    return output_root(config) / 'models' / dataset / f'{mode}_seed{seed}'


def _validate_payload(payload, config, dataset, mode, seed, info):
    expected = {'dataset': dataset, 'mode': mode, 'training_seed': seed,
                'smoke': bool(config.get('_smoke')), 'config_sha256': config_hash(config),
                'split_sha256': split_hash(config, dataset),
                'base_checkpoint_sha256': info['checkpoint_sha256'], 'source_sha256': source_hashes()}
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f'Checkpoint provenance mismatch for {key}; use a separate output directory')
    if payload.get('status') != 'complete' or payload.get('model_config') != config['model']:
        raise ValueError('Checkpoint is incomplete or has different Sentinel settings')


def load_sentinel(config, dataset, mode, seed, device='cpu'):
    path = _folder(config, dataset, mode, seed) / 'best.pt'
    payload = torch.load(path, map_location='cpu', weights_only=True)
    adapter, info = load_base(config, dataset, device)
    _validate_payload(payload, config, dataset, mode, seed, info)
    model = Sentinel(adapter, **payload['model_config']).to(device)
    model.load_state_dict(payload['model'], strict=True)
    model.eval()
    return model, payload


def train(config, dataset, mode, seed, device='cpu'):
    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; --device cpu supports bounded smoke checks')
    settings = config['training']
    if min(int(settings[key]) for key in ('epochs', 'head_epochs', 'batch_size', 'pgd_steps')) < 1:
        raise ValueError('Epoch, batch and attack step counts must be positive')
    if settings['train_scope'] not in ('router_fused', 'router_only'):
        raise ValueError('The encoder and experts must remain frozen')
    folder = _folder(config, dataset, mode, seed)
    if (folder / 'best.pt').exists():
        model, payload = load_sentinel(config, dataset, mode, seed, device)
        print(f'Training already complete and verified {folder / "best.pt"}', flush=True)
        return model, payload
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f'Incomplete training at {folder}; preserve it and use a fresh output directory. '
                              'Optimizer-state resume is not implemented.')
    folder.mkdir(parents=True, exist_ok=True)
    state_path = folder / 'training_state.json'
    provenance = {'schema_version': 1, 'dataset': dataset, 'mode': mode, 'training_seed': int(seed),
                  'smoke': bool(config.get('_smoke')), 'config_sha256': config_hash(config),
                  'split_sha256': split_hash(config, dataset), 'source_sha256': source_hashes()}
    atomic_json(state_path, dict(provenance, status='running'))
    try:
        _seed(seed)
        adapter, info = load_base(config, dataset, device)
        provenance['base_checkpoint_sha256'] = info['checkpoint_sha256']
        loaders = _loaders(config, dataset, info['image_size'], seed)
        scope = settings['train_scope'] if mode == 'full' else 'frozen'
        frozen_before = frozen_state_hash(adapter, scope)
        if mode == 'full':
            readouts = _fit_readouts(adapter, loaders, config, seed, device)
        else:
            configure_trainable(adapter, 'frozen')
            readouts = {'status': 'skipped_original_base', 'history': []}
        if frozen_state_hash(adapter, scope) != frozen_before:
            raise AssertionError('A frozen CSA parameter or buffer changed during readout fitting')
        selected_base_hash = frozen_state_hash(adapter, 'frozen')
        model = Sentinel(adapter, **config['model']).to(device)
        heads = _fit_heads(model, loaders, config, seed, device)
        if frozen_state_hash(adapter, 'frozen') != selected_base_hash:
            raise AssertionError('A CSA parameter or buffer changed during detector/risk fitting')
        payload = dict(provenance, status='complete', model=model.state_dict(), model_config=model.model_config,
                       base_info={key: info[key] for key in ('architecture', 'image_size', 'class_names',
                                  'checkpoint_path', 'checkpoint_sha256', 'original_model_source_sha256')},
                       train_scope=scope, frozen_state_sha256=frozen_before,
                       selected_adapter_sha256=selected_base_hash, readout_selection=readouts, head_selection=heads,
                       training_images=len(loaders['train'].dataset), selection_images=len(loaders['selection'].dataset),
                       risk_target='any incorrect class in the native or cautious three-label prediction',
                       detector_target='observed nonzero perturbation relative to its paired clean training image',
                       audit_views=['3x3 reflect-padded mean blur', 'brightness multiplied by 0.9'],
                       cautious_route='(1-mix) * mean(two transformed routing distributions) + mix/3')
        _atomic_torch(folder / 'best.pt', payload)
        atomic_json(folder / 'history.json', {'readouts': readouts, 'heads': heads})
        atomic_json(state_path, dict(provenance, status='complete', checkpoint_sha256=sha256(folder / 'best.pt')))
        print(f'Wrote {folder / "best.pt"}', flush=True)
        return model, payload
    except Exception as error:
        atomic_json(state_path, dict(provenance, status='failed', error=repr(error)))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--dataset', choices=['bdd100k', 'nuimages'], required=True)
    parser.add_argument('--mode', choices=['full', 'sentinel'], default='full')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    config['_smoke'] = args.smoke
    train(config, args.dataset, args.mode, args.seed, args.device)


if __name__ == '__main__':
    main()
