"""Risk-aware actions based only on the currently observed image."""
from __future__ import annotations
import json
from pathlib import Path
import torch
from .integration import config_hash, output_root, sha256, split_hash

ACTION_NAMES = ('accept', 'cautious_route', 'review', 'reject')


def calibrated_scores(outputs, calibration):
    temperatures = calibration['temperatures']
    detector = torch.sigmoid(outputs['detector_logits'] / temperatures['detector'])
    risk = outputs['risk_logits']
    native = torch.sigmoid(risk[:, 0] / temperatures['native'])
    cautious = torch.sigmoid(risk[:, 1] / temperatures['cautious'])
    return detector, native, cautious


def apply_policy(outputs, calibration):
    detector, native, cautious = calibrated_scores(outputs, calibration)
    accept = (native <= calibration['risk_threshold']) & (detector <= calibration['detector_threshold'])
    reroute = (~accept) & (cautious <= calibration['risk_threshold'])
    automated = accept | reroute
    reject = (~automated) & (detector >= calibration['reject_threshold'])
    action = torch.full_like(native, 2, dtype=torch.long)
    action = torch.where(accept, 0, action)
    action = torch.where(reroute, 1, action)
    action = torch.where(reject, 3, action)
    logits = torch.where(reroute[:, None], outputs['cautious_logits'], outputs['native_logits'])
    probabilities = logits.sigmoid()
    return {'logits': logits, 'probabilities': probabilities,
            'released_probabilities': torch.where(automated[:, None], probabilities, torch.nan),
            'action': action, 'automated': automated, 'attack_probability': detector,
            'native_risk': native, 'cautious_risk': cautious,
            'selected_risk': torch.where(reroute, cautious, native)}


def policy_release_margin(outputs, calibration):
    detector, native, cautious = calibrated_scores(outputs, calibration)
    accept_margin = torch.minimum(calibration['risk_threshold']-native,
                                  calibration['detector_threshold']-detector)
    cautious_margin = calibration['risk_threshold']-cautious
    return torch.maximum(accept_margin, cautious_margin)


def get_calibration(config, dataset, mode, seed):
    path = output_root(config) / 'models' / dataset / f'{mode}_seed{seed}' / 'calibration.json'
    value = json.loads(path.read_text())
    checkpoint = path.parent / 'best.pt'
    if value['checkpoint_sha256'] != sha256(checkpoint):
        raise ValueError('Calibration belongs to a different checkpoint')
    if value['split_sha256'] != split_hash(config, dataset):
        raise ValueError('Calibration belongs to different data partitions')
    if value['config_sha256'] != config_hash(config):
        raise ValueError('Calibration belongs to a different configuration')
    if bool(value.get('smoke', False)) != bool(config.get('_smoke', False)):
        raise ValueError('Cannot mix smoke and final calibrations')
    return value
