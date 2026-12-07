"""Bounded policy-path validation using smoke checkpoints only."""
from __future__ import annotations

import argparse
import json

import torch

from robustify.adaptive import PolicyOracle, adaptive_pgd
from robustify.integration import (
    atomic_json, dataset_paths, get_rows, load_config, output_root,
)
from robustify.policy import apply_policy, get_calibration
from robustify.predict import prediction_records
from robustify.training import load_sentinel
from revision.attacks import hopskipjump_attack, square_attack
from revision.data import PixelDataset, class_names_for


def check_predictions(outputs, calibration, names):
    records = prediction_records(outputs, calibration, names)
    json.dumps(records, allow_nan=False)
    for record in records:
        released = record['automatic_release']
        assert (record['probabilities'] is not None) == released
        assert (record['predictions'] is not None) == released
        assert released == (record['action'] in ('accept', 'cautious_route'))
    return records


def check_pixels(result, clean, epsilon):
    pixels = result.x_adv
    assert torch.isfinite(pixels).all()
    assert float(pixels.min()) >= 0 and float(pixels.max()) <= 1
    distance = float((pixels - clean).abs().max())
    assert distance <= epsilon + 2e-6
    return distance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--dataset', choices=('both', 'bdd100k', 'nuimages'), default='both')
    args = parser.parse_args()
    config = load_config(args.config)
    config['_smoke'] = True
    epsilon = config['epsilon']
    summary = {'smoke_only': True, 'device': args.device, 'epsilon': epsilon,
               'purpose': 'Execution validation, not an estimate of defense effectiveness',
               'query_budget': 4, 'adaptive_steps': 2, 'adaptive_restarts': 1,
               'datasets': {}}
    datasets = ('bdd100k', 'nuimages') if args.dataset == 'both' else (args.dataset,)
    for name in datasets:
        model, _ = load_sentinel(config, name, 'full', 42, args.device)
        model.eval()
        calibration = get_calibration(config, name, 'full', 42)
        base = json.loads((dataset_paths(config, name)['run_dir'] / 'config.json').read_text())
        image_size = int(base.get('image_size', 224))
        names = class_names_for(name)
        rows, bundle = get_rows(config, name, 'test')
        test_image = PixelDataset(rows[:1], image_size, name, bundle)[0]['image']
        with torch.no_grad():
            test_records = check_predictions(model(test_image.unsqueeze(0).to(args.device)),
                                             calibration, names)
        rows, bundle = get_rows(config, name, 'policy_calibration')
        pixels = PixelDataset(rows[:1], image_size, name, bundle)[0]['image'].unsqueeze(0).to(args.device)
        with torch.no_grad():
            outputs = model(pixels)
            clean_policy = apply_policy(outputs, calibration)
            calibrated_records = check_predictions(outputs, calibration, names)
        diagnostic_calibration = dict(calibration)
        modified_thresholds = not bool(clean_policy['automated'][0])
        if modified_thresholds:
            # An untrained smoke head can defer every image. A diagnostic copy
            # then exercises the eligible branch without changing saved policy.
            diagnostic_calibration.update(risk_threshold=1., detector_threshold=1., reject_threshold=1.)
        clean_policy = apply_policy(outputs, diagnostic_calibration)
        assert bool(clean_policy['automated'][0])
        reference = clean_policy['logits'].ge(0)
        checks = {}
        for attack_name, attack in (('square', square_attack), ('hopskipjump', hopskipjump_attack)):
            oracle = PolicyOracle(model, diagnostic_calibration, reference,
                                  decision_only=attack_name == 'hopskipjump')
            result = attack(oracle, pixels, epsilon=epsilon, query_budget=4,
                            target_kind='router', seed=42, checkpoints=(4,))
            assert 0 < result.queries <= 4
            assert result.queries == oracle.endpoint_calls
            checks[attack_name] = {'queries': result.queries, 'linf': check_pixels(result, pixels, epsilon),
                                   'status': result.status}
        result = adaptive_pgd(model, diagnostic_calibration, pixels, epsilon=epsilon,
                              steps=2, restarts=1, seed=42)
        assert result.metadata['eligible']
        assert result.metadata['backward_evaluations'] == 2
        assert result.metadata['endpoint_forward_evaluations'] == 4
        checks['adaptive_pgd'] = {'linf': check_pixels(result, pixels, epsilon),
                                  'status': result.status, 'metadata': result.metadata}
        summary['datasets'][name] = {
            'image_id': rows[0]['image_id'],
            'partition': 'policy_calibration',
            'diagnostic_threshold_override': modified_thresholds,
            'persisted_calibration_changed': False,
            'calibrated_image_predictions': calibrated_records,
            'first_test_image_predictions': test_records,
            'attacks': checks,
        }
        print(f'{name} policy query, gradient, perturbation, and output checks passed', flush=True)
        del model, outputs, result
        if str(args.device).startswith('cuda'):
            torch.cuda.empty_cache()
    path = output_root(config) / 'policy_path_validation.json'
    atomic_json(path, summary)
    print(f'Wrote {path}')


if __name__ == '__main__':
    main()
