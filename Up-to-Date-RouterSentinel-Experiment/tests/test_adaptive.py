import json

import pytest
import torch
from torch import nn

from robustify.adaptive import PolicyOracle, adaptive_pgd, policy_margin, released_change
from robustify.policy import apply_policy
from robustify.evaluate import _observe, _verify_completed_result
from robustify.integration import sha256
from robustify.model import Sentinel
from revision.attacks import hopskipjump_attack, square_attack


CALIBRATION = {'temperatures': {'detector': 1., 'native': 1., 'cautious': 1.},
               'risk_threshold': .5, 'detector_threshold': .5, 'reject_threshold': .9}


class ToyDeployment(nn.Module):
    def __init__(self, defend=False, defer_all=False):
        super().__init__()
        self.defend, self.defer_all = defend, defer_all

    def forward(self, x):
        value = x.flatten(1).mean(1)
        logits = (12 * (value - .5))[:, None].expand(-1, 3)
        risk = 100 * (value - .45) if self.defend else value * 0 - 8
        if self.defer_all:
            risk = value * 0 + 8
        return {'native_logits': logits, 'cautious_logits': logits,
                'detector_logits': value * 0 - 8,
                'risk_logits': torch.stack([risk, risk], dim=1)}


class ToyAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.backbone = nn.Identity()
        self.model.backbone.out_dim = 3

    def attack_outputs(self, pixels, target):
        value = pixels.mean((1, 2, 3))
        return torch.stack([value * 8, -value * 8, value * 0], dim=1)

    def fuse(self, features, alpha):
        return (features * alpha[:, :, None]).sum(1)

    def forward_components(self, pixels):
        features = pixels.mean((2, 3))
        experts = torch.stack([features, -features, features * 2], dim=1)
        alpha = self.attack_outputs(pixels, 'router').softmax(-1)
        return {'features': features, 'expert_features': experts,
                'expert_logits': experts, 'alpha': alpha,
                'fused_logits': self.fuse(experts, alpha)}


def test_baseline_cautious_route_matches_sentinel_and_cost():
    adapter = ToyAdapter()
    sentinel = Sentinel(adapter, hidden=4, cautious_mix=.5)
    pixels = torch.rand((2, 3, 4, 4), generator=torch.Generator().manual_seed(2))
    components, baseline, _, cost = _observe(adapter, None, None, pixels, .5)
    deployment = sentinel(pixels)
    assert cost == 6
    assert torch.equal(baseline['cautious_alpha'], deployment['cautious_alpha'])
    assert torch.equal(baseline['cautious_logits'], deployment['cautious_logits'])
    assert not torch.allclose(baseline['cautious_alpha'], .5 * components['alpha'] + .5 / 3)


def test_deferred_prediction_change_is_not_attack_success():
    model = ToyDeployment(defend=True)
    reference = torch.zeros((1, 3), dtype=torch.bool)
    changed_but_deferred = torch.full((1, 3, 4, 4), .6)
    oracle = PolicyOracle(model, CALIBRATION, reference)
    result = oracle(changed_but_deferred)
    assert result['router_logits'].argmax(1).item() == 0
    assert oracle.endpoint_calls == 1
    policy = apply_policy(model(changed_but_deferred), CALIBRATION)
    assert policy['action'].item() == 2
    assert not released_change(policy, reference).item()


def test_cautious_branch_and_exact_threshold_tie_are_used():
    outputs = {'native_logits': torch.full((1, 3), -2.),
               'cautious_logits': torch.zeros((1, 3)),
               'detector_logits': torch.tensor([8.]),
               'risk_logits': torch.tensor([[8., 0.]])}
    reference = torch.zeros((1, 3), dtype=torch.bool)
    margin, success, policy = policy_margin(outputs, CALIBRATION, reference)
    assert policy['action'].item() == 1
    assert success.item()
    assert margin.item() > 0


def test_whitebox_search_returns_feasible_actual_released_change():
    x = torch.full((1, 3, 4, 4), .4)
    result = adaptive_pgd(ToyDeployment(), CALIBRATION, x, epsilon=.2,
                          steps=6, restarts=2, seed=3)
    assert result.success
    assert result.queries == 0  # Gradient access is separately accounted.
    assert result.metadata['backward_evaluations'] == 12
    assert result.metadata['endpoint_forward_evaluations'] == 15
    assert [entry['penalty'] for entry in result.trace] == [0., 1.]
    assert float((result.x_adv - x).abs().max()) <= .2 + 1e-6
    policy = apply_policy(ToyDeployment()(result.x_adv), CALIBRATION)
    assert policy['automated'].item()
    assert (policy['logits'] >= 0).any()


def test_clean_deferred_reference_is_ineligible():
    x = torch.full((1, 3, 4, 4), .4)
    result = adaptive_pgd(ToyDeployment(defer_all=True), CALIBRATION, x,
                          steps=2, restarts=1)
    assert result.status == 'clean_deferred'
    assert not result.success
    assert result.metadata['backward_evaluations'] == 0
    assert torch.equal(result.x_adv, x)


def test_blackbox_policy_oracles_keep_query_and_norm_bounds():
    x = torch.full((1, 3, 4, 4), .4)
    reference = torch.zeros((1, 3), dtype=torch.bool)
    for attack in (square_attack, hopskipjump_attack):
        oracle = PolicyOracle(ToyDeployment(), CALIBRATION, reference,
                              decision_only=attack is hopskipjump_attack)
        result = attack(oracle, x, epsilon=.2, query_budget=8,
                        target_kind='router', seed=8, checkpoints=(8,))
        assert result.queries == oracle.endpoint_calls <= 8
        assert float((result.x_adv - x).abs().max()) <= .2 + 1e-6
        policy = apply_policy(ToyDeployment()(result.x_adv), CALIBRATION)
        assert bool(result.success) == bool(released_change(policy, reference).item())


def test_decision_interface_exposes_only_binary_responses():
    oracle = PolicyOracle(ToyDeployment(), CALIBRATION, torch.zeros((1, 3), dtype=torch.bool),
                          decision_only=True)
    pixels = torch.stack([torch.full((3, 4, 4), value) for value in (.2, .4, .6, .8)])
    logits = oracle(pixels)['router_logits']
    assert torch.equal(logits, torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 1.]]))
    assert oracle.endpoint_calls == 4


def test_adaptive_penalties_cycle_without_extra_forward_calls():
    result = adaptive_pgd(ToyDeployment(), CALIBRATION, torch.full((1, 3, 4, 4), .4),
                          epsilon=.2, steps=2, restarts=4, penalties=(0., 1., 5.))
    assert [entry['penalty'] for entry in result.trace] == [0., 1., 5., 0.]
    assert result.metadata['endpoint_forward_evaluations'] == 13
    assert result.metadata['backward_evaluations'] == 8


def test_resume_requires_intact_query_prefix_inventory(tmp_path):
    parent_npz, parent_json = tmp_path / 'run.npz', tmp_path / 'run.json'
    prefix_npz, prefix_json = tmp_path / 'prefix.npz', tmp_path / 'prefix.json'
    provenance = {'query_checkpoints': [4]}
    parent_npz.write_bytes(b'parent arrays')
    prefix_npz.write_bytes(b'prefix arrays')
    prefix_json.write_text(json.dumps({'parent_provenance': provenance,
                                      'requested_query_budget': 4, 'npz_sha256': sha256(prefix_npz)}))
    snapshot = {'requested_query_budget': 4, 'path': prefix_npz.name,
                'sha256': sha256(prefix_npz), 'metadata_sha256': sha256(prefix_json)}
    metadata = {'completed': True, 'provenance': provenance, 'npz_sha256': sha256(parent_npz),
                'query_prefix_artifacts': [snapshot]}
    parent_json.write_text(json.dumps(metadata))
    _verify_completed_result(parent_npz, parent_json, provenance, tmp_path)
    prefix_json.write_text('{}')
    with pytest.raises(FileExistsError, match='corrupted query prefix'):
        _verify_completed_result(parent_npz, parent_json, provenance, tmp_path)
    metadata['query_prefix_artifacts'] = []
    parent_json.write_text(json.dumps(metadata))
    with pytest.raises(FileExistsError, match='inventory is incomplete'):
        _verify_completed_result(parent_npz, parent_json, provenance, tmp_path)
