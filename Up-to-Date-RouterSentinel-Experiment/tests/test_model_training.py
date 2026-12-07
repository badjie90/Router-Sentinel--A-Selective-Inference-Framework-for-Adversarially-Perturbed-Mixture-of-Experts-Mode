"""Behavioral checks of frozen-model updates, input gradients, and risk labels."""
import copy

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from robustify.model import Sentinel, audit_views, configure_trainable, training_targets
from robustify.pgd import pgd_attack
from robustify.training import frozen_state_hash, robust_objective
from revision.adapters import CSAAdapter


class ToyBackbone(nn.Module):
    out_dim = 4

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, self.out_dim, 1)
        self.drop = nn.Dropout(0.3)

    def forward(self, x):
        return self.drop(self.conv(x).mean((-2, -1)))


class ToyCSA(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = ToyBackbone()
        for name in ('weather_expert', 'scene_expert', 'time_expert'):
            setattr(self, name, nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.2)))
        for name in ('obj_head_weather', 'obj_head_scene', 'obj_head_time', 'fused_obj_head'):
            setattr(self, name, nn.Linear(4, 3))
        self.router = nn.Sequential(nn.Linear(4, 3), nn.Dropout(0.5))


def toy_adapter():
    torch.manual_seed(12)
    return CSAAdapter(ToyCSA()).eval()


@pytest.mark.parametrize('scope', ['router_only', 'router_fused'])
def test_restricted_training_changes_only_allowed_parameters(scope):
    adapter = toy_adapter()
    params = configure_trainable(adapter, scope)
    old = {name: value.clone() for name, value in adapter.state_dict().items()}
    frozen_before = frozen_state_hash(adapter, scope)
    optimizer = torch.optim.SGD(params, lr=0.3)
    x = torch.rand(2, 3, 5, 5)
    clean = adapter(x)
    with torch.no_grad():
        teacher = clean['alpha'].clone()
    adv = pgd_attack(adapter, x, target='fused', epsilon=.1, steps=2)
    loss = robust_objective(clean, adapter(adv), torch.zeros(2, 3), teacher, .25)
    loss.backward()
    optimizer.step()
    assert frozen_state_hash(adapter, scope) == frozen_before
    changed = [name for name, value in adapter.state_dict().items() if not torch.equal(value, old[name])]
    assert any(name.startswith('model.router.') for name in changed)
    if scope == 'router_fused':
        assert any(name.startswith('model.fused_obj_head.') for name in changed)
    assert not adapter.training
    assert not adapter.model.weather_expert.training


@pytest.mark.parametrize('target', ['router', 'fused'])
def test_pgd_through_frozen_parameters_is_feasible_and_preserves_mode(target):
    adapter = toy_adapter().requires_grad_(False)
    adapter.train()
    x = torch.full((2, 3, 5, 5), .45)
    modes = {name: module.training for name, module in adapter.named_modules()}
    result = pgd_attack(adapter, x, target=target, epsilon=.08, steps=3, seed=9)
    assert modes == {name: module.training for name, module in adapter.named_modules()}
    assert not result.requires_grad
    assert torch.isfinite(result).all()
    assert float((result - x).abs().max()) <= .08 + 1e-6
    assert not torch.equal(result, x)
    assert all(parameter.grad is None for parameter in adapter.parameters())
    repeat = pgd_attack(adapter, x, target=target, epsilon=.08, steps=3, seed=9)
    assert torch.equal(result, repeat)


def test_cautious_route_reuses_current_experts_and_exact_audit_views():
    model = Sentinel(toy_adapter(), hidden=8, cautious_mix=.5).train()
    pixels = torch.rand(2, 3, 5, 5, requires_grad=True)
    output = model(pixels)
    components = output['components']
    transformed = torch.stack([model.adapter.attack_outputs(view, 'router').softmax(-1)
                               for view in audit_views(pixels)], 1)
    alpha = .5 * transformed.mean(1) + .5/3
    expected = model.adapter.fuse(components['expert_features'], alpha)
    assert torch.allclose(output['cautious_alpha'], alpha)
    assert torch.allclose(output['cautious_logits'], expected)
    assert not torch.allclose(output['cautious_logits'], output['native_logits'])
    assert output['detector_logits'].shape == (2,)
    assert output['risk_logits'].shape == (2, 2)
    assert not model.adapter.training
    assert all(not p.requires_grad for p in model.adapter.parameters())
    assert torch.equal(model(pixels)['risk_logits'], output['risk_logits'])
    gradient = torch.autograd.grad(output['risk_logits'].sum() + output['detector_logits'].sum(), pixels)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_prediction_error_is_distinct_from_adversarial_presence():
    clean = torch.zeros(2, 3, 4, 4)
    pixels = clean.clone()
    pixels[1] += .02
    labels = torch.zeros(2, 3)
    outputs = {'native_logits': torch.tensor([[1., -1., -1.], [-1., -1., -1.]]),
               'cautious_logits': torch.tensor([[-1., -1., -1.], [1., -1., -1.]])}
    detection, risk = training_targets(outputs, labels, pixels, clean)
    assert detection.tolist() == [0., 1.]
    assert risk.tolist() == [[1., 0.], [0., 1.]]


class ToyImages(Dataset):
    def __len__(self):
        return 1

    def __getitem__(self, index):
        return {'image': torch.full((3, 5, 5), .4), 'labels': torch.tensor([0., 1., 0.])}


@pytest.mark.parametrize('mode', ['full', 'sentinel'])
def test_completed_checkpoint_roundtrip_and_idempotent_rerun(tmp_path, monkeypatch, mode):
    from robustify import training
    base = toy_adapter()
    base_state = {name: value.clone() for name, value in base.state_dict().items()}
    info = {'checkpoint_sha256': 'a' * 64, 'image_size': 5,
            'architecture': 'csa_gmoe', 'class_names': ['one', 'two', 'three'],
            'checkpoint_path': 'unit-test-base.pt', 'original_model_source_sha256': 'b' * 64}
    monkeypatch.setattr(training, 'load_base', lambda *args: (copy.deepcopy(base), dict(info)))
    monkeypatch.setattr(training, 'split_hash', lambda *args: 'c' * 64)
    monkeypatch.setattr(training, '_loaders', lambda *args: {
        'train': DataLoader(ToyImages(), batch_size=1),
        'selection': DataLoader(ToyImages(), batch_size=1)})
    config = {'output_dir': str(tmp_path), '_smoke': True, 'epsilon': .08,
              'model': {'hidden': 8, 'cautious_mix': .5},
              'training': {'train_scope': 'router_fused', 'epochs': 1, 'head_epochs': 1,
                           'batch_size': 1, 'num_workers': 0, 'pgd_steps': 1, 'lr': .01,
                           'head_lr': .01, 'weight_decay': 0., 'route_weight': .25}}
    model, payload = training.train(config, 'bdd100k', mode, 42)
    assert payload['status'] == 'complete' and payload['smoke']
    assert payload['training_images'] == payload['selection_images'] == 1
    for name, value in model.adapter.state_dict().items():
        if mode == 'sentinel' or not name.startswith(('model.router.', 'model.fused_obj_head.')):
            assert torch.equal(value, base_state[name])
    loaded, _ = training.load_sentinel(config, 'bdd100k', mode, 42)
    pixels = torch.full((1, 3, 5, 5), .4)
    assert torch.equal(loaded(pixels)['risk_logits'], model(pixels)['risk_logits'])
    checkpoint = tmp_path / 'smoke/models/bdd100k' / f'{mode}_seed42/best.pt'
    timestamp = checkpoint.stat().st_mtime_ns
    training.train(config, 'bdd100k', mode, 42)
    assert checkpoint.stat().st_mtime_ns == timestamp
    changed = copy.deepcopy(config)
    changed['epsilon'] = .09
    with pytest.raises(ValueError, match='provenance mismatch'):
        training.load_sentinel(changed, 'bdd100k', mode, 42)


def test_partial_training_refuses_fake_resume(tmp_path):
    from robustify.training import train
    folder = tmp_path / 'models/bdd100k/full_seed42'
    folder.mkdir(parents=True)
    (folder / 'training_state.json').write_text('{"status":"failed"}')
    config = {'output_dir': str(tmp_path), 'training': {'train_scope': 'router_only',
              'epochs': 1, 'head_epochs': 1, 'batch_size': 1, 'pgd_steps': 1}}
    with pytest.raises(FileExistsError, match='Optimizer-state resume is not implemented'):
        train(config, 'bdd100k', 'full', 42)
