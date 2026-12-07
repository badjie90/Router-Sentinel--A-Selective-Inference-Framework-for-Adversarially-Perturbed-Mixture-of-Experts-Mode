"""Observed-image attack detection and prediction-error estimation.

The two risk outputs estimate an incorrect three-label prediction under the
native and cautious routes. They are distinct from adversarial-state detection.
No clean counterpart, attack identity, or label is an inference-time input.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def audit_views(pixels):
    """Return differentiable 3x3 mean-blur and 0.9-brightness audit views."""
    if pixels.ndim != 4 or pixels.shape[1] != 3 or min(pixels.shape[-2:]) < 2:
        raise ValueError('Expected RGB images [B,3,H,W] with H,W >= 2')
    blurred = F.avg_pool2d(F.pad(pixels, (1, 1, 1, 1), mode='reflect'), 3, stride=1)
    dimmed = (pixels * 0.9).clamp(0, 1)
    return blurred, dimmed


def training_targets(outputs, labels, pixels, clean_pixels):
    """Actual nonzero perturbation and actual native/cautious label errors."""
    if labels.shape != outputs['native_logits'].shape:
        raise ValueError('Labels must match the native three-label prediction')
    detection = (pixels - clean_pixels).flatten(1).abs().amax(1).gt(1e-7)
    native = outputs['native_logits'].ge(0).ne(labels.bool()).any(-1)
    cautious = outputs['cautious_logits'].ge(0).ne(labels.bool()).any(-1)
    return detection.float(), torch.stack([native, cautious], dim=1).float()


def configure_trainable(adapter, scope='router_fused'):
    """Freeze every base parameter except the explicitly selected readout(s)."""
    if scope not in ('router_fused', 'router_only', 'frozen'):
        raise ValueError('Scope must be router_fused, router_only, or frozen')
    adapter.requires_grad_(False)
    if scope != 'frozen':
        adapter.model.router.requires_grad_(True)
    if scope == 'router_fused':
        adapter.model.fused_obj_head.requires_grad_(True)
    # Frozen experts have dropout, so weight freezing alone is insufficient.
    adapter.eval()
    return [parameter for parameter in adapter.parameters() if parameter.requires_grad]


class Sentinel(nn.Module):
    """Freeze CSA-GMoE and fit separate attack and prediction-error heads."""
    statistics_dim = 27

    def __init__(self, adapter, hidden=128, cautious_mix=0.5):
        super().__init__()
        if hidden < 1 or not 0 <= cautious_mix <= 1:
            raise ValueError('Invalid head width or cautious routing mixture')
        self.adapter = adapter
        configure_trainable(adapter, 'frozen')
        self.cautious_mix = float(cautious_mix)
        feature_dim = int(adapter.model.backbone.out_dim)
        self.model_config = {'hidden': int(hidden), 'cautious_mix': float(cautious_mix)}
        self.feature_norm = nn.LayerNorm(feature_dim, elementwise_affine=False)
        self.detector = nn.Sequential(nn.Linear(feature_dim + self.statistics_dim, hidden),
                                      nn.GELU(), nn.Linear(hidden, 1))
        self.risk = nn.Sequential(nn.Linear(feature_dim + self.statistics_dim, hidden),
                                  nn.GELU(), nn.Linear(hidden, 2))

    def train(self, mode=True):
        super().train(mode)
        self.adapter.eval()
        return self

    def forward(self, pixels):
        components = self.adapter.forward_components(pixels)
        alpha = components['alpha']
        if alpha.shape[1] != 3:
            raise ValueError('Sentinel requires the three-expert CSA-GMoE')
        transformed = torch.stack([
            self.adapter.attack_outputs(view, 'router').softmax(-1)
            for view in audit_views(pixels)
        ], dim=1)
        cautious_alpha = (1 - self.cautious_mix) * transformed.mean(1) + self.cautious_mix / 3
        native_logits = components['fused_logits']
        cautious_logits = self.adapter.fuse(components['expert_features'], cautious_alpha)
        native, cautious = native_logits.sigmoid(), cautious_logits.sigmoid()
        spread = components['expert_logits'].sigmoid().std(dim=1, unbiased=False)
        entropy = -(alpha * alpha.clamp_min(1e-12).log()).sum(-1, keepdim=True)
        route_change = (transformed - alpha[:, None]).abs().sum(-1)
        statistics = torch.cat([alpha, transformed.flatten(1), cautious_alpha,
                                native, cautious, spread, entropy, route_change,
                                (native - cautious).abs()], dim=1)
        inputs = torch.cat([self.feature_norm(components['features']), statistics], dim=1)
        return {'components': components, 'native_logits': native_logits,
                'cautious_logits': cautious_logits, 'cautious_alpha': cautious_alpha,
                'detector_logits': self.detector(inputs).squeeze(-1),
                'risk_logits': self.risk(inputs)}
