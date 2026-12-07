"""Pixel-space PGD with input gradients through frozen CSA-GMoE weights."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def pgd_attack(adapter, x, labels=None, target='fused', epsilon=8/255,
               steps=7, step_size=None, seed=0):
    """Maximize router CE or fused BCE with deterministic random initialization.

    Supplied labels are used only for supervised training. Without labels, the
    reference is the clean prediction, including during held-out calibration.
    The returned candidate has loss at least that of the unperturbed input.
    Parameter gradients and the caller's module modes remain unchanged.
    """
    if target not in ('router', 'fused'):
        raise ValueError('target must be router or fused')
    if x.ndim != 4 or x.shape[1] != 3 or not x.is_floating_point():
        raise ValueError('Expected floating-point RGB images [B,3,H,W]')
    if not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError('Pixels must be finite and lie in [0,1]')
    if not math.isfinite(epsilon) or not 0 <= epsilon <= 1 or steps < 1:
        raise ValueError('Invalid perturbation budget or PGD step count')
    step_size = epsilon / 4 if step_size is None else float(step_size)
    if not math.isfinite(step_size) or step_size < 0:
        raise ValueError('Step size must be finite and nonnegative')
    modes = [(module, module.training) for module in adapter.modules()]
    adapter.eval()
    original = x.detach()
    try:
        with torch.no_grad():
            clean_logits = adapter.attack_outputs(original, target)
            if labels is None:
                reference = clean_logits.argmax(-1) if target == 'router' else clean_logits.ge(0).float()
            else:
                reference = labels.detach().to(x.device)
            if target == 'router':
                if reference.shape != (len(x),):
                    raise ValueError('Router labels must have shape [B]')
                reference = reference.long()
            else:
                if reference.shape != clean_logits.shape or not ((reference == 0) | (reference == 1)).all():
                    raise ValueError('Fused labels must be binary and match the logits')
                reference = reference.to(clean_logits.dtype)

        def loss(logits):
            if target == 'router':
                return F.cross_entropy(logits, reference, reduction='none')
            return F.binary_cross_entropy_with_logits(logits, reference, reduction='none').mean(-1)

        best = original.clone()
        best_loss = loss(clean_logits).detach()
        if epsilon == 0:
            return best
        rng = torch.Generator(device=x.device).manual_seed(int(seed))
        candidate = original + (torch.rand(x.shape, device=x.device, dtype=x.dtype, generator=rng) * 2 - 1) * epsilon

        def project(pixels):
            return torch.maximum(torch.minimum(pixels, original + epsilon), original - epsilon).clamp(0, 1)

        candidate = project(candidate).detach()
        for step in range(steps + 1):
            with torch.enable_grad():
                candidate.requires_grad_(True)
                objective = loss(adapter.attack_outputs(candidate, target))
                if not torch.isfinite(objective).all():
                    raise FloatingPointError('Nonfinite PGD objective')
                improved = objective.detach() > best_loss
                best[improved] = candidate.detach()[improved]
                best_loss = torch.maximum(best_loss, objective.detach())
                if step == steps:
                    break
                gradient = torch.autograd.grad(objective.sum(), candidate, only_inputs=True)[0]
            if not torch.isfinite(gradient).all():
                raise FloatingPointError('Nonfinite PGD input gradient')
            candidate = project(candidate.detach() + step_size * gradient.sign()).detach()
        return best.detach()
    finally:
        for module, training in modes:
            module.training = training
