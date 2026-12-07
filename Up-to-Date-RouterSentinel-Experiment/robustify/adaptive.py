"""Attacks on automatic release with no ground-truth labels in generation."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import integration  # Register the controlled evaluation framework.
from .policy import apply_policy, policy_release_margin
from revision.attacks import AttackResult, project_linf


def released_change(policy, reference):
    """Reject/review never count as adversarial prediction successes."""
    changed = ((policy["logits"] >= 0) != reference).any(dim=1)
    return policy["automated"] & changed


def prediction_change_margin(logits, reference):
    return ((1 - 2 * reference.to(logits.dtype)) * logits).amax(dim=1)


def policy_margin(outputs, calibration, reference):
    """A score interface exposing prediction logits and release eligibility.

    This is stronger than a prediction-only API and is declared in metadata.
    Hard-decision search consumes only the returned binary decision.
    """
    policy = apply_policy(outputs, calibration)
    change = prediction_change_margin(policy["logits"], reference)
    release = policy_release_margin(outputs, calibration)
    margin = torch.minimum(change, release)
    success = released_change(policy, reference)
    # Preserve the exact hard policy at threshold ties. Argmax otherwise uses
    # class zero for tied scores and can disagree with >= probability rules.
    tiny = torch.finfo(margin.dtype).eps
    margin = torch.where(success, margin.clamp_min(tiny), -margin.abs().clamp_min(tiny))
    return margin, success, policy


class PolicyOracle:
    """Binary oracle for score-based Square and decision-only HopSkipJump."""
    def __init__(self, model, calibration, reference, eligible=True, decision_only=False):
        self.model = model
        self.calibration = calibration
        self.reference = reference.detach().bool()
        self.eligible = bool(eligible)
        self.decision_only = bool(decision_only)
        self.endpoint_calls = 0

    def __call__(self, pixels):
        self.endpoint_calls += len(pixels)
        if not self.eligible:
            raise ValueError("A clean-deferred example has no released reference prediction")
        outputs = self.model(pixels)
        if self.decision_only:
            success = released_change(apply_policy(outputs, self.calibration), self.reference)
            # Only the binary release-and-change response crosses this interface.
            return {"router_logits": torch.stack([~success, success], dim=1).to(pixels.dtype)}
        margin, _, _ = policy_margin(outputs, self.calibration, self.reference)
        return {"router_logits": torch.stack([torch.zeros_like(margin), margin], dim=1)}


def adaptive_pgd(model, calibration, x, *, epsilon=8/255, steps=100,
                 restarts=3, seed=42, step_size=None, penalties=(0., 1., 5.)):
    """White-box released-prediction attack with exact candidate validation.

    Gradients pass through deterministic detector transforms. Hard action
    switches use their current branch; actual policy success selects returned
    candidates. This is an empirical attack, not a robustness certificate.
    """
    if x.ndim != 4 or x.shape[0] != 1 or not x.is_floating_point():
        raise ValueError("Expected one floating-point RGB image [1,C,H,W]")
    if not torch.isfinite(x).all() or float(x.min()) < 0 or float(x.max()) > 1:
        raise ValueError("Pixels must be finite and lie in [0,1]")
    if not 0 <= epsilon <= 1 or steps < 1 or restarts < 1:
        raise ValueError("Invalid perturbation budget, steps, or restarts")
    step_size = epsilon / 4 if step_size is None else float(step_size)
    if step_size < 0:
        raise ValueError("Step size must be nonnegative")
    penalties = tuple(float(value) for value in penalties)
    if not penalties or any(not torch.isfinite(torch.tensor(value)) or value < 0 for value in penalties):
        raise ValueError("Release penalties must be finite nonnegative values")
    model.eval()
    with torch.no_grad():
        outputs = model(x)
        clean = apply_policy(outputs, calibration)
        reference = (clean["logits"] >= 0).detach()
        eligible = bool(clean["automated"][0])
    metadata = {"algorithm": "adaptive_whitebox_pgd", "ground_truth_used": False,
                "target_kind": "policy", "eligible": eligible,
                "gradient_access": True, "black_box_queries": 0,
                "endpoint_forward_evaluations": 1, "backward_evaluations": 0,
                "epsilon": epsilon, "steps": steps, "restarts": restarts,
                "step_size": step_size, "clean_reference_included": True,
                "penalties": list(penalties), "penalty_schedule": "cycled across restarts",
                "objective": "BCE(selected logits, clean deployed pseudolabel) + joint change/release margin - penalty * relu(-release margin)"}
    if not eligible or epsilon == 0:
        return AttackResult(x.detach().clone(), 0, None, False, [],
                            "clean_deferred" if not eligible else "zero_epsilon", metadata)
    rng = torch.Generator(device=x.device).manual_seed(seed)
    best, best_score, best_success = x.detach().clone(), -float("inf"), False
    trace = []
    for restart in range(restarts):
        penalty = penalties[restart % len(penalties)]
        noise = (torch.rand(x.shape, device=x.device, dtype=x.dtype, generator=rng) * 2 - 1) * epsilon
        candidate = project_linf(x + noise, x, epsilon).detach()
        for step in range(steps + 1):
            candidate.requires_grad_(True)
            outputs = model(candidate)
            margin, success, policy = policy_margin(outputs, calibration, reference)
            metadata["endpoint_forward_evaluations"] += 1
            # Each restart uses one predeclared release penalty. No extra
            # restarts are added by the penalty sweep.
            bce = F.binary_cross_entropy_with_logits(policy["logits"], reference.float(), reduction="mean")
            barrier = torch.relu(-policy_release_margin(outputs, calibration)).mean()
            objective = bce + margin.mean() - penalty * barrier
            score, succeeded = float(margin.detach()[0]), bool(success.detach()[0])
            if (succeeded and not best_success) or (succeeded == best_success and score > best_score):
                best, best_score, best_success = candidate.detach().clone(), score, succeeded
            if step == steps:
                trace.append({"restart": restart, "penalty": penalty, "margin": score, "released_change": succeeded})
                break
            gradient = torch.autograd.grad(objective, candidate, only_inputs=True)[0]
            if not torch.isfinite(gradient).all():
                raise FloatingPointError("Adaptive policy attack produced a nonfinite input gradient")
            metadata["backward_evaluations"] += 1
            candidate = project_linf(candidate.detach() + step_size * gradient.sign(), x, epsilon).detach()
    if float((best - x).abs().max()) > epsilon + 2e-6:
        raise AssertionError("Adaptive perturbation exceeded epsilon")
    metadata["success_definition"] = "automatic release and changed clean deployed pseudolabel"
    return AttackResult(best, 0, None, best_success, trace,
                        "success" if best_success else "steps_exhausted", metadata)
