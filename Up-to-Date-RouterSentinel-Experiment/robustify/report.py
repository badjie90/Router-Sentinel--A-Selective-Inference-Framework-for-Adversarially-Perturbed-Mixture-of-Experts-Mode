"""Report saved robustification runs with paired image-level uncertainty.

Deferred predictions are retained for analysis but never counted as correct
automatic decisions. Bootstrap intervals condition on fitted models and the
observed attack seeds. No image-level independence is assumed between seeds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np

CONDITIONS = ("CC", "CA", "AC", "AA")
TASK_METRICS = ("macro_f1", "map", "macro_auroc")
STATES = ("clean", "adv")
ACTIONS = {0: "accept", 1: "cautious_route", 2: "review", 3: "reject"}
ATTACK_FIELDS = ("attack", "target", "epsilon", "query_budget", "attack_config",
                 "pgd_steps", "pgd_restarts", "surrogate_acquisition_n",
                 "acquisition_budget", "surrogate_epochs", "interface",
                 "attack_interface", "config_sha256", "split_sha256",
                 "requested_query_budget", "trajectory_query_budget", "snapshot", "query_checkpoints")
MATCHED_METRICS = tuple("task/" + state + "/native/" + metric
                        for state in STATES for metric in TASK_METRICS) + tuple(
    "policy/" + state + "/" + metric for state in STATES for metric in
    ("coverage", "erroneous_automatic_release", "correct_automatic_throughput", "cost"))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _metrics_module():
    from revision import metrics
    return metrics


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(numerator, denominator, out=np.full(np.broadcast_shapes(
        np.shape(numerator), np.shape(denominator)), np.nan), where=denominator > 0)


def _mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return _ratio(np.einsum("rn,n->r", weights, values), weights.sum(1))


def _errors(labels: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mismatch = (probs >= .5) != labels.astype(bool)
    return mismatch.any(1).astype(float), mismatch.mean(1)


def validate_arrays(data: Mapping[str, np.ndarray], metadata: Mapping[str, Any]) -> None:
    required = {"image_ids", "labels", "linf", "adversarial_state", "alpha_clean", "alpha_adv"}
    required.update("probs_" + c for c in CONDITIONS)
    for state in STATES:
        required.update(prefix + "_" + state for prefix in (
            "probs_native", "probs_cautious", "probs_policy", "action", "automated",
            "detector", "native_risk", "cautious_risk", "selected_risk"))
    _require(required <= data.keys(), "Missing report arrays " + ", ".join(sorted(required - data.keys())))
    ids, y = np.asarray(data["image_ids"]).astype(str), np.asarray(data["labels"])
    _require(ids.ndim == 1 and len(ids) > 0 and len(set(ids)) == len(ids), "Image IDs must be unique and nonempty")
    _require(y.ndim == 2 and len(y) == len(ids) and np.isin(y, [0, 1]).all(), "Invalid binary labels")
    n = len(ids)
    for key in [*("probs_" + c for c in CONDITIONS), *(
        "probs_" + prediction + "_" + state
        for state in STATES for prediction in ("native", "cautious", "policy"))]:
        p = np.asarray(data[key])
        _require(p.shape == y.shape and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1)), "Invalid " + key)
    for state in STATES:
        action, auto = np.asarray(data["action_" + state]), np.asarray(data["automated_" + state])
        _require(action.shape == (n,) and np.isin(action, list(ACTIONS)).all(), "Invalid policy actions")
        _require(auto.shape == (n,) and np.array_equal(auto, np.isin(action, [0, 1])), "Automated decisions disagree with actions")
        for name in ("detector", "native_risk", "cautious_risk", "selected_risk"):
            risk = np.asarray(data[name + "_" + state])
            valid = np.isfinite(risk)
            _require(risk.shape == (n,) and (valid.all() or np.isnan(risk).all()), "Partially missing or invalid " + name)
            _require(np.all((risk[valid] >= 0) & (risk[valid] <= 1)), "Score outside [0,1]")
        _metrics_module().entropy_and_collapse(data["alpha_" + state])
        _require(len(data["alpha_" + state]) == n, "Routing/image count mismatch")
    _require(np.allclose(data["probs_CC"], data["probs_native_clean"], atol=2e-6, rtol=1e-5), "CC must equal native clean output")
    _require(np.allclose(data["probs_AA"], data["probs_native_adv"], atol=2e-6, rtol=1e-5), "AA must equal native adversarial output")
    linf = np.asarray(data["linf"])
    _require(linf.shape == (n,) and np.isfinite(linf).all() and np.all(linf >= 0), "Invalid perturbation norms")
    _require(np.asarray(data["adversarial_state"]).shape == (n,) and np.array_equal(data["adversarial_state"], linf > 1e-7), "Detector labels must reflect nonzero perturbations")
    if metadata.get("epsilon") is not None:
        _require(np.all(linf <= float(metadata["epsilon"]) + 2e-6), "Perturbation exceeds epsilon")
    if metadata.get("n_images") is not None:
        _require(int(metadata["n_images"]) == n, "Metadata image count mismatch")
    for key in ("eligible", "attack_success", "policy_prediction_changed"):
        if key in data:
            values = np.asarray(data[key])
            _require(values.shape == (n,) and np.isin(values, [0, 1]).all(), "Invalid " + key)
    if "queries" in data:
        queries = np.asarray(data["queries"])
        _require(queries.shape == (n,) and np.isfinite(queries).all()
                 and np.all(queries >= 0) and np.all(queries == np.floor(queries)), "Invalid query counts")
        if metadata.get("query_budget") is not None:
            _require(np.all(queries <= int(metadata["query_budget"])), "Actual queries exceed requested query budget")
        if metadata.get("endpoint_queries_total") is not None:
            _require(float(metadata["endpoint_queries_total"]) == float(queries.sum()), "Endpoint query total differs from saved per-image counts")
        if "eligible" in data:
            _require(np.all(queries[~np.asarray(data["eligible"], dtype=bool)] == 0), "Ineligible attacks must use zero queries")
        if "first_success_query" in data:
            first = np.asarray(data["first_success_query"])
            _require(first.shape == (n,) and np.isfinite(first).all() and np.all(first >= -1)
                     and np.all(first == np.floor(first)) and np.all(first <= queries), "Invalid first-success query counts")


def _binary_scores(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> dict[str, np.ndarray]:
    if not np.isfinite(scores).all():
        return {name: np.full(len(weights), np.nan) for name in ("auroc", "ap", "brier")}
    metrics = _metrics_module().weighted_prediction_metrics(labels[:, None], scores[:, None], weights)
    return {"auroc": metrics["macro_auroc"], "ap": metrics["map"],
            "brier": _mean((scores - labels) ** 2, weights)}


def run_metrics(data: Mapping[str, np.ndarray], weights: np.ndarray | None = None,
                policy_costs: Mapping[str, float] | None = None) -> dict[str, np.ndarray]:
    """Compute metrics with one shared multiplicity vector per image pair."""
    n = len(data["labels"])
    w = np.ones((1, n)) if weights is None else np.asarray(weights, dtype=float)
    _require(w.ndim == 2 and w.shape[1] == n and np.all(w >= 0), "Invalid bootstrap weights")
    y = np.asarray(data["labels"])
    result: dict[str, np.ndarray] = {}
    for condition in CONDITIONS:
        metrics = _metrics_module().weighted_prediction_metrics(y, data["probs_" + condition], w)
        result.update({"task/" + condition + "/" + key: metrics[key] for key in TASK_METRICS})
    for metric in TASK_METRICS:
        for name, first, second in (("full_degradation", "CC", "AA"),
                                    ("route_only_degradation", "CC", "CA"),
                                    ("feature_expert_degradation", "CC", "AC"),
                                    ("routing_recovery", "AC", "AA")):
            result["attribution/" + name + "/" + metric] = result["task/" + first + "/" + metric] - result["task/" + second + "/" + metric]
    for state in STATES:
        native, cautious, selected = (np.asarray(data["probs_" + name + "_" + state]) for name in ("native", "cautious", "policy"))
        auto = np.asarray(data["automated_" + state], dtype=float)
        action = np.asarray(data["action_" + state])
        exact, hamming = _errors(y, selected)
        native_exact, native_hamming = _errors(y, native)
        cautious_exact, _ = _errors(y, cautious)
        mass = w.sum(1)
        auto_mass = np.einsum("rn,n->r", w, auto)
        prefix = "policy/" + state + "/"
        result[prefix + "coverage"] = _ratio(auto_mass, mass)
        result[prefix + "selective_exact_error"] = _ratio(np.einsum("rn,n->r", w, auto * exact), auto_mass)
        result[prefix + "selective_hamming_error"] = _ratio(np.einsum("rn,n->r", w, auto * hamming), auto_mass)
        result[prefix + "erroneous_automatic_release"] = _mean(auto * exact, w)
        result[prefix + "correct_automatic_throughput"] = _mean(auto * (1 - exact), w)
        result[prefix + "native_same_subset_exact_error"] = _ratio(np.einsum("rn,n->r", w, auto * native_exact), auto_mass)
        result[prefix + "native_same_subset_hamming_error"] = _ratio(np.einsum("rn,n->r", w, auto * native_hamming), auto_mass)
        result[prefix + "same_subset_exact_error_reduction"] = result[prefix + "native_same_subset_exact_error"] - result[prefix + "selective_exact_error"]
        for code, name in ACTIONS.items():
            result[prefix + name + "_rate"] = _mean((action == code).astype(float), w)
        for name, probs in (("native", native), ("cautious", cautious)):
            metrics = _metrics_module().weighted_prediction_metrics(y, probs, w)
            result.update({"task/" + state + "/" + name + "/" + key: metrics[key] for key in TASK_METRICS})
            error, _ = _errors(y, probs)
            result["task/" + state + "/" + name + "/exact_error"] = _mean(error, w)
        # Both predictions are evaluated on precisely the policy's automatic subset.
        for name, probs in (("selected", selected), ("native", native)):
            metrics = _metrics_module().weighted_prediction_metrics(y, probs, w * auto)
            result.update({prefix + name + "_same_subset_" + key: metrics[key] for key in TASK_METRICS})
        for name, error in (("native", native_exact), ("cautious", cautious_exact), ("selected", exact)):
            scores = _binary_scores(error, np.asarray(data[name + "_risk_" + state]), w)
            result.update({"risk/" + state + "/" + name + "/" + key: value for key, value in scores.items()})
        if policy_costs is not None:
            _require(set(("wrong_auto", "review", "reject")) <= set(policy_costs), "Policy costs need wrong_auto, review and reject")
            costs = {name: float(value) for name, value in policy_costs.items()}
            _require(all(np.isfinite(v) and v >= 0 for v in costs.values()), "Invalid policy costs")
            observed_cost = costs["wrong_auto"] * auto * exact + costs["review"] * (action == 2) + costs["reject"] * (action == 3)
            observed_cost += costs.get("cautious_route", 0.) * (action == 1)
            result[prefix + "cost"] = _mean(observed_cost, w)
            result[prefix + "native_cost"] = _mean(costs["wrong_auto"] * native_exact, w)
            result[prefix + "cost_reduction"] = result[prefix + "native_cost"] - result[prefix + "cost"]
    # Clean/adversarial twins share each resampled image multiplicity. Failed
    # zero-norm attacks remain negative detector examples, not false positives.
    detector_labels = np.r_[np.zeros(n), np.asarray(data["adversarial_state"], dtype=float)]
    detector_scores = np.r_[data["detector_clean"], data["detector_adv"]]
    detector = _binary_scores(detector_labels, detector_scores, np.concatenate((w, w), axis=1))
    result.update({"detector/paired_clean_attack/" + key: value for key, value in detector.items()})
    result["detector/positive_prevalence"] = _mean(np.asarray(data["adversarial_state"], dtype=float), w) / 2
    result["attack/nonzero_perturbation_rate"] = _mean(np.asarray(data["adversarial_state"], dtype=float), w)
    if "queries" in data:
        queries = np.asarray(data["queries"], dtype=float)
        _require(queries.shape == (n,) and np.isfinite(queries).all() and np.all(queries >= 0), "Invalid endpoint query counts")
        result["attack/endpoint_queries_mean"] = _mean(queries, w)
        result["attack/endpoint_queries_median"] = _metrics_module().weighted_median(queries, w)
    result["attack/top1_route_flip_rate"] = _mean((np.argmax(data["alpha_clean"], 1) != np.argmax(data["alpha_adv"], 1)).astype(float), w)
    for state in STATES:
        entropy, collapse = _metrics_module().entropy_and_collapse(data["alpha_" + state])
        result["routing/" + state + "/entropy"] = _mean(entropy, w)
        result["routing/" + state + "/collapse"] = _mean(collapse, w)
    if "eligible" in data and "attack_success" in data:
        eligible = np.asarray(data["eligible"], dtype=float)
        result["attack/success_given_eligible"] = _ratio(np.einsum("rn,n->r", w, eligible * data["attack_success"]), np.einsum("rn,n->r", w, eligible))
        result["attack/eligible_rate"] = _mean(eligible, w)
        result["attack/ineligible_rate"] = 1 - result["attack/eligible_rate"]
        if "queries" in data:
            result["attack/endpoint_queries_mean_given_eligible"] = _ratio(
                np.einsum("rn,n->r", w, eligible * data["queries"]),
                np.einsum("rn,n->r", w, eligible))
    if "policy_prediction_changed" in data:
        result["attack/automated_changed_prediction_rate"] = _mean(np.asarray(data["policy_prediction_changed"], dtype=float) * data["automated_adv"], w)
    if policy_costs is not None:
        result["policy/paired_clean_attack/cost"] = (result["policy/clean/cost"] + result["policy/adv/cost"]) / 2
        result["policy/paired_clean_attack/cost_reduction"] = (result["policy/clean/cost_reduction"] + result["policy/adv/cost_reduction"]) / 2
    return result


def risk_coverage_curve(labels: np.ndarray, probs: np.ndarray, risk: np.ndarray,
                        coverages: np.ndarray | None = None) -> list[dict[str, float]]:
    """Use complete score ties; never break ties using labels or image order."""
    risk = np.asarray(risk)
    if not np.isfinite(risk).all():
        return []
    exact, hamming = _errors(labels, probs)
    coverages = np.linspace(.05, 1, 20) if coverages is None else np.asarray(coverages)
    values = np.sort(risk)
    rows = []
    for requested in coverages:
        _require(0 < requested <= 1, "Coverage must be in (0,1]")
        threshold = values[min(int(np.ceil(requested * len(values))) - 1, len(values) - 1)]
        chosen = risk <= threshold
        rows.append({"requested_coverage": float(requested), "coverage": float(chosen.mean()),
                     "exact_error": float(exact[chosen].mean()), "hamming_error": float(hamming[chosen].mean()),
                     "risk_threshold": float(threshold), "n_automatic": int(chosen.sum())})
    return rows


def _signature(meta: Mapping[str, Any]) -> str:
    settings = {name: meta.get(name) for name in ATTACK_FIELDS}
    if meta.get("transfer") is not None:
        settings["transfer_acquisition_n"] = meta["transfer"].get("acquisition_n")
        settings["transfer_acquisition_interface"] = meta["transfer"].get("acquisition_interface")
        settings["transfer_pixel_dtype"] = meta["transfer"].get("pixel_dtype")
    return json.dumps(settings, sort_keys=True, separators=(",", ":"))


def _seed(meta: Mapping[str, Any]) -> int:
    return int(meta.get("attack_seed", meta.get("seed")))


def _labels(meta: Mapping[str, Any]) -> dict[str, Any]:
    return {**{name: meta.get(name) for name in ("dataset", "variant", "train_seed", "attack", "target", "epsilon", "query_budget",
                                                                       "requested_query_budget", "trajectory_query_budget", "snapshot")},
            "attack_signature": _signature(meta)}


def _load(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    meta = json.loads(path.with_suffix(".json").read_text())
    _require(meta.get("completed") is True, "Raw run is not marked complete")
    if "npz_sha256" in meta:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        _require(digest.hexdigest() == meta["npz_sha256"], "Raw NPZ checksum mismatch")
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files if not key.startswith(("features_", "expert_features_", "images_"))}
    validate_arrays(data, meta)
    return data, meta


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    if not fields:
        fields = ["dataset", "variant", "train_seed", "attack", "target", "epsilon", "query_budget",
                  "requested_query_budget", "trajectory_query_budget", "snapshot", "attack_signature"]
        fields += ({
            "paired_model_contrasts": ["metric", "definition", "mean", "run_sd", "ci_low", "ci_high", "n_runs", "n_valid_runs", "n_bootstrap", "n_valid_bootstrap"],
            "metric_warnings": ["metric", "n_valid_runs", "n_runs", "n_valid_bootstrap", "n_bootstrap", "reason"],
        }.get(path.stem, ["metric"]))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(paths: list[Path], replicates: int = 5000, seed: int = 20261029,
              policy_costs: Mapping[str, float] | None = None) -> dict[str, list[dict]]:
    """Aggregate one metadata group at a time and retain scalar bootstrap draws."""
    _require(replicates >= 1, "At least one bootstrap replicate is required")
    grouped: dict[tuple, list[tuple[Path, dict]]] = {}
    for path in sorted(paths):
        meta = json.loads(path.with_suffix(".json").read_text())
        group = (meta.get("dataset"), meta.get("variant"), meta.get("train_seed"), _signature(meta))
        grouped.setdefault(group, []).append((path, meta))
    summary, per_run, curves, contrasts, warnings, costs = [], [], [], [], [], []
    cached: dict[tuple, dict] = {}
    for group, entries in sorted(grouped.items(), key=lambda entry: str(entry[0])):
        points, boots, seeds = [], [], set()
        model_provenance = None
        first_ids = first_y = weights = None
        for path, meta in entries:
            attack_seed = _seed(meta)
            _require(attack_seed not in seeds, "Duplicate attack seed within report group")
            seeds.add(attack_seed)
            data, meta = _load(path)
            provenance = tuple(meta.get(k) for k in ("checkpoint_sha256", "calibration_sha256", "source_sha256", "framework_source_sha256"))
            if model_provenance is None:
                model_provenance = provenance
            else:
                _require(provenance == model_provenance, "Cannot aggregate different model, calibration, or source provenance")
            if first_ids is None:
                first_ids, first_y = data["image_ids"].copy(), data["labels"].copy()
                weights = _metrics_module().bootstrap_weights(len(first_ids), replicates, seed)
            else:
                _require(np.array_equal(first_ids, data["image_ids"]) and np.array_equal(first_y, data["labels"]), "Cannot aggregate mismatched image or label pairs")
            both = run_metrics(data, np.vstack((np.ones((1, len(first_ids))), weights)), policy_costs)
            point, boot = {k: float(v[0]) for k, v in both.items()}, {k: v[1:] for k, v in both.items()}
            points.append(point); boots.append(boot)
            labels = _labels(meta)
            costs.append({**labels, "attack_seed": attack_seed, "n_images": len(first_ids),
                          "n_eligible": int(np.asarray(data["eligible"]).sum()) if "eligible" in data else None,
                          "n_ineligible": int((~np.asarray(data["eligible"], dtype=bool)).sum()) if "eligible" in data else None,
                          **{key: meta.get(key) for key in (
                              "elapsed_seconds", "endpoint_queries_total", "base_forward_calls_attack",
                              "base_forward_calls_assessment", "base_forward_calls_acquisition", "backward_evaluations")}})
            for metric, value in point.items():
                per_run.append({**labels, "attack_seed": attack_seed, "n_images": len(first_ids), "raw_file": path.name, "metric": metric, "value": value})
            for state in STATES:
                candidates = (("native_risk", data["probs_native_" + state], data["native_risk_" + state]),
                              ("selected_risk", data["probs_policy_" + state], data["selected_risk_" + state]),
                              ("native_confidence", data["probs_native_" + state], 1 - np.maximum(data["probs_native_" + state], 1 - data["probs_native_" + state]).mean(1)))
                for selector, prediction, score in candidates:
                    curves.extend({**labels, "attack_seed": attack_seed, "state": state, "selector": selector, **row}
                                  for row in risk_coverage_curve(first_y, prediction, score))
            match = (meta.get("dataset"), meta.get("train_seed"), _signature(meta), attack_seed)
            # Retain only the small subset used by matched model contrasts.
            # Full per-seed metric vectors are released after each group.
            if meta.get("variant") in ("baseline", "full"):
                cached.setdefault(match, {})[meta.get("variant")] = {
                    "point": {k: point[k] for k in MATCHED_METRICS if k in point},
                    "boot": {k: boot[k] for k in MATCHED_METRICS if k in boot},
                    "ids": first_ids, "labels": first_y, "meta": meta}
        labels = _labels(entries[0][1])
        for metric in sorted(points[0]):
            estimate = asdict(_metrics_module().summarize_runs(np.array([p[metric] for p in points]), np.stack([b[metric] for b in boots])))
            summary.append({**labels, "attack_signature": group[3], "n_images": len(first_ids), "metric": metric, **estimate})
            if estimate["n_valid_runs"] < estimate["n_runs"] or estimate["n_valid_bootstrap"] < replicates:
                warnings.append({**labels, "metric": metric, "n_valid_runs": estimate["n_valid_runs"], "n_runs": estimate["n_runs"], "n_valid_bootstrap": estimate["n_valid_bootstrap"], "n_bootstrap": replicates,
                                 "reason": "Missing scores, empty selected subset, or unobservable metric class; no zero replacement"})
    paired_seeds: dict[tuple, dict[str, set[int]]] = {}
    for key, variants in cached.items():
        for variant in variants:
            paired_seeds.setdefault(key[:-1], {}).setdefault(variant, set()).add(key[-1])
    for variants in paired_seeds.values():
        if "baseline" in variants and "full" in variants:
            _require(variants["baseline"] == variants["full"], "Baseline/full comparison has unmatched attack seeds")
    contrast_groups: dict[tuple, list[tuple[dict, dict]]] = {}
    for key, variants in cached.items():
        if "baseline" not in variants or "full" not in variants:
            continue
        base, full = variants["baseline"], variants["full"]
        _require(np.array_equal(base["ids"], full["ids"]) and np.array_equal(base["labels"], full["labels"]), "Baseline/full pairs have different images or labels")
        _require(all(base["meta"].get(k) == full["meta"].get(k) for k in ("source_sha256", "framework_source_sha256")),
                 "Baseline/full pairs have different source provenance")
        contrast_groups.setdefault(key[:-1], []).append((base, full))
    for key, pairs in contrast_groups.items():
        labels = _labels(pairs[0][1]["meta"])
        labels["variant"] = "full_minus_baseline"
        for metric in MATCHED_METRICS:
            if metric not in pairs[0][0]["point"]:
                continue
            p = np.array([full["point"][metric] - base["point"][metric] for base, full in pairs])
            b = np.stack([full["boot"][metric] - base["boot"][metric] for base, full in pairs])
            contrasts.append({**labels, "attack_signature": key[2], "metric": metric, "definition": "full minus baseline on identical image IDs and matched attack seeds/settings", **asdict(_metrics_module().summarize_runs(p, b))})
    return {"metrics_summary": summary, "per_run_metrics": per_run, "paired_model_contrasts": contrasts,
            "risk_coverage_curves": curves, "metric_warnings": warnings, "compute_costs": costs}


def _plots(tables: Mapping[str, list[dict]], folder: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    rows = tables["metrics_summary"]
    def panel_key(row):
        return row["dataset"], row["train_seed"], row["attack_signature"]
    keys = sorted({panel_key(r) for r in rows}, key=str)
    if not keys:
        return []
    # One compact panel per dataset/attack/target avoids hiding targeted attacks
    # in a single average. Variants are distinguished in each panel.
    ncols = min(3, len(keys)); nrows = int(np.ceil(len(keys) / ncols))
    products = []
    for kind in ("task_and_coverage", "error_coverage", "routing_attribution"):
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False)
        for ax, group in zip(axes.flat, keys):
            selected = [r for r in rows if panel_key(r) == group]
            variants = sorted({r["variant"] for r in selected})
            if kind == "error_coverage":
                curve_rows = [r for r in tables["risk_coverage_curves"] if panel_key(r) == group and r["state"] == "adv"]
                for variant in variants:
                    for selector, style in (("selected_risk", "-"), ("native_risk", "--"), ("native_confidence", ":")):
                        subset = [r for r in curve_rows if r["variant"] == variant and r["selector"] == selector]
                        if not subset:
                            continue
                        by_coverage = sorted({r["requested_coverage"] for r in subset})
                        x = [np.mean([r["coverage"] for r in subset if r["requested_coverage"] == c]) for c in by_coverage]
                        y = [np.mean([r["exact_error"] for r in subset if r["requested_coverage"] == c]) for c in by_coverage]
                        ax.plot(x, y, style, label=variant + " " + selector.replace("_", " "))
                ax.set(xlabel="Automatic coverage", ylabel="Exact-match error among selected images", xlim=(0, 1), ylim=(0, 1))
            else:
                metrics = (["task/clean/native/macro_f1", "task/adv/native/macro_f1", "policy/adv/coverage"] if kind == "task_and_coverage" else ["attribution/route_only_degradation/macro_f1", "attribution/feature_expert_degradation/macro_f1", "attribution/routing_recovery/macro_f1"])
                labels = (["Clean F1", "Attack F1", "Auto coverage"] if kind == "task_and_coverage" else ["Route loss", "Feature/expert loss", "Route recovery"])
                width = .8 / max(len(variants), 1)
                for index, variant in enumerate(variants):
                    values = []
                    for metric in metrics:
                        matches = [r["mean"] for r in selected if r["variant"] == variant and r["metric"] == metric]
                        values.append(float(np.mean(matches)) if matches else np.nan)
                    ax.bar(np.arange(len(metrics)) - .4 + width * (index + .5), values, width, label=variant)
                ax.set_xticks(np.arange(len(metrics)), labels, rotation=15, ha="right")
                ax.set_ylabel("Fraction" if kind == "task_and_coverage" else "Paired macro-F1 difference")
                ax.axhline(0, color="black", lw=.6)
            label = selected[0]
            ax.set_title(f"{label['dataset']} / {label['attack']} / {label['target']}\n"
                         f"epsilon={label['epsilon']:.4g}, Q={label['query_budget']}, train seed={label['train_seed']}")
            ax.legend(fontsize=6)
            ax.grid(axis="y", alpha=.2)
        for ax in list(axes.flat)[len(keys):]:
            ax.set_visible(False)
        fig.tight_layout()
        for extension in ("pdf", "png"):
            name = kind + "." + extension
            fig.savefig(folder / name, dpi=180, bbox_inches="tight")
            products.append(name)
        plt.close(fig)
    return products


def _query_prefix_paths(parent_paths: list[Path], folder: Path) -> list[Path]:
    """Validate every declared prefix against its completed parent trajectory."""
    accepted = []
    folder = folder.resolve()
    for parent_path in parent_paths:
        parent_meta = json.loads(parent_path.with_suffix(".json").read_text())
        requested = parent_meta.get("query_checkpoints", [])
        artifacts = parent_meta.get("query_prefix_artifacts", [])
        if not requested and not artifacts:
            continue
        budgets = [item["requested_query_budget"] for item in artifacts]
        _require(len(set(budgets)) == len(budgets) and sorted(budgets) == sorted(requested),
                 "Query prefix artifacts do not match the declared trajectory checkpoints")
        parent_data, parent_meta = _load(parent_path)
        for artifact in artifacts:
            path = (parent_path.parent.parent / artifact["path"]).resolve()
            _require(path.parent == folder and path.suffix == ".npz", "Query prefix path is outside its report directory")
            _require(path.is_file() and path.with_suffix(".json").is_file(), "Missing query prefix artifact " + str(path))
            if artifact.get("metadata_sha256") is not None:
                _require(hashlib.sha256(path.with_suffix(".json").read_bytes()).hexdigest() == artifact["metadata_sha256"],
                         "Query prefix metadata checksum differs from its parent declaration")
            data, meta = _load(path)
            q = int(artifact["requested_query_budget"])
            _require(meta.get("snapshot") is True and meta.get("requested_query_budget") == q
                     and meta.get("query_budget") == q and 0 < q <= parent_meta["query_budget"]
                     and meta.get("trajectory_query_budget") == parent_meta["query_budget"],
                     "Query prefix budget differs from its declared trajectory")
            _require(meta.get("npz_sha256") == artifact["sha256"], "Query prefix checksum differs from its parent declaration")
            _require(parent_meta.get("provenance") is not None
                     and meta.get("parent_provenance") == parent_meta["provenance"],
                     "Query prefix has different parent provenance")
            fields = ("dataset", "variant", "train_seed", "attack_seed", "attack", "target", "epsilon",
                      "checkpoint_sha256", "calibration_sha256", "source_sha256", "framework_source_sha256",
                      "config_sha256", "split_sha256", "smoke")
            _require(all(meta.get(k) == parent_meta.get(k) for k in fields), "Query prefix metadata differs from its parent")
            for key in ("image_ids", "labels", "probs_CC", "alpha_clean", "probs_native_clean", "action_clean"):
                _require(np.array_equal(data[key], parent_data[key]), "Query prefix has different clean images, labels or predictions")
            if q == parent_meta["query_budget"]:
                _require(data.keys() == parent_data.keys(), "Final query prefix has different array keys")
                for key in data:
                    same = (np.allclose(data[key], parent_data[key], atol=2e-6, rtol=1e-5, equal_nan=True)
                            if np.issubdtype(data[key].dtype, np.floating)
                            else np.array_equal(data[key], parent_data[key]))
                    _require(same, "Final query prefix differs from the parent output")
            accepted.append(path)
    _require(len(set(accepted)) == len(accepted), "A query prefix belongs to multiple parent runs")
    _require(set(folder.glob("*.npz")) == set(accepted), "Unreferenced query prefix artifacts require inspection")
    return accepted


def _query_budget_plot(rows: list[dict], folder: Path) -> list[str]:
    """Plot prefix metrics without treating budgets as independent attacks."""
    if not rows:
        return []
    import matplotlib.pyplot as plt
    def key(row):
        # Preserve all attack settings except the varying prefix budget.
        signature = json.loads(row["attack_signature"])
        for field in ("query_budget", "requested_query_budget"):
            signature.pop(field, None)
        return row["dataset"], row["train_seed"], json.dumps(signature, sort_keys=True)
    keys = sorted({key(row) for row in rows}, key=str)
    fig, axes = plt.subplots(len(keys), 3, figsize=(15, 3.5 * len(keys)), squeeze=False)
    metrics = (("task/adv/native/macro_f1", "Native macro-F1"),
               ("policy/adv/coverage", "Automatic coverage"),
               ("policy/adv/erroneous_automatic_release", "Erroneous automatic release / all images"))
    for panels, group in zip(axes, keys):
        selected = [row for row in rows if key(row) == group]
        label = selected[0]
        for ax, (metric, ylabel) in zip(panels, metrics):
            for variant in sorted({row["variant"] for row in selected}):
                values = sorted((row for row in selected if row["variant"] == variant and row["metric"] == metric),
                                key=lambda row: row["requested_query_budget"])
                if values:
                    ax.plot([row["requested_query_budget"] for row in values],
                            [row["mean"] for row in values], marker="o", label=variant)
            ax.set(xlabel="Requested endpoint-query prefix", ylabel=ylabel, ylim=(0, 1))
            ax.set_title(f"{label['dataset']} / {label['attack']} / {label['target']}\n"
                         f"epsilon={label['epsilon']:.4g}, trajectory Q={label['trajectory_query_budget']}, train seed={label['train_seed']}")
            ax.grid(alpha=.2)
            ax.legend(fontsize=6)
    fig.tight_layout()
    names = []
    for extension in ("pdf", "png"):
        name = "query_budget_effects." + extension
        fig.savefig(folder / name, dpi=180, bbox_inches="tight")
        names.append(name)
    plt.close(fig)
    return names


def build_report(raw_dir: Path, report_dir: Path, replicates: int = 5000, seed: int = 20261029,
                 policy_costs: Mapping[str, float] | None = None, smoke: bool = False,
                 expected_seeds: list[int] | None = None,
                 query_budget_dir: Path | None = None) -> dict:
    paths = sorted(raw_dir.glob("*.npz"))
    _require(bool(paths), "No completed raw NPZ runs found in " + str(raw_dir))
    prefixes = _query_prefix_paths(paths, query_budget_dir or raw_dir.parent / "query_budgets")
    group_seeds: dict[tuple, set[int]] = {}
    for path in paths + prefixes:
        meta = json.loads(path.with_suffix(".json").read_text())
        _require(bool(meta.get("smoke", False)) == smoke, "Do not mix smoke and full experiment results")
        if meta.get("attack") != "clean":
            key = (meta.get("dataset"), meta.get("variant"), meta.get("train_seed"), _signature(meta))
            group_seeds.setdefault(key, set()).add(_seed(meta))
    if expected_seeds is not None and not smoke:
        for key, seeds in group_seeds.items():
            _require(seeds == set(expected_seeds), f"Incomplete or unexpected attack seeds in {key[:3]}: found {sorted(seeds)}, expected {expected_seeds}")
    tables = summarize(paths, replicates, seed, policy_costs)
    if prefixes:
        query_tables = summarize(prefixes, replicates, seed, policy_costs)
        tables.update({"query_budget_" + name: rows for name, rows in query_tables.items()})
    for name, rows in tables.items():
        _write_csv(report_dir / "tables" / (name + ".csv"), rows)
    plots = _plots(tables, report_dir / "figures")
    plots += _query_budget_plot(tables.get("query_budget_metrics_summary", []), report_dir / "figures")
    methods = {
        "smoke_only": smoke, "n_raw_runs": len(paths), "bootstrap_replicates": replicates, "bootstrap_seed": seed,
        "expected_attack_seeds": expected_seeds, "n_query_prefix_artifacts": len(prefixes),
        "query_prefixes": "Separate tables contain same-trajectory checkpoints, grouped by requested budget and parent trajectory budget. Actual endpoint counts include zero-query ineligible images; eligible-only counts are reported separately. Prefix costs are shared with parent runs and must not be summed as independent experiments.",
        "bootstrap_unit": "Image ID; identical image multiplicities across clean/attack twins, interventions, variants and observed attack seeds",
        "interval": "95% percentile interval of the mean across fixed observed attack seeds; model-training variability is not included",
        "run_sd": "Sample standard deviation across attack seeds within each dataset, variant, train seed and attack configuration",
        "task_threshold": .5, "macro_class_rule": "Fixed complete class set; an unobservable class yields NaN, not a reduced-class mean",
        "denominators": {"coverage": "N images", "selective_exact_error": "Number of automatic decisions", "selective_hamming_error": "Automatic decisions times task-label count", "erroneous_automatic_release": "N images", "correct_automatic_throughput": "N images", "review_rate": "N images", "reject_rate": "N images", "detector": "Paired clean/attack observations with label 1 only when the attack perturbation exceeds 1e-7 in L-infinity norm",
                         "success_given_eligible": "Images eligible for the requested attack; policy-target attacks require a clean automatic release",
                         "endpoint_queries_mean": "All N images, including zero-query ineligible images",
                         "endpoint_queries_mean_given_eligible": "Eligible images only"},
        "deferred_predictions": "Review and reject receive no correctness credit. Selected-candidate diagnostics remain available for ranking analysis.",
        "risk_target": "Probability of at least one wrong task label at threshold 0.5",
        "confidence_baseline": "Rank native predictions by 1 minus the mean of max(p, 1-p) over task labels",
        "curve_ties": "Include every observation tied at the risk threshold; achieved coverage may exceed requested coverage",
        "curves": "Descriptive means across observed attack seeds. Curves have no confidence bands; scalar table metrics carry paired intervals.",
        "computation": "Endpoint requests, underlying base-model forward calls, gradient evaluations and acquisition costs remain separate. White-box gradient evaluations are not black-box queries.",
        "policy_costs": dict(policy_costs) if policy_costs is not None else None,
        "cost_status": "Explicit user-configured costs; equal clean/attack mixture is descriptive, not deployment prevalence" if policy_costs is not None else "Not computed because no decision costs were specified",
        "attribution": "Controlled interventions separate routing from combined feature/expert corruption; they do not isolate encoder and individual expert effects",
        "plots": plots,
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "methods.json").write_text(json.dumps(methods, indent=2) + "\n")
    return methods


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--bootstrap-replicates", type=int)
    parser.add_argument("--bootstrap-seed", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    from .integration import activate_framework, load_config, output_root
    config = load_config(args.config)
    config["_smoke"] = args.smoke
    activate_framework(config)
    output = output_root(config)
    report_settings = config.get("report", {})
    methods = build_report(output / "raw_runs", output / "report",
                           args.bootstrap_replicates if args.bootstrap_replicates is not None else report_settings.get("bootstrap_replicates", 5000),
                           args.bootstrap_seed if args.bootstrap_seed is not None else report_settings.get("bootstrap_seed", 20261029),
                           config.get("policy_costs"), args.smoke, config.get("evaluation", {}).get("seeds"))
    print(json.dumps({"report": str(output / "report"), "n_raw_runs": methods["n_raw_runs"], "smoke_only": args.smoke}))


if __name__ == "__main__":
    main()
