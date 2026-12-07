"""Small synthetic fixtures validate denominators, pairing and missing values."""
import json

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from robustify.report import build_report, risk_coverage_curve, run_metrics, summarize, validate_arrays


def fixture_arrays():
    labels = np.array([[0, 0, 0], [1, 0, 1], [0, 1, 1], [1, 1, 0],
                       [0, 0, 1], [1, 0, 0], [0, 1, 0], [1, 1, 1]])
    clean = .1 + .8 * labels
    adv = clean.copy()
    adv[:4, 0] = 1 - adv[:4, 0]
    cautious = adv.copy()
    cautious[:2] = clean[:2]
    action = np.array([0, 1, 2, 3, 0, 0, 2, 3])
    selected = adv.copy()
    selected[action == 1] = cautious[action == 1]
    data = {"image_ids": np.array([f"image-{i}" for i in range(8)]), "labels": labels,
            "probs_CC": clean, "probs_CA": clean, "probs_AC": cautious, "probs_AA": adv,
            "alpha_clean": np.tile([.7, .2, .1], (8, 1)),
            "alpha_adv": np.tile([.2, .7, .1], (8, 1)),
            "linf": np.array([0.] + [.01] * 7), "adversarial_state": np.array([False] + [True] * 7)}
    for state, native, cautious_values, policy in (("clean", clean, clean, clean), ("adv", adv, cautious, selected)):
        data.update({"probs_native_" + state: native, "probs_cautious_" + state: cautious_values,
                     "probs_policy_" + state: policy, "action_" + state: action.copy(),
                     "automated_" + state: action < 2,
                     "detector_" + state: np.full(8, .1 if state == "clean" else .9),
                     "native_risk_" + state: np.linspace(.1, .8, 8),
                     "cautious_risk_" + state: np.linspace(.05, .75, 8),
                     "selected_risk_" + state: np.linspace(.1, .8, 8)})
    return data


def fixture_meta(variant="full", seed=42, **kwargs):
    return {"dataset": "synthetic_test_only", "variant": variant, "train_seed": 42,
            "attack": "square", "target": "router", "attack_seed": seed, "epsilon": .02,
            "query_budget": 10, "smoke": True, "completed": True, "n_images": 8, **kwargs}


def save_fixture(tmp_path, variant="full", seed=42, data=None, **meta):
    path = tmp_path / f"{variant}_{seed}.npz"
    np.savez(path, **(fixture_arrays() if data is None else data))
    path.with_suffix(".json").write_text(json.dumps(fixture_meta(variant, seed, **meta)))
    return path


def test_policy_denominators_and_same_subset():
    data = fixture_arrays()
    validate_arrays(data, fixture_meta())
    m = run_metrics(data)
    assert m["policy/adv/coverage"][0] == .5
    assert m["policy/adv/selective_exact_error"][0] == .25
    assert m["policy/adv/erroneous_automatic_release"][0] == .125
    assert m["policy/adv/correct_automatic_throughput"][0] == .375
    assert m["policy/adv/review_rate"][0] == .25
    assert m["policy/adv/reject_rate"][0] == .25
    assert m["policy/adv/native_same_subset_exact_error"][0] == .5
    assert m["policy/adv/same_subset_exact_error_reduction"][0] == .25
    assert m["policy/clean/correct_automatic_throughput"][0] == .5


def test_detector_counts_zero_norm_attack_as_negative():
    data = fixture_arrays()
    m = run_metrics(data)
    y = np.r_[np.zeros(8), data["adversarial_state"]]
    p = np.r_[data["detector_clean"], data["detector_adv"]]
    assert m["detector/paired_clean_attack/auroc"][0] == pytest.approx(roc_auc_score(y, p))
    assert m["detector/paired_clean_attack/ap"][0] == pytest.approx(average_precision_score(y, p))
    assert m["detector/positive_prevalence"][0] == 7 / 16


def test_all_deferred_has_no_correctness_credit_and_missing_selective_error():
    data = fixture_arrays()
    for state in ("clean", "adv"):
        data["action_" + state] = np.full(8, 2)
        data["automated_" + state] = np.zeros(8, dtype=bool)
    m = run_metrics(data)
    assert m["policy/adv/coverage"][0] == 0
    assert m["policy/adv/correct_automatic_throughput"][0] == 0
    assert m["policy/adv/erroneous_automatic_release"][0] == 0
    assert np.isnan(m["policy/adv/selective_exact_error"][0])
    assert np.isnan(m["policy/adv/selected_same_subset_macro_f1"][0])


def test_degenerate_score_labels_and_missing_risk_remain_nan():
    data = fixture_arrays()
    data["native_risk_adv"][:] = np.nan
    m = run_metrics(data)
    assert np.isnan(m["risk/clean/native/auroc"][0])
    assert np.isnan(m["risk/adv/native/brier"][0])
    assert np.isfinite(m["risk/clean/native/brier"][0])


def test_score_ties_are_never_broken_by_label_order():
    data = fixture_arrays()
    curve = risk_coverage_curve(data["labels"], data["probs_AA"], np.zeros(8), np.array([.25, .5, 1]))
    assert all(row["coverage"] == 1 for row in curve)
    assert all(row["exact_error"] == .5 for row in curve)


def test_policy_cost_uses_explicit_costs_only():
    data = fixture_arrays()
    assert "policy/adv/cost" not in run_metrics(data)
    m = run_metrics(data, policy_costs={"wrong_auto": 2, "review": .2, "reject": .4})
    assert m["policy/adv/cost"][0] == pytest.approx(.4)
    assert m["policy/adv/native_cost"][0] == 1
    assert m["policy/paired_clean_attack/cost"][0] == pytest.approx(.275)


def test_invalid_detector_label_is_rejected():
    data = fixture_arrays()
    data["adversarial_state"][0] = True
    with pytest.raises(ValueError, match="nonzero perturbations"):
        validate_arrays(data, fixture_meta())


def test_paired_bootstrap_identical_models_have_zero_difference(tmp_path):
    paths = [save_fixture(tmp_path, variant, seed) for variant in ("baseline", "full") for seed in (42, 43)]
    tables = summarize(paths, replicates=32)
    contrast = next(r for r in tables["paired_model_contrasts"] if r["metric"] == "policy/adv/coverage")
    assert contrast["n_runs"] == 2
    assert contrast["mean"] == contrast["ci_low"] == contrast["ci_high"] == 0
    assert contrast["run_sd"] == 0


def test_matched_comparison_requires_same_attack_settings(tmp_path):
    paths = [save_fixture(tmp_path, "baseline"), save_fixture(tmp_path, "full", query_budget=11)]
    assert summarize(paths, replicates=4)["paired_model_contrasts"] == []


def test_incomplete_run_and_changed_checkpoint_are_rejected(tmp_path):
    first = save_fixture(tmp_path, completed=False)
    with pytest.raises(ValueError, match="not marked complete"):
        summarize([first], replicates=4)
    first = save_fixture(tmp_path, checkpoint_sha256="a")
    second = save_fixture(tmp_path, seed=43, checkpoint_sha256="b")
    with pytest.raises(ValueError, match="provenance"):
        summarize([first, second], replicates=4)


def test_matched_comparison_rejects_changed_image_pairing(tmp_path):
    first = save_fixture(tmp_path, "baseline")
    data = fixture_arrays()
    data["image_ids"] = data["image_ids"][::-1]
    second = save_fixture(tmp_path, "full", data=data)
    with pytest.raises(ValueError, match="different images"):
        summarize([first, second], replicates=4)


def test_report_emits_methods_csv_and_three_figure_pairs(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    save_fixture(raw)
    report = tmp_path / "report"
    methods = build_report(raw, report, replicates=4, smoke=True)
    assert methods["smoke_only"] is True
    assert methods["n_raw_runs"] == 1
    assert len(list((report / "figures").glob("*.pdf"))) == 3
    assert len(list((report / "figures").glob("*.png"))) == 3
    assert (report / "tables" / "metric_warnings.csv").is_file()
    assert json.loads((report / "methods.json").read_text())["policy_costs"] is None
    with pytest.raises(ValueError, match="mix smoke"):
        build_report(raw, report, replicates=4, smoke=False)


def test_final_report_rejects_incomplete_attack_seed_group(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    save_fixture(raw, smoke=False)
    with pytest.raises(ValueError, match="Incomplete or unexpected attack seeds"):
        build_report(raw, tmp_path / "report", replicates=4, expected_seeds=[42, 43])


def test_ineligible_attacks_remain_in_full_cohort_query_denominator():
    data = fixture_arrays()
    data['eligible'] = np.array([False] * 4 + [True] * 4)
    data['attack_success'] = np.array([False] * 6 + [True] * 2)
    data['queries'] = np.array([0] * 4 + [10] * 4)
    validate_arrays(data, fixture_meta())
    metrics = run_metrics(data)
    assert metrics['attack/endpoint_queries_mean'][0] == 5
    assert metrics['attack/endpoint_queries_mean_given_eligible'][0] == 10
    assert metrics['attack/ineligible_rate'][0] == .5
    assert metrics['attack/success_given_eligible'][0] == .5
    assert metrics['policy/adv/coverage'][0] == .5
    data['queries'][0] = 1
    with pytest.raises(ValueError, match='Ineligible attacks'):
        validate_arrays(data, fixture_meta())


def test_prefix_grouping_keeps_parent_trajectories_separate(tmp_path):
    first = save_fixture(tmp_path, query_budget=4, requested_query_budget=4,
                         trajectory_query_budget=10, snapshot=True)
    second_dir = tmp_path / 'other_trajectory'
    second_dir.mkdir()
    second = save_fixture(second_dir, query_budget=4, requested_query_budget=4,
                          trajectory_query_budget=20, snapshot=True)
    rows = summarize([first, second], replicates=4)['metrics_summary']
    assert {row['trajectory_query_budget'] for row in rows} == {10, 20}
    assert {row['requested_query_budget'] for row in rows} == {4}
    assert all(row['n_runs'] == 1 for row in rows)


def save_query_fixture(tmp_path):
    import hashlib
    raw = tmp_path / 'raw_runs'
    prefixes = tmp_path / 'query_budgets'
    raw.mkdir()
    prefixes.mkdir()
    data = fixture_arrays()
    data['queries'] = np.full(8, 10)
    parent = save_fixture(raw, data=data)
    parent_meta = json.loads(parent.with_suffix('.json').read_text())
    provenance = dict(parent_meta)
    parent_meta.update(provenance=provenance, query_checkpoints=[4, 10], query_prefix_artifacts=[])
    for q in (4, 10):
        prefix = prefixes / f'full_42__Q-{q}.npz'
        prefix_data = dict(data, queries=np.full(8, q))
        np.savez(prefix, **prefix_data)
        digest = hashlib.sha256(prefix.read_bytes()).hexdigest()
        meta = dict(parent_meta, parent_provenance=provenance,
                    requested_query_budget=q, trajectory_query_budget=10,
                    query_budget=q, snapshot=True, npz_sha256=digest)
        prefix.with_suffix('.json').write_text(json.dumps(meta))
        parent_meta['query_prefix_artifacts'].append({'requested_query_budget': q,
                                                     'path': str(prefix.relative_to(tmp_path)),
                                                     'sha256': digest})
    parent.with_suffix('.json').write_text(json.dumps(parent_meta))
    return raw, prefixes


def test_report_emits_verified_query_prefix_tables_and_fourth_plot(tmp_path):
    import csv
    raw, _ = save_query_fixture(tmp_path)
    report = tmp_path / 'report'
    methods = build_report(raw, report, replicates=4, smoke=True)
    assert methods['n_query_prefix_artifacts'] == 2
    rows = list(csv.DictReader((report / 'tables' / 'query_budget_metrics_summary.csv').open()))
    assert {row['requested_query_budget'] for row in rows} == {'4', '10'}
    assert {row['trajectory_query_budget'] for row in rows} == {'10'}
    query_rows = [row for row in rows if row['metric'] == 'attack/endpoint_queries_mean']
    assert {float(row['mean']) for row in query_rows} == {4., 10.}
    assert len(list((report / 'figures').glob('*.pdf'))) == 4
    assert len(list((report / 'figures').glob('*.png'))) == 4


def test_report_rejects_missing_prefix_and_changed_parent_provenance(tmp_path):
    raw, prefixes = save_query_fixture(tmp_path)
    first = prefixes / 'full_42__Q-4.json'
    meta = json.loads(first.read_text())
    meta['parent_provenance']['epsilon'] = .03
    first.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='parent provenance'):
        build_report(raw, tmp_path / 'report', replicates=4, smoke=True)
    first.unlink()
    with pytest.raises(ValueError, match='Missing query prefix'):
        build_report(raw, tmp_path / 'report', replicates=4, smoke=True)


def test_matched_comparison_rejects_different_framework_source(tmp_path):
    paths = [save_fixture(tmp_path, variant, framework_source_sha256={'attacks.py': digest})
             for variant, digest in [('baseline', 'a'), ('full', 'b')]]
    with pytest.raises(ValueError, match='source provenance'):
        summarize(paths, replicates=4)


def test_matched_comparison_rejects_partially_matched_seed_sets(tmp_path):
    paths = [save_fixture(tmp_path, 'baseline', seed) for seed in (42, 43)]
    paths.append(save_fixture(tmp_path, 'full', 42))
    with pytest.raises(ValueError, match='unmatched attack seeds'):
        summarize(paths, replicates=4)


def test_report_rejects_inconsistent_query_total():
    data = fixture_arrays()
    data['queries'] = np.full(8, 10)
    with pytest.raises(ValueError, match='query total'):
        validate_arrays(data, fixture_meta(endpoint_queries_total=79))
