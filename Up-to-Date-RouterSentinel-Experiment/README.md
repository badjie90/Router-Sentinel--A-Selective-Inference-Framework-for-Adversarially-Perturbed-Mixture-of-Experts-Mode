# CSA-GMoE adversarial mitigation

This project revises CSA-GMoE robustification for BDD100K and nuImages. It reuses the submitted controlled evaluation framework and its fixed test cohorts. It adds adversarial training of the router and fused prediction head, an adversarial-state detector, prediction-risk heads, and executable decision policies.

The encoder, expert modules, and per-expert object heads remain frozen. The experiment therefore tests mitigation through routing, fused prediction, and selective release. It does not claim to restore corrupted expert representations.

## Implementation

The original robustness scripts trained their detector and risk head against the same clean-versus-attack label. Their cautious-route action did not change predictions. The revised implementation separates these functions.

| Component | Revised behavior |
| --- | --- |
| Adversarial training | Clean and adversarial object losses plus routing consistency with a frozen teacher |
| Attack-state detector | Predicts whether an observed image has a nonzero adversarial perturbation |
| Prediction-risk heads | Predict native and cautious exact-label-vector errors, including clean-image errors |
| Cautious routing | Combines routing from deterministic blur and brightness audits with a uniform routing component; applies the learned fused head to the current expert features |
| Score calibration | Fits temperatures on a separate calibration partition |
| Policy calibration | Selects thresholds to meet a prespecified empirical clean coverage target on another partition |
| Controlled attribution | Recomputes CC, CA, AC, and AA from paired components of each evaluated model |

The inference interface uses only the observed image. It does not receive its clean counterpart, true labels, attack name, or perturbation magnitude. The diagnostic interventions may use the clean counterpart but never supply it to deployment decisions.

## Decision policies

| Action | Condition | Released output |
| --- | --- | --- |
| `accept` | Native risk and detector score do not exceed their calibrated thresholds | Native fused probabilities |
| `cautious_route` | Accept conditions fail and cautious prediction risk does not exceed the risk threshold | Cautious fused probabilities |
| `review` | Neither prediction qualifies and the detector score is below the rejection threshold | No automatic prediction; request review |
| `reject` | Neither prediction qualifies and the detector score reaches or exceeds the rejection threshold | No automatic prediction |

Review is a request for a downstream process. This project does not implement a human reviewer or assign correctness credit to review and rejection. The clean coverage target is an empirical calibration criterion, not a certified risk bound.

Detector and risk calibration use a constructed clean-plus-PGD mixture. The resulting scores do not establish calibrated probabilities under arbitrary deployment attack prevalence.

## Comparisons

The main protocol includes four variants.

- `baseline` uses the corrected original CSA-GMoE checkpoint.
- `advtrain` uses the adapted router and fused head, without the detector or selective policy.
- `sentinel` adds the detector, risk heads, and policy to the frozen original model.
- `full` combines adversarial training and the detector-policy system.

The `advtrain` and `full` variants share the same adapted classifier weights. Their difference isolates policy behavior. Both original checkpoints use training seed 42. The default new defense training also uses seed 42. Five attack or surrogate seeds do not measure model-training variability.

## Data separation

The BDD100K model starts from the corrected checkpoint selected with 6,986 disjoint validation images. The original nuImages checkpoint uses its disjoint validation pool. The complete fixed test pool is excluded from every new training, selection, calibration, and acquisition partition.

| New partition | Images per dataset | Purpose |
| --- | ---: | --- |
| Defense training | 8,000 | Update permitted classifier parameters and fit detector/risk heads |
| Model selection | 512 | Select classifier and detector/risk checkpoints |
| Score calibration | 512 | Fit score temperatures |
| Policy calibration | 512 | Set release thresholds |
| Surrogate acquisition | 2,000 | Query target models for independent transfer surrogates |
| Evaluation | 1,000 | Reuse the exact cohort from the submitted paper |

Partitions contain stable image identifiers and metadata checksums. The new calibration partitions are disjoint from new defense fitting and selection. They come from the historical validation pool used to select the original base checkpoints. They are not a new independently collected calibration dataset.

## Attack protocol

The primary perturbation budget is `8/255` in RGB pixel space. Training alternates router-directed and task-directed PGD. Evaluation uses Square, HopSkipJump, and transfer-PGD against both router and fused predictions. Every model receives newly generated attacks.

Readout fitting averages clean and adversarial object BCE and adds routing KL with weight `0.25`. The frozen original router supplies its clean distribution as the KL target. Checkpoint selection weights clean macro F1 by `0.5` and router-PGD and fused-PGD macro F1 by `0.25` each. Detector and risk fitting then freezes the selected classifier and minimizes separate binary losses on clean inputs and both PGD objectives. The audit views use reflect-padded `3 × 3` mean blur and brightness multiplication by `0.9`.

Additional adaptive evaluations target automatic release of a changed prediction. Square uses a score interface that exposes native and cautious logits and calibrated detector/risk scores. HopSkipJump uses only a binary released-prediction-change decision. White-box adaptive PGD differentiates through the model and deterministic audit transformations. Clean-deferred inputs are ineligible for this clean-prediction-change attack and retain an explicit eligibility flag.

Prediction change is an attack search criterion. Actual erroneous automatic release is evaluated separately using task labels. The current adaptive suite does not implement a policy-aware transfer surrogate or certify resistance to every attack. The native transfer experiments remain part of the three-family evaluation.

Direct attacks count endpoint requests per image. Policy queries require three internal model passes, which the outputs record separately. Transfer records its shared acquisition cost and makes no target queries during surrogate PGD generation. Acquisition banks use float32 consistently when created and reused. Query-budget prefixes reuse a single direct-attack trajectory.

The adaptive evaluation follows the principle that defenses need attacks tailored to their full decision rule. See [Tramèr et al.](https://arxiv.org/abs/2002.08347). Coverage and conditional prediction error follow the selective-classification setting described by [Geifman and El-Yaniv](https://arxiv.org/abs/1705.08500).

## Metrics and interpretation

The report includes task macro F1, mean average precision, and macro AUROC; controlled routing recovery; attack-state AUROC and AP; prediction-risk Brier scores; automatic coverage; selective exact-match and Hamming error; erroneous automatic release; correct automatic throughput; and separate review and rejection rates.

It compares cautious and native predictions on the same released subset. This separates prediction changes from sample selection. Risk-coverage curves rank fixed native or policy-selected candidate predictions and include a confidence-ranking baseline. Their thresholds change the retained subset without rerouting or recalibrating the model. Candidates for deferred images remain available only for this diagnostic analysis. Decision costs are omitted unless explicitly configured. Review costs and deployment attack prevalence are not inferred from the test set.

Intervals use paired image bootstrap resampling across the fixed observed attack seeds. Between-run standard deviation measures attack or surrogate variation. Deferred outputs never count as correct predictions. The interventions separate routing from combined feature and expert corruption. They do not separate encoder effects from individual-expert effects.

## Files and execution

- [RUNBOOK.md](RUNBOOK.md) gives exact server and tmux commands.
- [docs/VALIDATION.md](docs/VALIDATION.md) records completed tests, bounded GPU checks, and their limits.
- `configs/default.json` records paths, partitions, training settings, and evaluation budgets.
- `robustify/` contains training, calibration, policy inference, attacks, queues, and reporting.
- `tests/` contains bounded correctness checks.
- `results/smoke/` stores bounded validation artifacts. These are excluded from final reports.

The implementation imports the original `revision` package read-only from `Revision-Adv-Evaluation-ESWA/revised_experiments`. Set `ROBUST_EVAL_ROOT` if that framework moves. Dataset, checkpoint, and manifest paths are configured in `configs/default.json`. A different protocol or model checkpoint requires a separate output directory.

No full robustness experiment has been run by this implementation task. Improvements remain empirical questions until the training and evaluation queues complete. Detection training uses PGD examples and clean inputs; its performance on other attacks is measured by evaluation, and no general natural-corruption or out-of-distribution detection claim is made.
