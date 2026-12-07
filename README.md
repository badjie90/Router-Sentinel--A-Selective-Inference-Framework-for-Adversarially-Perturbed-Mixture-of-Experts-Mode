# Router-Sentinel (PLEASE REFER TO THE UP-TO-DATE-ROUTERSENTINEL-EXPERIMENT FOLDER)

**Router-Sentinel: A Selective Inference Framework for Adversarially Perturbed Mixture-of-Experts Models with Embedded Hardware Evaluation**

Bakary Badjie, José Cecílio, and António Casimiro  
LASIGE, Faculdade de Ciências, Universidade de Lisboa, Portugal

Router-Sentinel extends the condition-supervised, gradient-decoupled CSA-GMoE architecture with restricted adversarial training, adversarial-state detection, prediction-error estimation, cautious routing, and a validation-calibrated selective inference policy. The project evaluates image-level multi-label object-presence prediction on BDD100K and nuImages and examines whether the reference prediction and policy outcomes are preserved on an NVIDIA Jetson Orin Nano Developer Kit (8 GB).

The repository is intended for reproducible research. It separates model fitting, adversarial evaluation, statistical reporting, embedded inference, and offline verification of recorded hardware results.

## Contents

1. [Method overview](#1-method-overview)
2. [Reproduction workflows and required assets](#2-reproduction-workflows-and-required-assets)
3. [Repository organization](#3-repository-organization)
4. [Datasets and experimental protocol](#4-datasets-and-experimental-protocol)
5. [Reference environment and configuration](#5-reference-environment-and-configuration)
6. [Prepare and validate the data partitions](#6-prepare-and-validate-the-data-partitions)
7. [Run bounded validation](#7-run-bounded-validation)
8. [Train and calibrate the models](#8-train-and-calibrate-the-models)
9. [Run reference adversarial evaluation](#9-run-reference-adversarial-evaluation)
10. [Generate reports and manuscript figures](#10-generate-reports-and-manuscript-figures)
11. [Predict on an individual image](#11-predict-on-an-individual-image)
12. [Prepare embedded deployment assets](#12-prepare-embedded-deployment-assets)
13. [Run matched inference on Jetson](#13-run-matched-inference-on-jetson)
14. [Measure latency, throughput, and energy](#14-measure-latency-throughput-and-energy)
15. [Verify archived embedded results offline](#15-verify-archived-embedded-results-offline)
16. [Interpret results](#16-interpret-results)
17. [Troubleshooting and reproducibility checklist](#17-troubleshooting-and-reproducibility-checklist)
18. [Citation, funding, and licensing](#18-citation-funding-and-licensing)

## 1. Method overview

The CSA-GMoE predictor uses a ConvNeXt V2 Tiny visual encoder, three condition-supervised experts, a soft router, and a fused prediction head. All three experts execute; their routing probabilities determine their contributions to the fused representation. The dominant expert is the expert assigned the largest routing probability, not the only expert that executes.

Router-Sentinel introduces three complementary mechanisms.

1. **Restricted adversarial training.** Update the router and fused prediction head while freezing the encoder, expert branches, and per-expert object-prediction heads. Minimize the mean of clean and adversarial binary cross-entropy losses and a routing-preservation loss based on KL divergence to the original frozen router's clean routing distribution.
2. **Routing-informed prediction and estimation.** Construct native and cautious predictions. Cautious routing averages the distributions obtained from a reflect-padded 3 × 3 mean filter and a brightness transformation that multiplies pixels by 0.9. It mixes this average with a uniform distribution using a mixing coefficient of 0.5. Both predictions use the same expert representations of the observed image and the same fused head. The auxiliary heads receive the layer-normalized latent representation and 27 numerical features from routing distributions, prediction probabilities, entropy, routing changes, and expert/candidate disagreement. Separate heads estimate adversarial state and the probability of at least one incorrect object-presence label in each candidate prediction.
3. **Selective inference.** Calibrate the three auxiliary scores using temperature scaling on held-out clean and PGD-generated inputs. Select policy thresholds using a separate clean partition. The policy regulates automatic prediction release without access to ground-truth labels, the attack identity, or a clean counterpart at inference time.

Let `d` be the calibrated detector score, `r_n` and `r_c` the estimated native and cautious prediction-error risks, and `tau_d`, `tau_r`, `tau_q` the detector, error-risk, and rejection thresholds.

| Action | Decision condition (evaluated in order) | Output |
|---|---|---|
| `accept` | `r_n <= tau_r` and `d <= tau_d` | Native prediction |
| `cautious_route` | Native acceptance fails and `r_c <= tau_r` | Cautious prediction |
| `reject` | Neither candidate qualifies and `d >= tau_q` | No automatic prediction |
| `review` | Otherwise | No automatic prediction; request external review |

Review is a policy action, not an implemented human-review service. Neither review nor rejection receives correctness credit. Cautious release can occur even when the detector score exceeds the native acceptance threshold. Both candidates and auxiliary scores are computed before action selection.

### Model configurations

| Manuscript name | Command-line identifier | Parameters and inference behavior |
|---|---|---|
| Baseline | `baseline` | Original CSA-GMoE; always releases native predictions |
| AT (AdvTrain) | `advtrain` | Adversarially adapted router and fused head; always releases native predictions |
| Sentinel | `sentinel` | Original frozen predictor plus calibrated auxiliary heads and policy |
| Full | `full` | Adversarially adapted predictor plus calibrated auxiliary heads and policy |

Baseline and Sentinel share predictor weights. AT and Full share adapted predictor weights. Each pair has identical native predictions for the same input under the same numerical execution conditions. Attacks are generated independently for each evaluated configuration, so adversarial inputs may differ between configurations.

## 2. Reproduction workflows and required assets

Choose the workflow appropriate to the available resources.

| Workflow | Requirements | Start at |
|---|---|---|
| Full reference reproduction | Original CSA-GMoE code, controlled evaluation framework, corrected pretrained checkpoints, data, production configuration, CUDA GPU | Section 5 |
| Recompute reference reports | Validated reference raw runs, query prefixes, configuration, original metric implementation | Section 10 |
| Repeat embedded inference and benchmarking | Original complete deployment package with ONNX models, FP32 tensors, manifests, matched references, compatible Jetson environment | Section 12 |
| Offline verification of embedded results | `router_sentinel_reproducibility_bundle.zip`, Python and analysis dependencies; no GPU or original pixels needed | Section 15 |

### Release prerequisites

The experiment is not a standalone training implementation of CSA-GMoE. Its `robustify` package imports the preceding controlled evaluation implementation (`revision`) read-only and relies on that implementation's model adapters, data loading, attacks, surrogate training, and metrics. The base model code, checkpoints, and metadata must be available.

To reproduce the published experiment exactly, obtain the original production `configs/default.json`, both original checkpoint/run directories, fixed test manifests, the associated metadata files, and the original source revisions. Do not reconstruct missing production settings from defaults or substitute newly sampled test images.

For embedded reproduction, the raw-output archive does **not** contain the original ONNX model bytes or the input pixel tensors. These must be obtained from the separate deployment package. The server-side ONNX exporter and attack-pack preparation scripts must also be included in the repository release if regeneration of those assets is required. Their CLI commands are not specified here because they depend on the original release scripts. The board commands in Sections 13–14 are defined by the supplied execution scripts.

Dataset image access is subject to the datasets' respective terms. Download the datasets separately unless their redistribution is explicitly permitted. Use trusted checkpoints and verify their provenance before loading them.

## 3. Repository organization

The following layout describes the paths used by the supplied modules and the expected release assets. `results/` is generated during execution; it need not be committed in full.

```text
Router-Sentinel/
├── README.md
├── requirements.txt
├── configs/
│   └── default.json                   # Original production configuration (required)
├── robustify/
│   ├── __init__.py                    # Resolve original revision framework
│   ├── integration.py                 # Configuration, paths, hashes and base loading
│   ├── splits.py                      # Disjoint partitions and path validation
│   ├── model.py                       # Sentinel, audit views and auxiliary targets
│   ├── pgd.py                         # Native-targeted training PGD
│   ├── training.py                    # Restricted fitting and checkpoint selection
│   ├── calibrate.py                   # Temperatures and policy thresholds
│   ├── policy.py                      # Four-action policy
│   ├── adaptive.py                    # Policy attack interfaces and adaptive PGD
│   ├── evaluate.py                    # Per-image evaluation and provenance
│   ├── jobs.py                        # Queue generation, execution and validation
│   ├── report.py                      # Metrics, paired bootstrap and report plots
│   └── predict.py                     # Observed-image prediction CLI
├── scripts/                           # Original launchers and operational utilities
│   ├── 10_validate_policy.py
│   ├── 12_switch_gpus.py
│   └── 13_consolidate_gpu.py
├── tests/
├── docs/                              # Validation and historical execution records
└── results/                           # Generated; default location depends on config
    ├── splits/
    ├── audits/
    ├── models/
    ├── jobs/
    ├── raw_runs/
    ├── query_budgets/
    ├── surrogates/
    ├── failed_artifacts/
    ├── report/
    │   ├── tables/
    │   ├── figures/
    │   └── methods.json
    └── smoke/                         # Separate bounded validation outputs
```

The external controlled evaluation framework must contain `revision/adapters.py`, `revision/data.py`, `revision/attacks.py`, `revision/surrogates.py`, and its metric implementation. The actual checkout must preserve its original package structure. `RUNBOOK.md`, when supplied with the release, provides the original server launcher commands. The direct Python commands below avoid depending on a particular GPU-server account or shell launcher.

## 4. Datasets and experimental protocol

| Dataset | Object-presence labels | Condition annotations | Reserved test source pool |
|---|---|---|---:|
| [BDD100K](https://www.bdd100k.com/) | Car, pedestrian, traffic sign | Weather, scene, time of day | 10,000 |
| [nuImages](https://www.nuscenes.org/nuimages) | Car, pedestrian, traffic cone | Location, illumination, ego-motion | 16,445 |

The historical nuImages metadata field `traffic_sign_present` denotes the traffic-cone label. Preserve the class order defined by the original dataset adapter. The model predicts object presence at the image level; bounding boxes, tracking, segmentation, and vehicle-control decisions are outside this task.

Inputs are RGB tensors of shape `[N, 3, 224, 224]` in FP32, with pixel values in `[0, 1]`. Adversarial perturbation bounds apply before channel normalization. The original framework supplies the preprocessing and normalization conventions. Do not add a second normalization step to deployment packs.

### Disjoint defense partitions (per dataset)

| Config key | Images | Source | Purpose |
|---|---:|---|---|
| `train` | 8,000 | Original training pool | Defense parameter fitting |
| `selection` | 512 | Original validation pool | Checkpoint selection |
| `score_calibration` | 512 | Original validation pool | Fit detector and error temperatures |
| `policy_calibration` | 512 | Original validation pool | Calibrate release thresholds |
| `acquisition` | 2,000 | Original training pool | Independent transfer-surrogate acquisition |
| `test` | 1,000 | Original fixed test pool | Final evaluation |

All six partitions have disjoint image identities (12,536 selected images per dataset). The 1,000-image cohorts are the original fixed manifests, selected proportionally by baseline dominant expert. The entire fixed test pool is excluded from fitting, selection, calibration, and acquisition. Use the corrected BDD100K checkpoint obtained after removing the historical validation–test overlap; the original nuImages checkpoint uses its disjoint validation pool. Calibration is independent of defense fitting and selection, although its source validation pool was previously used for baseline checkpoint selection.

### Reported training and evaluation settings

| Setting | Value |
|---|---|
| Model-training seed | 42 |
| Attack/surrogate seeds | 42, 43, 44, 45, 46 |
| Pixel-space L-infinity budget | 8/255 |
| Readout scope | `router_fused` |
| Readout / auxiliary epochs | 10 / 10 (Sentinel skips readout fitting) |
| Training batch size | 8 |
| Optimizer | AdamW |
| Readout / auxiliary learning rate | 1e-4 / 5e-4 |
| Weight decay / gradient norm clipping | 1e-4 / 1.0 |
| Routing KL coefficient | 0.25 |
| Training PGD | 7 steps, step size epsilon/4 |
| Calibration PGD | 20 steps |
| Auxiliary hidden width / cautious mixing | 128 / 0.5 |
| Clean detector acceptance quantile | 0.95 |
| Empirical clean coverage target | 0.90 |
| Rejection threshold | max(0.9, detector threshold) |
| Square / HopSkipJump query budget | 1,000 endpoint queries per image |
| Transfer / adaptive evaluation PGD | 100 steps, 3 restarts |
| Adaptive release penalties | 0, 1, 5; one per restart |
| Paired bootstrap | 5,000 image-level replicates |

Readout selection uses 0.5 × clean native macro F1 + 0.25 × router-attacked macro F1 + 0.25 × fused-attacked macro F1. Auxiliary checkpoint selection minimizes the validation auxiliary loss. The production JSON remains authoritative for settings not listed in this table (such as the split seed, data-loader workers, surrogate epochs, query checkpoints, calibration batch size, and exact paths).

## 5. Reference environment and configuration

### Step 1 — Obtain the repository and its external dependency

Clone or extract the released source tree. Run the following from the Router-Sentinel repository root on Linux. Replace `/absolute/path/...` values with your local paths.

```bash
cd /absolute/path/to/Router-Sentinel
export ROBUST_EVAL_ROOT=/absolute/path/to/Revision-Adv-Evaluation-ESWA/revised_experiments

test -f "$ROBUST_EVAL_ROOT/revision/adapters.py"
test -f configs/default.json
```

The code resolves the external framework from `ROBUST_EVAL_ROOT`; set it **before importing `robustify`**. If it is unset, the code tries its original relative directory convention. Do not install an unrelated Python package named `revision`.

### Step 2 — Install the GPU environment

The reference experiments used NVIDIA A30 (24 GB) and L40S (48 GB) GPUs, PyTorch 2.8.0 and CUDA 12.8. Use a compatible Linux driver and Python environment. The matched hardware reference used Python 3.9.25. For the server, install compatible CUDA-enabled wheels before the remaining requirements.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
```

The dependency file pins `timm==1.0.28`, `torchmetrics==1.8.2`, `numpy==1.26.4`, `pandas==2.3.3`, `scikit-learn==1.6.1`, `scipy==1.13.1`, `matplotlib==3.9.4`, `Pillow==11.3.0`, and `pytest==8.3.2`, with `tzdata>=2025.2` where needed. Install any additional original-framework dependencies according to that framework's release instructions. Do not use the GPU-server requirements file to install Jetson PyTorch or ONNX Runtime.

```bash
nvidia-smi
python - <<'PY'
import torch
import robustify
import revision
print('PyTorch:', torch.__version__)
print('CUDA runtime:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
print('Framework:', revision.__file__)
assert torch.cuda.is_available(), 'CUDA required for the full reference runs'
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
PY
```

CPU execution is suitable for bounded tests and offline reporting, not the recommended environment for all 308 GPU evaluations.

### Step 3 — Configure paths and result storage

Use the released production JSON and change only machine-specific path values as required for a new run. Preserve a copy of the exact original configuration. `ROBUST_OUTPUT_DIR` overrides `output_dir` without editing the JSON.

```bash
export CONFIG="$PWD/configs/default.json"
export ROBUST_OUTPUT_DIR="$PWD/results"
mkdir -p "$ROBUST_OUTPUT_DIR/logs"
python -m json.tool "$CONFIG" > /dev/null
```

The following is a path inventory, not a replacement JSON file.

| Configuration field | Required contents |
|---|---|
| `datasets.bdd100k.run_dir`, `datasets.nuimages.run_dir` | Original run directory containing `config.json` and `checkpoints/best.pt` |
| `datasets.<dataset>.metadata_dir` | Directory containing `train.json`, `val.json`, `test_fixed.json` compatible with the original adapter |
| `datasets.<dataset>.manifest` | Fixed 1,000-image manifest with `image_ids` |
| `output_dir` | Default output directory |
| `split_seed`, `splits`, `training_seeds`, `epsilon` | Original experiment settings |
| `training` | `train_scope`, `epochs`, `head_epochs`, `batch_size`, `num_workers`, `pgd_steps`, `lr`, `head_lr`, `weight_decay`, `route_weight` |
| `model` | `hidden`, `cautious_mix` |
| `calibration` | `batch_size`, `pgd_steps`, `detector_clean_acceptance`, `clean_coverage_target`, `reject_detector_probability` |
| `evaluation` | `seeds`, `query_budget`, `query_checkpoints`, `pgd_steps`, `pgd_restarts`, `acquisition_n`, `surrogate_epochs`, `batch_size`, `sensitivity_epsilons`; `adaptive_penalties` when specified |
| `report` | `bootstrap_replicates`, `bootstrap_seed` |

The path resolver accepts absolute paths, project-relative paths, and the original `{project}`, `{evaluation}`, and `{autonomous}` format placeholders. Dataset image paths must resolve through `revision.data.resolve_image_path`. Use the original metadata schema and image identities rather than generating ad hoc files.

**Important:** configuration contents and source code are hashed. Even a change to path fields may invalidate archived result provenance. To resume an existing run, retain the original configuration and source versions and resolve the expected paths on your machine, for example through a compatible directory layout. For a changed configuration or checkpoint, start a separate output directory. Never bypass hash checks or overwrite existing results to force a resume.

Record the environment for every new run:

```bash
python -m pip freeze > "$ROBUST_OUTPUT_DIR/logs/pip_freeze.txt"
nvidia-smi > "$ROBUST_OUTPUT_DIR/logs/gpu_environment.txt"
python -VV > "$ROBUST_OUTPUT_DIR/logs/python_version.txt" 2>&1
sha256sum "$CONFIG" > "$ROBUST_OUTPUT_DIR/logs/config_file.sha256"
```

## 6. Prepare and validate the data partitions

Run this once for the production configuration before training or evaluation. It also checks that every selected image path is unambiguous and exists.

```bash
python -m robustify.splits --config "$CONFIG" \
    --dataset both --validate-images
```

Expected artifacts:

```text
results/splits/bdd100k.json
results/splits/nuimages.json
results/audits/bdd100k_image_paths.json
results/audits/nuimages_image_paths.json
```

Inspect both split and image-path audit files. Verify 12,536 checked images and zero missing or ambiguous paths per dataset. The split manifests include original metadata, base checkpoint, and source manifest SHA-256 hashes. Path validation checks file resolution, not full decoding of all images. The code refuses to overwrite a different existing split.

## 7. Run bounded validation

From the repository root, first run the supplied test suite:

```bash
python -m pytest -q
```

The recorded validation on 11 November 2026 passed 44 tests and bounded real-image checks on both datasets. It tested split disjointness, parameter freezing, exact policy conditions, perturbation and query bounds, report validation and queue resume. The number of tests in later releases may change.

Next run a minimal end-to-end check using the production configuration and the `--smoke` flag. The flag isolates models, surrogate caches, evaluation runs, and reports under `results/smoke/`; split files remain under the common output root. Smoke training uses one image, one epoch, and one PGD step per stage. Smoke evaluation caps query counts and attack steps and must never enter the final report.

```bash
for ds in bdd100k nuimages; do
  for mode in full sentinel; do
    python -m robustify.training --config "$CONFIG" --dataset "$ds" \
      --mode "$mode" --seed 42 --device cuda:0 --smoke || exit 1
    python -m robustify.calibrate --config "$CONFIG" --dataset "$ds" \
      --mode "$mode" --seed 42 --device cuda:0 --smoke || exit 1
  done
done

python -m robustify.evaluate --config "$CONFIG" --dataset bdd100k \
    --variant full --attack square --target fused --seed 42 \
    --device cuda:0 --smoke --limit 1

python -m robustify.evaluate --config "$CONFIG" --dataset nuimages \
    --variant full --attack adaptive_pgd --target policy --seed 42 \
    --device cuda:0 --smoke --limit 1

python -m robustify.report --config "$CONFIG" --smoke --bootstrap-replicates 8
```

For additional real-image policy-path validation, use the supplied script if it is installed at the following path:

```bash
python scripts/10_validate_policy.py --config "$CONFIG" \
    --dataset both --device cuda:0
```

A clean-deferred image may correctly yield zero policy attack queries. The additional validation script exercises eligible policy branches. Passing these checks establishes bounded execution correctness, not scientific robustness.

## 8. Train and calibrate the models

Skip this section if using verified released defense checkpoints and calibration artifacts. Use the original source revision and matching production configuration in that case.

### Step 1 — Full and Sentinel training

Run sequentially on a selected GPU. If physical GPU 2 is selected by `CUDA_VISIBLE_DEVICES=2`, it appears inside the process as `cuda:0`.

```bash
export CUDA_VISIBLE_DEVICES=0  # Select an available physical GPU

for ds in bdd100k nuimages; do
  for mode in full sentinel; do
    python -m robustify.training --config "$CONFIG" --dataset "$ds" \
      --mode "$mode" --seed 42 --device cuda:0 || exit 1
  done
done
```

Full fits the router/fused readouts and then freezes the entire CSA-GMoE predictor before auxiliary-head training. Sentinel skips readout adaptation. There is no separate training command for AT: the evaluator uses Full's adapted predictor with the selective policy disabled. Baseline loads the original corrected pretrained checkpoint.

### Step 2 — Calibrate the auxiliary heads and policy

```bash
for ds in bdd100k nuimages; do
  for mode in full sentinel; do
    python -m robustify.calibrate --config "$CONFIG" --dataset "$ds" \
      --mode "$mode" --seed 42 --device cuda:0 || exit 1
  done
done
```

The score-calibration stage fits three positive temperatures using binary negative log-likelihood. Policy calibration uses clean observations from a separate partition, selecting the detector 95th percentile and the error threshold that targets at least 90% empirical clean automatic coverage under calibration arithmetic. The calibration calculation clips temperature-scaled logits to `[-80, 80]` before sigmoid evaluation; runtime inference uses its native floating-point operations. Threshold-sensitive cross-platform discrepancies must therefore be retained and reported.

Each of the four completed dataset/mode pairs must contain:

```text
results/models/<dataset>/<mode>_seed42/
    best.pt
    history.json
    training_state.json
    calibration.json
    score_calibration.npz
    policy_calibration.npz
```

### Step 3 — Verify before launching attacks

```bash
python - <<'PY'
import os
from robustify.integration import load_config
from robustify.training import load_sentinel
from robustify.policy import get_calibration
cfg = load_config(os.environ['CONFIG'])
for ds in ('bdd100k', 'nuimages'):
    for mode in ('full', 'sentinel'):
        model, payload = load_sentinel(cfg, ds, mode, 42, 'cpu')
        calibration = get_calibration(cfg, ds, mode, 42)
        print(ds, mode, payload['status'],
              calibration['policy_calibration_clean_coverage'])
        del model
PY
```

Loading checks checkpoint, split, source and configuration provenance and frozen-state hashes. Calibration loading checks its provenance against the model. Do not launch the final evaluation until all four load successfully. Completed checkpoints are verified and reused. Optimizer-state resume for partially completed training is not implemented; preserve incomplete folders and restart the failed training in an appropriately separate output directory. Do not edit an active shell launcher while it is running.

## 9. Run reference adversarial evaluation

### Threat model

All attacks use the L-infinity constraint `8/255` in RGB pixel space, preserving `[0, 1]` inputs. Attack generation uses model decisions or predictions rather than ground-truth task labels. Ground truth is used in evaluation to measure actual error. The first training stage's task-directed PGD is distinct: it uses the training labels.

| Attack | CLI | Targets | Access |
|---|---|---|---|
| Square Attack | `square` | `router`, `fused`, `policy` | Native scores or the corrected joint prediction-change/release margin for policy attacks |
| HopSkipJump | `hopskipjump` | `router`, `fused`, `policy` | Hard native decisions or binary released-prediction-change outcome |
| Transfer PGD | `transfer_pgd` | `router`, `fused` | Independent surrogate acquired from 2,000 reserved images; no further target queries during PGD generation |
| Adaptive white-box PGD | `adaptive_pgd` | `policy` | Gradients through predictor, deterministic audits, auxiliary heads, and current policy branch |

A router attack succeeds if the dominant expert changes. A fused attack succeeds if at least one native predicted label changes. A policy attack succeeds if an image with clean automatic release remains automatically released after perturbation with a different predicted label vector. Clean-deferred images remain unchanged and ineligible, with zero attack queries. Prediction change is not equivalent to error against ground truth.

Adaptive PGD optimizes a combination of prediction-change loss, corrected joint margin, and release penalty. Candidate selection prioritizes exact attack success and then the corrected margin. Policy-aware transfer is not implemented. Direct-query costs, underlying forward evaluations, gradient evaluations, and shared surrogate acquisition costs are recorded separately.

### Step 1 — Generate the required queues

```bash
for phase in clean primary ablations adaptive; do
  python -m robustify.jobs --config "$CONFIG" generate --phase "$phase" || exit 1
done
```

| Phase | Configurations | Required jobs |
|---|---|---:|
| `clean` | 2 datasets × 4 variants | 8 |
| `primary` | 2 datasets × Baseline/Full × 3 attack families × 2 native targets × 5 seeds | 120 |
| `ablations` | 2 datasets × AT/Sentinel × 3 attack families × 2 native targets × 5 seeds | 120 |
| `adaptive` | 2 datasets × Sentinel/Full × 3 policy attacks × 5 seeds | 60 |
| **Total** | | **308** |

Each final run processes the fixed 1,000-image cohort for its dataset. The optional `sensitivity` queue is not part of the reported primary experiment. If used, keep its outputs separate and report its actual completed settings independently.

### Step 2 — Dry-run a queue

Use an actual available GPU ID. If you previously masked GPUs for training, remove that mask before using `jobs.worker`; it sets `CUDA_VISIBLE_DEVICES` for each subprocess itself.

```bash
unset CUDA_VISIBLE_DEVICES
python -m robustify.jobs --config "$CONFIG" worker \
    --jobs "$ROBUST_OUTPUT_DIR/jobs/primary.json" \
    --index 0 --workers 1 --gpu 0 --dry-run
```

Review the generated commands before running long experiments. Dry-run prints commands only; it does not execute attacks.

### Step 3 — Execute and audit the queues

A complete single-GPU workflow is:

```bash
set -e
set -o pipefail
for phase in clean primary ablations adaptive; do
  python -u -m robustify.jobs --config "$CONFIG" worker \
      --jobs "$ROBUST_OUTPUT_DIR/jobs/$phase.json" \
      --index 0 --workers 1 --gpu 0 \
      2>&1 | tee "$ROBUST_OUTPUT_DIR/logs/${phase}_gpu0.log"
  python -m robustify.jobs --config "$CONFIG" audit \
      --jobs "$ROBUST_OUTPUT_DIR/jobs/$phase.json"
done
```

For long-running work, use a persistent server terminal such as `tmux`. Create a session with `tmux new -s router_sentinel`, activate the environment and export the same variables inside that session, then run the loop. Detach with `Ctrl-b` followed by `d`; reattach with `tmux attach -t router_sentinel`. Monitor with `tail -f` on the active phase log.

### Optional — Two-GPU queue execution

For one phase, assign disjoint queue positions to two available GPUs. Example below uses GPU 0 and GPU 2; change these IDs to the actual allocation. Do not launch this concurrently with the single-worker loop for the same queue.

```bash
phase=primary
python -u -m robustify.jobs --config "$CONFIG" worker \
    --jobs "$ROBUST_OUTPUT_DIR/jobs/$phase.json" \
    --index 0 --workers 2 --gpu 0 > "$ROBUST_OUTPUT_DIR/logs/${phase}_gpu0.log" 2>&1 &
pid0=$!
python -u -m robustify.jobs --config "$CONFIG" worker \
    --jobs "$ROBUST_OUTPUT_DIR/jobs/$phase.json" \
    --index 1 --workers 2 --gpu 2 > "$ROBUST_OUTPUT_DIR/logs/${phase}_gpu2.log" 2>&1 &
pid2=$!
status0=0; status2=0
wait "$pid0" || status0=$?
wait "$pid2" || status2=$?
test "$status0" -eq 0 && test "$status2" -eq 0 && \
python -m robustify.jobs --config "$CONFIG" audit \
    --jobs "$ROBUST_OUTPUT_DIR/jobs/$phase.json"
```

Proceed to the next phase only when both workers finish and the audit succeeds. For safe changes in GPU assignments, let active jobs finish, validate their outputs, stop the old queue launchers, and resume the remaining work with non-overlapping worker assignments. The supplied historical GPU handoff/consolidation utilities are specific to their recorded server sessions; do not run them blindly on a new machine. Mixed GPU runtimes are not a controlled cross-platform efficiency benchmark.

### Optional — Execute one full evaluation condition

The direct evaluator CLI is useful for a targeted condition, or to diagnose a missing queue artifact after the queue stops. It uses the full cohort unless `--smoke` is specified.

```bash
python -m robustify.evaluate --config "$CONFIG" --dataset bdd100k \
    --variant full --train-seed 42 --attack square --target fused \
    --seed 42 --device cuda:0
```

The configuration supplies epsilon, query budget and PGD defaults. Do not override them for a production result. `--limit` is accepted only with `--smoke`. The supported attack identifiers are listed above; clean evaluation uses `--attack clean --target fused`.

### Step 4 — Resume and verify completion

Re-run the same worker command to resume. It skips valid completed results, checks the expected identities, metadata, model/configuration/source hashes, and query-prefix inventory, and quarantines incomplete artifacts in `failed_artifacts/` before restarting their job. This is job-level resume, not a promise of per-image recovery inside every reference attack run.

```bash
for phase in clean primary ablations adaptive; do
  python -m robustify.jobs --config "$CONFIG" audit \
      --jobs "$ROBUST_OUTPUT_DIR/jobs/$phase.json" || exit 1
done
```

The audits should report 8, 120, 120 and 60 completed jobs, respectively, and no missing or invalid results. Each completed run has a `.npz` file and JSON metadata. Direct-query snapshots in `query_budgets/` are prefixes of the parent trajectory, not additional independent experiments. Preserve the surrogate banks, checkpoints, raw outputs and all audit records.

## 10. Generate reports and manuscript figures

Run the reporting stage only after all four required queue audits pass. The expected seed set and paired cohort are checked by the reporting code, but this does not replace the required job-completion audits.

```bash
python -m robustify.report --config "$CONFIG"
```

Use the released `report` settings (5,000 paired bootstrap replicates for the reported experiment). A changed bootstrap seed or replicate count constitutes a different statistical report; keep the original settings for reproduction.

The output directory contains:

| File under `results/report/` | Description |
|---|---|
| `tables/metrics_summary.csv` | Point estimates, seed variability and confidence intervals |
| `tables/per_run_metrics.csv` | Metrics for each raw evaluation run |
| `tables/paired_model_contrasts.csv` | Matched Baseline/Full differences with paired intervals |
| `tables/risk_coverage_curves.csv` | Ranking-based risk–coverage diagnostics |
| `tables/metric_warnings.csv` | Undefined or partially observable metrics |
| `tables/compute_costs.csv` | Endpoint, forward, gradient and acquisition counts and elapsed time |
| `tables/query_budget_*.csv` | Query-prefix summaries and related diagnostics when present |
| `methods.json` | Metric denominators, seeds, bootstrap, provenance-related reporting settings |
| `figures/` | PDF and PNG report plots, including task/coverage, error/coverage, routing attribution and query-budget diagnostics |

### Manuscript-specific figure generation

The generic `robustify.report` plots are distinct from the final manuscript's compact four-panel Figure 1. Use the manuscript asset-generation script from the release (if included) or implement a plotting-only script reading the report CSV files. Never redraw experimental curves or confidence intervals from a screenshot or image-generation tool.

For `reference_robustness.pdf`, use these source metrics from `metrics_summary.csv`, selecting training seed 42, epsilon 8/255, the primary evaluation settings, and the exact attack/target group. Require one matching row per point or bar. Use the original `mean`, `ci_low`, and `ci_high` fields; keep asymmetric intervals.

| Panels | Rows and metrics |
|---|---|
| (a) BDD100K, (b) nuImages | Baseline and Full, `task/adv/native/macro_f1` for Square, HopSkipJump and transfer PGD, each with router and fused targets |
| (c) BDD100K, (d) nuImages | Full, Square router only; `attribution/route_only_degradation/macro_f1`, `attribution/feature_expert_degradation/macro_f1`, `attribution/full_degradation/macro_f1`, `attribution/routing_recovery/macro_f1` |

Convert attribution metrics and their interval bounds from fractions to percentage points by multiplying by 100. Do not multiply the native macro-F1 panels. Use a white background, black axis text, contrasting colors, readable fonts, and vector PDF output. Recheck all values against the manuscript tables. For Figures 2–4, use the matched policy-action outputs and the audited hardware CSV summaries described in Section 15. Use repetition means consistently; distinguish pooled percentiles from averages of repetition estimates. Preserve the plotting code, CSV sources and figure filenames.

## 11. Predict on an individual image

After training and calibration, run observed-image inference with either Full or Sentinel:

```bash
python -m robustify.predict --config "$CONFIG" \
    --dataset bdd100k --mode full --seed 42 \
    --image /absolute/path/to/image.jpg --device cuda:0
```

For nuImages change `--dataset nuimages`. CPU inference is also supported through `--device cpu`. The CLI loads the original model input-size configuration, resizes and center-crops the image, converts it to RGB pixel tensors, and outputs a JSON record. The record includes the action, automatic-release flag, class probabilities and predictions (null for withheld outputs), adversarial-state score, and estimated native and cautious prediction-error risks. The CLI does not need a clean image, attack label, or ground-truth prediction.

## 12. Prepare embedded deployment assets

The embedded evaluation replays the same saved FP32 tensors on the GPU reference and Jetson platforms. It does not generate adversarial examples onboard. Use the original complete deployment package rather than the smaller offline analysis archive.

### Required package structure

```text
router_sentinel_deployment/
├── jetson/
│   ├── pilot_router_sentinel.py
│   ├── run_router_sentinel_inference.py
│   └── benchmark_router_sentinel.py
├── models/<dataset>/<variant>/
│   ├── model.onnx
│   ├── manifest.json
│   └── calibration.json                # Sentinel and Full only
├── reference/<dataset>/<variant>/
│   ├── clean.npz
│   └── clean.json
├── packs/<dataset>/
│   ├── clean/
│   │   ├── pixels.npy
│   │   ├── image_ids.npy
│   │   ├── labels.npy
│   │   └── manifest.json
│   ├── adversarial_subset.json
│   └── adversarial/<variant>__<attack>__<target>__seed42/
│       ├── pixels.npy
│       ├── source_indices.npy
│       ├── image_ids.npy
│       ├── labels.npy
│       ├── manifest.json
│       ├── progress.json
│       ├── reference_clean/            # Named .npy outputs
│       └── reference_adv/              # Named .npy outputs
├── logs/                               # Generated
└── results/                            # Generated
```

There are eight exported models, four variants per dataset. The runner obtains named output tensors from each model manifest, verifies model and pack checksums, and matches image identities and label vectors against reference outputs. The expected clean tensors have shape `[1000, 3, 224, 224]`. Each adversarial pack has 200 fixed test images and corresponding source indices into the clean pack. Retain all unsuccessful attacks and clean-deferred inputs.

The eleven attack configurations per dataset are:

| Variant | Attack | Target(s) |
|---|---|---|
| Baseline | Square | Router, fused |
| Baseline | HopSkipJump | Router |
| Baseline | Transfer PGD | Fused |
| Full | Square | Router, fused, policy |
| Full | HopSkipJump | Router, policy |
| Full | Transfer PGD | Fused |
| Full | Adaptive PGD | Policy |

With the original production export and pack tools, export the eight models with ONNX opset 17 and FP32 input/output semantics. The deployed graphs must reproduce native predictions, and Sentinel/Full must also preserve the calibrated auxiliary outputs and exact policy decisions. Disable TF32 when computing fresh matched GPU reference outputs. Keep named tensors, output dtypes, per-image eligibility, model/calibration hashes and pack provenance consistent with the original runner. Prepare the fixed 200-image subsets using the released manifests. Preserve the original surrogate caches read-only when preparing packs. Keep pilot and production artifacts in separate directories.

**Prerequisite boundary:** the server exporter and pack-generation CLI are not present in the supplied materials. If the original complete deployment package is available, no export or attack regeneration is needed. Otherwise obtain those original scripts, manifests, and exact inputs before attempting a faithful rerun; do not fabricate replacement packs or manifests to satisfy the runner.

Transfer the complete deployment directory to the Jetson, including its manifests and all model/pixel bytes. For example, from a server with SSH access to the board:

```bash
rsync -av /absolute/path/to/router_sentinel_deployment/ \
    USER@JETSON_HOST:~/router_sentinel_deployment/
```

Replace `USER` and `JETSON_HOST` with the board's actual login and hostname. Verify any published SHA-256 inventory after copying. Keep a read-only copy of the original deployment package and work in a separate directory for each new inference environment or protocol.

## 13. Run matched inference on Jetson

### Step 1 — Establish the environment

The reported embedded execution used the following environment.

| Component | Recorded value |
|---|---|
| Board | NVIDIA Jetson Orin Nano Developer Kit (8 GB) |
| OS / architecture | Ubuntu 24.04.5 LTS / AArch64 |
| L4T | R39.2.2 |
| Python | 3.12.3 |
| NumPy | 1.26.4 |
| ONNX Runtime | `1.28.0+reachy.jp72.cu132.sm87` |
| Production power mode | 15 W (mode 0 on the recorded board) |
| CUDA/cuDNN post-run inventory | CUDA runtime 13.2.86 / cuDNN 9.20.0.46 |
| Production execution provider | CUDAExecutionProvider; TF32 and CPU fallback disabled |
| Batch / ONNX Runtime threads | 1 / intra-op 2, inter-op 1 |

The CUDA/cuDNN versions were recorded in the post-run software inventory, not an exhaustive pre-run inventory. The production clock-status command lacked root permission; fixed clock frequencies were not verified.

On Jetson use a compatible AArch64 ONNX Runtime GPU build for the installed JetPack/L4T/CUDA/cuDNN stack. The original wheel or its reproducible build instructions are required to match the recorded ORT build exactly. A generic CPU `onnxruntime` wheel or an x86 CUDA wheel is not a substitute. Do not install multiple conflicting ONNX Runtime wheels in the same environment.

```bash
cd ~/router_sentinel_deployment
python3 -m venv ~/csa_jetson_env  # Skip creation if the matching environment exists
source ~/csa_jetson_env/bin/activate
python -m pip install numpy==1.26.4
# If needed, install the original compatible GPU wheel using its actual path:
# python -m pip install /absolute/path/to/original_onnxruntime_gpu_aarch64.whl
python - <<'PY'
import platform, numpy as np, onnxruntime as ort
print(platform.machine(), platform.python_version())
print('NumPy:', np.__version__)
print('ORT:', ort.__version__)
print('Providers:', ort.get_available_providers())
assert 'CUDAExecutionProvider' in ort.get_available_providers()
PY
```

Capture the environment before new measurements. Check the intended power mode using the board's documentation and permissions; do not assume power-mode identifiers are identical across devices.

```bash
mkdir -p logs
cat /etc/os-release > logs/os_release.txt
cat /etc/nv_tegra_release > logs/l4t_release.txt
uname -a > logs/kernel.txt
python -m pip freeze > logs/pip_freeze.txt
nvpmodel -q --verbose > logs/power_mode.txt 2>&1
jetson_clocks --show > logs/clocks.txt 2>&1 || true
free -h
df -h .
```

Record any failed clock queries rather than claiming fixed clocks. Do not alter thermal, clock or power settings during measurement.

### Step 2 — Run the parity and CUDA profiling pilot

```bash
set -o pipefail
python -u jetson/pilot_router_sentinel.py 2>&1 | tee logs/jetson_pilot.log
```

The pilot tests eight models on 40 clean and 12 adversarial cases and writes `logs/jetson_pilot_summary.json` plus provider profiling traces. Inspect the CUDA node execution events and CPU operator assignments. Continuous comparison uses `atol=2e-5` and `rtol=2e-4`. Also examine hard routing, native labels, policy actions and released labels. The pilot allows graph assignment to CPU for diagnostic profiling; production sessions explicitly disable CPU fallback. A successful process exit does not replace reviewing the numerical and provider reports.

### Step 3 — Execute the full matched inference suite

```bash
python -u jetson/run_router_sentinel_inference.py \
    2>&1 | tee logs/jetson_inference.log
```

The expected suite comprises 30 configurations and 12,400 matched model-input cases:

- 2 datasets × 4 variants × 1,000 clean inputs = 8,000 cases.
- 2 datasets × 11 attack configurations × 200 adversarial inputs = 4,400 cases.

The board runner acquires an exclusive output lock, verifies the original manifests and hashes, and reuses a completed condition only after checking its provenance, output hash and identities. On restart use the identical environment and package. If a changed environment invalidates existing provenance, use a new deployment copy/output directory.

To diagnose one variant without running all 30 configurations:

```bash
python -u jetson/run_router_sentinel_inference.py \
    --dataset bdd100k --variant full
```

Do not start this command concurrently with another instance using the same output directory. A filtered run writes a suffixed suite summary; the full run writes `results/jetson_inference/suite_summary.json`. Each condition contains `outputs.npz` and `summary.json`. The runner's inference-loop wall time includes data checking/copying and collection and is **not** benchmark host latency.

## 14. Measure latency, throughput, and energy

The benchmark uses separate inference sessions and telemetry. It does not change model parameters, generate attacks, or modify the inference outputs. Production measurements used a session-loaded idle window of 10 seconds, a 10-second warm-up, and a timed window of approximately 20–21 seconds. A sequential 200-image buffer is cycled as needed. Batch size is one.

### Step 1 — Check telemetry in a bounded benchmark

```bash
command -v tegrastats
python -u jetson/benchmark_router_sentinel.py --pilot \
    2>&1 | tee logs/jetson_benchmark_pilot.log
```

The pilot is clean-only and evaluates BDD100K Baseline and Full once. Verify that `VDD_IN` samples are valid, telemetry brackets the measurement window, and the run completes without sampling gaps exceeding 0.5 seconds. The production benchmark uses the actual telemetry parser preserved in the reproducibility bundle. Do not substitute an earlier parser that cannot read the board's power format.

### Step 2 — Run the production benchmark

```bash
python -u jetson/benchmark_router_sentinel.py \
    --include-adversarial --repetitions 3 \
    2>&1 | tee logs/jetson_benchmark_production.log
```

This produces 90 repetitions (30 configurations × 3). Omitting `--include-adversarial` benchmarks only the eight clean configurations. Avoid competing GPU jobs and changing power or frequency settings during production runs. The benchmark writes a new timestamped directory for each invocation.

```text
results/jetson_benchmark/production_/<timestamp>/
    power_mode.txt
    clocks.txt
    suite_summary.json
    <dataset>/<variant>/<condition>/rep1/
        summary.json
        latency_ms.npy
        tegrastats.log
        tegrastats.csv
    ...
```

Check `suite_summary.json` for `completed: true` and 90 repetition records. The original production experiment recorded 22,103 timed inferences. A new measurement may produce a different number because windows are fixed-duration rather than fixed-inference-count.

### Measurement definitions

| Quantity | Definition |
|---|---|
| Mean / p95 host latency | Elapsed `session.run` time, including input and output transfers; excludes graph loading, preprocessing and metric calculation |
| Throughput | Number of completed timed inferences divided by elapsed measurement window; includes loop overhead |
| Gross module energy | Trapezoidal integration of `VDD_IN` power over the timed window |
| Idle-subtracted module energy | Gross energy minus session-loaded idle mean power multiplied by the timed window duration |
| Energy per image | Corresponding window energy divided by completed inferences |
| Peak system RAM | Peak sampled whole-system RAM usage during the measurement window |

Neither energy measurement isolates GPU-only energy. The original fast variants processed all 200 image identities in each window; Sentinel/Full processed approximately the first 137–138. The results characterize fixed-duration windows rather than balanced per-image timings. Report repetition means, pooled p95 and the corresponding provenance separately. Cross-platform prediction agreement is not a matched comparison of server and embedded latency/energy.

## 15. Verify archived embedded results offline

This workflow reproduces the reported analysis from recorded artifacts without GPU inference, original ONNX bytes, or pixels. The supplied `router_sentinel_reproducibility_bundle.zip` contains the original raw-output archives, board scripts, and consolidated analysis archive. Use the actual release filename if it differs.

### Step 1 — Extract the original bundle into a fresh directory

```bash
mkdir -p ~/router_sentinel_offline
cd ~/router_sentinel_offline
unzip /absolute/path/to/router_sentinel_reproducibility_bundle.zip
mkdir -p board_outputs
tar -xzf raw/jetson_inference_analysis.tar.gz -C board_outputs
tar -xzf raw/jetson_hardware_results.tar.gz -C board_outputs
mkdir -p board_outputs/jetson
cp jetson/*.py board_outputs/jetson/
```

Keep the original archives unchanged. `board_outputs/results/jetson_inference/` contains the 30 recorded inference conditions. `board_outputs/reference/` and `board_outputs/packs/` contain matched references, manifests, IDs and labels. `board_outputs/results/jetson_benchmark/production_/20261204_202416/` contains the original 90 production repetitions. Model manifests and calibrations are included where required for analysis; model bytes and pixel tensors are omitted.

### Step 2 — Extract analysis scripts and install analysis dependencies

Use the reference Python environment or an independent CPU environment with the pinned NumPy, pandas, SciPy and scikit-learn versions.

```bash
unzip analysis/router_sentinel_embedded_evaluation_results.zip -d analysis/extracted
mkdir -p analysis/recomputed_inference
unzip analysis/extracted/inference/router_sentinel_inference_analysis_results.zip \
    -d analysis/recomputed_inference
```

The inference analysis script writes its CSV files beside `analyze.py`. Extract to a new directory so the original supplied analysis remains available in the unchanged ZIP.

### Step 3 — Recompute cross-platform inference metrics

```bash
python analysis/recomputed_inference/analyze.py "$PWD/board_outputs"
```

The script verifies the available output, reference and pack hashes and reconstructs:

- `metrics.csv` — native and policy metrics for matched platform/state/configuration rows.
- `attacks.csv` — attack success with fixed reference eligibility and local platform eligibility, plus detection diagnostics.
- `parity.csv` — continuous output agreement and hard decision agreement.
- `mismatches.csv` — all recorded discrete output discrepancies, with image identities and relevant routing or policy values.

Expected archived counts are 12,400 cases, 104 metric rows, 44 attack rows, and 16 discrepant model-input cases. Agreement of all discrete outputs is 12,384/12,400 (99.871%). The analysis is offline verification of available evidence, not a rerun of the original models or attacks.

### Step 4 — Independently reconstruct hardware measurements

```bash
python analysis/extracted/hardware/audit_hardware.py \
    raw/jetson_hardware_results.tar.gz \
    raw/jetson_inference_analysis.tar.gz \
    analysis/recomputed_hardware
```

This uses the original production measurement directory; pilot runs are excluded. It generates `hardware_repetitions.csv`, `hardware_configurations.csv`, `hardware_clean.csv`, `adversarial_hardware_contrasts.csv`, and `audit.json`. Verify the original configuration/repetition counts and the source archive checksums. Compare the recomputed values to the supplied summary files before generating manuscript tables or figures. If analyzing a new benchmark archive, the supplied audit script may require an explicit update for its production timestamp and expected inventory; do not replace original results.

## 16. Interpret results

### Predictive and selective inference metrics

Let `N` denote all evaluated images, `A_i` indicate automatic release, and `e_i` indicate an incorrect selected multi-label vector (at least one label differs from ground truth).

| Metric | Definition |
|---|---|
| Macro F1, mAP, macro AUROC | Native predictions over all test images, with the fixed class set |
| Automatic coverage (C) | `sum(A_i) / N` |
| Erroneous automatic release (EAR) | `sum(A_i * e_i) / N` |
| Correct automatic throughput (CAT) | `sum(A_i * (1 - e_i)) / N` |
| Selective exact-match error | `sum(A_i * e_i) / sum(A_i)`; undefined if no prediction is released |
| Detector AUROC/AP | Paired clean and attacked observations, positive only when L-infinity perturbation exceeds `1e-7` |
| Prediction-error AUROC/AP/Brier | Error-estimator discrimination and probability error against actual candidate prediction error |
| Policy ASR | Successful released-prediction changes divided by the clean-eligible images |

By definition, `coverage = EAR + CAT`. Rates are fractions in machine-readable outputs unless explicitly labeled otherwise. Multiply by 100 when presenting percentages. CAT is a fraction of correct automatic predictions, not hardware throughput in images/second. Lower EAR alone does not establish improved predictive accuracy; examine coverage and CAT together. Compare native and selected predictions on the same automatically released subset to isolate cautious routing from withholding effects. Internal candidates for deferred inputs can support diagnostics but never receive automatic correctness credit.

### Controlled routing attribution

The reference evaluator recombines clean and adversarial feature/expert representations and routing distributions. `CC` is clean/clean, `CA` uses clean features with adversarial routing, `AC` uses adversarial features with clean routing, and `AA` is adversarial/adversarial. For macro F1, route-only degradation is `CC - CA`, combined feature/expert degradation is `CC - AC`, full degradation is `CC - AA`, and clean-route recovery is `AC - AA`. The interventions distinguish routing from combined encoder/expert effects; their contributions need not be additive.

### Statistical interpretation

The paired bootstrap resamples image identities jointly across clean/adversarial pairs, compared models and the fixed observed attack seeds. The 95% confidence intervals characterize sampling uncertainty conditional on the trained checkpoints and observed attack seeds. Seed variability across attack runs does not measure independent model-training variability. Undefined metrics must remain undefined, not replaced with zero. Query-budget snapshots share their original trajectory and must not be counted as independent runs. Risk–coverage curves are descriptive rankings of fixed candidate outputs, not recalibrated policies. Decision costs are evaluated only if explicitly configured.

### Selected reported results (sanity checks, not guaranteed reproduction targets)

| Result | BDD100K | nuImages |
|---|---:|---:|
| Clean native macro F1, Baseline → Full | 0.822 → 0.819 | 0.795 → 0.758 |
| Fused-targeted Square EAR, Baseline → Full | 87.0% → 43.8% | 88.8% → 49.2% |
| Fused-targeted Square CAT, Baseline → Full | 13.0% → 36.8% | 11.2% → 12.9% |
| Adaptive white-box policy PGD ASR against Full | 100% | 100% |
| Mean clean embedded host latency, Baseline → Full | 49.36 → 145.26 ms | 49.23 → 145.20 ms |
| Mean clean embedded throughput, Baseline → Full | 20.25 → 6.88 images/s | 20.30 → 6.89 images/s |

Under fused-targeted Square Attack, BDD100K macro F1 improves from 0.5773 to 0.7574; nuImages shows no corresponding meaningful macro-F1 gain. Under adaptive policy PGD, Full remains vulnerable to changes that preserve automatic release. Embedded replay preserves the principal task and release metrics, with 14 routing discrepancies near ties and two clean Sentinel policy-action discrepancies in BDD100K due to numerical threshold sensitivity. Keep these observed discrepancies in any reproduced analysis.

The contribution is an empirical framework for jointly assessing prediction robustness and automatic-release reliability, not a formal robustness certificate or proof of autonomous-driving system safety. Results are specific to the evaluated architecture, checkpoints, threat models, cohorts and hardware. Operational deployment requires separate validation of timing requirements, external review, perception pipelines and downstream decisions.

## 17. Troubleshooting and reproducibility checklist

| Symptom | Recommended action |
|---|---|
| `Controlled evaluation framework is missing` | Set `ROBUST_EVAL_ROOT` to the checkout containing `revision/adapters.py` before import. |
| A different `revision` package is imported | Use the correct external checkout in a clean Python process. |
| Missing image paths | Inspect `results/audits/*_image_paths.json`; correct the dataset layout using the original resolver, then validate again. |
| Changed checkpoint, split, configuration or source hash | Restore the exact original assets for resume or use a new output directory. Do not disable checks. |
| Incomplete training folder | Preserve its files and failure record; optimizer-state resume is unavailable. Restart in a fresh output location. |
| Worker stopped mid-run | Stop duplicate workers, resume the same queue, and audit. The worker preserves incomplete artifacts before rerunning. |
| Report shows missing seed group | Check the required queue audit; do not compute final intervals from a partial suite. |
| Policy attack records zero queries | Check clean eligibility; clean-deferred inputs correctly remain ineligible. |
| CUDA unavailable | Check driver, CUDA-enabled PyTorch/ORT build, GPU allocation and visible device IDs. |
| Jetson CPU fallback or provider failure | Use a compatible GPU build and inspect the pilot provider profile; do not silently benchmark on CPU. |
| Jetson pack checksum mismatch | Retrieve the original complete pack and manifests, verify transfer integrity, and retry. |
| Jetson `VDD_IN` parse or sampling error | Inspect raw telemetry, use the actual production benchmark parser, and repeat the failed measurement in a new run directory. |
| New result differs from the publication | Preserve the new result, inspect provenance and numerical/environment differences, and report them. Do not edit outputs to match publication values. |

Before reporting a reproduction, retain the following:

- [ ] Exact code revision and external framework revision, original base checkpoint hashes, original production configuration and software versions.
- [ ] Dataset metadata and split manifests, fixed evaluation identity order, and successful path checks.
- [ ] Four completed defense checkpoints, histories, frozen-state checks and corresponding calibrations.
- [ ] All four queue audits totaling 308 required runs, per-image results, query prefixes, attack seeds and surrogate acquisition records.
- [ ] Original report inputs, bootstrap settings, metrics, and numerical plotting scripts.
- [ ] Eight ONNX model manifests and corresponding deployment assets; exact saved FP32 tensors, reference outputs and eligibility flags for the 22 adversarial packs.
- [ ] Matched board outputs, all numerical discrepancies, latency arrays, raw telemetry, environment observations, and 90 production repetition summaries.
- [ ] Archived analyses and SHA-256 inventory; distinguish archived observations from newly generated files.

For a GitHub release, keep large checkpoints, packs, and raw artifacts in suitable release storage rather than committing unlicensed images or large generated caches directly. Publish their checksums and access instructions. Include the exact production configuration, original external framework revision, exporter/pack-generation scripts, manuscript plot-generation scripts, and the complete deployment package or its access instructions. Use the original recorded validation and execution documents for historical context; do not mistake the November smoke-validation status for the final experiment status.

## 18. Citation, funding, and licensing

If you use this project, please cite the Router-Sentinel manuscript and the corresponding CSA-GMoE baseline and controlled adversarial evaluation papers.

```bibtex
@unpublished{badjie2026routersentinel,
  title = {Router-Sentinel: A Selective Inference Framework for
           Adversarially Perturbed Mixture-of-Experts Models with
           Embedded Hardware Evaluation},
  author = {Badjie, Bakary and Cec{\'i}lio, Jos{\'e} and Casimiro, Ant{\'o}nio},
  year = {2026},
  note = {Manuscript}
}
```

Update the citation with the actual publication year, venue, DOI or preprint URL when available. The project builds on CSA-GMoE and the prior controlled evaluation of adversarial degradation in routed mixture-of-experts models. Cite the original datasets and attack methods as described in the manuscript.

This work was supported by the Fundação para a Ciência e a Tecnologia under Ph.D. grant 2023.02832.BD and through LASIGE, UID/00408/2025 ([DOI](https://doi.org/10.54499/UID/00408/2025)).

The code, checkpoints and external dependencies must be used under their applicable licenses. Consult the repository's `LICENSE` file once the authors specify the release license. No new license or dataset redistribution permission is granted by this README. Obtain BDD100K and nuImages from their official sources and follow their usage conditions.
