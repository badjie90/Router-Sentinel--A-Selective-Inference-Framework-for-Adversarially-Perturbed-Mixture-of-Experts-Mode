# Execution validation

Validation completed on 11 November 2026 in the `bbadjie-base` environment. Real-image checks used GPU 2, an NVIDIA A30 with 24 GB memory, and PyTorch 2.8.0 with CUDA 12.8. The checks establish that the bounded workflow executes. They do not measure defense effectiveness or guarantee completion of every long-running job.

## Completed checks

| Check | Observed result |
| --- | --- |
| Automated tests | 44 passed |
| Python compilation and shell syntax | Passed |
| Selected image paths | 12,536 per dataset, with no missing or ambiguous paths |
| Smoke training and calibration | `full` and `sentinel` completed for both datasets |
| Frozen state | Recomputed frozen-parameter and buffer hashes matched all four checkpoints |
| Evaluation artifacts | 26 complete raw runs and 12 query-prefix artifacts, with valid SHA-256 hashes |
| Perturbation bound | Maximum recorded L-infinity distance 0.03137257695, within float32 tolerance of 8/255 |
| Query accounting | At most four endpoint queries per direct smoke attack |
| Controlled reconstruction | CC and AA reconstruction errors were zero |
| Reporting | 12 CSV tables and four figures, each in PDF and PNG |
| Background execution | Main smoke job and all three worker dry runs returned exit code 0 |
| Additional policy validation | Both datasets passed eligible attack, gradient, and prediction-output checks |

Training used one image, one epoch, and one PGD step per stage. Calibration used one image from each calibration partition. Each evaluation command used one test image. Transfer surrogate fitting used four acquisition images and one epoch. The report used eight bootstrap replicates. These settings test execution only.

The BDD100K test image received `review`, and its policy attacks correctly recorded zero queries because no prediction was released. The nuImages test image exercised the eligible attack branch. The additional diagnostic used one policy-calibration image per dataset. Both received automatic predictions under their saved calibration, without threshold overrides. Square and HopSkipJump each used four queries. Adaptive PGD performed two backward evaluations and four endpoint forward evaluations per dataset.

Observed-image output checks covered `accept`, `cautious_route`, and `review` on real images. Review returned null predictions and probabilities. The automated policy tests also cover rejection. No deferred decision receives correctness credit.

## Evidence

- `results/audits/preflight.json` records input and framework checksums.
- `results/logs/preflight_validation.log` records the 44 passing automated tests.
- `results/audits/bdd100k_image_paths.json` and `nuimages_image_paths.json` record image-path checks.
- `results/smoke/models/` contains the four bounded checkpoints and their calibrations.
- `results/smoke/raw_runs/` and `results/smoke/query_budgets/` contain bounded evaluation artifacts.
- `results/smoke/policy_path_validation.json` records the additional eligible-policy checks.
- `results/smoke/report/methods.json` records report settings and metric definitions.
- `results/logs/csa_robust_validation.log.exitcode` and `csa_robust_policy_validation.log.exitcode` both contain `0`.
- The three files matching `results/logs/csa_validation_dry_primary_gpu*.log.exitcode` each contain `0`. These workers printed commands without running the full queue.

## Full experiment status

Full defense training and final attack queues have not run. There are no final `results/models/` or `results/raw_runs/` outputs at validation completion. Smoke artifacts remain under `results/smoke/` and cannot satisfy the final queue audits.

Run the full experiment with [RUNBOOK.md](../RUNBOOK.md). The default protocol uses 8,000 defense-training images per dataset, the fixed 1,000-image test cohorts, five attack or surrogate seeds, and 308 required evaluation jobs. Optional sensitivity settings add 360 jobs. Statistical or scientific conclusions require those completed results.
