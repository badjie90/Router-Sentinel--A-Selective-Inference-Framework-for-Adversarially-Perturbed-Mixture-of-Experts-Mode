# GPU handoff on 22 November 2026

The approved handoff completed after the active nuImages sentinel Square router run with seed 42 finished. Its output passed the completion validator before the old queue worker stopped. The handoff returned exit code 0.

The replacement session is `csa_robust_evaluation_multi`. It runs the remaining required queues on GPUs 0 and 2. It verifies and skips completed artifacts. At the switch, 189 required jobs had completed and 119 remained, comprising 59 ablation jobs and 60 adaptive jobs. Training, seeds, cohorts, perturbation budgets, query budgets, and model weights are unchanged. The optional sensitivity queue has not been launched.

## Monitoring

```bash
cd /mnt/nvme1n1/bbadjie/SEAS/AAutonomous/Adversarial-Robustification/Revising
tmux ls
tail -f results/logs/csa_robust_evaluation_multi.log
```

The initial `Verified complete` messages validate existing results. They do not rerun those attacks. Each phase uses separate worker logs such as `results/logs/ablations_gpu0.log` and `results/logs/ablations_gpu2.log`.

The original `csa_robust_evaluation` launcher may show a nonzero exit code because the handoff intentionally stopped its queue worker after the active attack completed. Keep that historical record. Use the replacement session and its exit code to judge the resumed evaluation.

After the replacement session finishes, check

```bash
cat results/logs/csa_robust_evaluation_multi.log.exitcode
```

The value must be 0 before report generation. The replacement launcher audits each required phase before moving to the next one. Do not launch another evaluation worker alongside it for these queues.

## Execution evidence

- `results/audits/gpu_handoff_20261122T022326Z.json` records process identities, the verified last job, the planned stop, hardware inventory, and replacement command.
- `results/audits/gpu_assignment_20261122.json` preserves the completed-result inventory and planned GPU assignment of remaining jobs.
- `results/logs/csa_robust_handoff.log.exitcode` records the successful handoff with value 0.

Earlier evaluations used the NVIDIA A30 on GPU 2. Remaining work uses the NVIDIA L40S on GPU 0 and the A30 on GPU 2. Runtime measurements therefore span different hardware and shared workloads. Use query and operation counts for comparisons that should not depend on hardware. Report wall times with this execution context.
