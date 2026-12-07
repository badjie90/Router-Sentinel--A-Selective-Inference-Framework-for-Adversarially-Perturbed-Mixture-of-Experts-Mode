# Resume the remaining experiment on GPU 0

The automatic consolidation started on 22 November 2026 at 07:26 UTC in `csa_robust_gpu0_handoff`. It continues the existing experiment from saved results. It does not retrain models or rerun completed evaluations.

## Transition

The coordinator prevents the robustification worker on GPU 2 from starting another job. Its current attack continues to completion, and the coordinator verifies the saved result. During this wait, the robustification worker on GPU 0 continues its normal work.

After the GPU 2 worker retires, the coordinator waits for the then-current GPU 0 attack to finish and verifies that result. It replaces the two-worker launcher with `csa_robust_evaluation_gpu0`. This session runs the remaining required queues on GPU 0 only and skips verified completed results.

The other experiment in `Baseline/Redesign`, running in `csa_ablations_gpu2`, is outside the coordinator's scope. Its processes are not stopped, restarted, or moved. Until the in-flight robustification attack finishes, GPU 2 still hosts that last robustification job.

## Monitor the transition

```bash
cd /mnt/nvme1n1/bbadjie/SEAS/AAutonomous/Adversarial-Robustification/Revising
tail -f results/logs/csa_robust_gpu0_handoff.log
```

The handoff log reports which current evaluation it is waiting for. GPU 0 remains productive while GPU 2 finishes its last robustification job. No manual relaunch is needed, and the tmux coordinator continues if the laptop disconnects.

After the log reports `Consolidation complete`, check

```bash
cat results/logs/csa_robust_gpu0_handoff.log.exitcode
tail -f results/logs/csa_robust_evaluation_gpu0.log
```

The handoff exit code should be 0. The new evaluation log appears only after the transition completes. Do not start duplicate workers during the transition or after it.

The old multi-GPU launcher may record a nonzero exit code from its planned retirement. Keep that historical record. Use the new GPU 0 session and its eventual exit code to assess the resumed experiment.

## Preserved results and checks

- All 192 completed NPZ/JSON pairs recorded before consolidation passed checksum checks and remained unchanged after the coordinator started.
- `results/audits/gpu0_consolidation_inventory_20261122.json` stores those checksums.
- `results/audits/gpu_consolidation_20261122T072656Z.json` records worker identities, current jobs, hardware, transition events, and the eventual replacement command.
- `results/audits/gpu0_consolidation_other_process_20261122.json` records the identity of the other experiment's worker. Its identity and running state were checked after the coordinator started.
- Six bounded CPU process-control tests passed. They cover preserving current jobs, leaving unrelated processes running, resuming paused workers after failures, and recording partial handoffs.

The configuration, model weights, cohorts, seeds, attack budgets, and required evaluation phases are unchanged. Optional sensitivity experiments remain unlaunched. Earlier and later wall times reflect different GPU assignments and shared workloads; interpret them with the execution records.
