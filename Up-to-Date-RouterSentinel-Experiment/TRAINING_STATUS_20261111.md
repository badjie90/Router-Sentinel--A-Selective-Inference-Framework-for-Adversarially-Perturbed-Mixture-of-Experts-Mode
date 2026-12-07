# Training status on 11 November 2026

Both final nuImages variants completed training and calibration. CPU verification loaded both checkpoints, checked their configuration and split provenance, recomputed frozen-state hashes, and verified calibration checksums. Both used 8,000 training images, 512 selection images, and separate 512-image score and policy calibration partitions. The verification record is `results/audits/nuimages_training_verified.json`.

The nuImages shell launcher exited with code 1 after saving its final calibration because the script was edited while that shell was running. Bash resumed reading the changed file at an old offset and encountered an unset `TRAIN_LOCK` variable. This is a launcher error. The saved nuImages models and calibrations passed independent verification. The original log and exit code remain unchanged.

The current launcher passed a bounded test with two concurrent invocations and stub training commands. It serialized both complete workflows and returned code 0 for both. No GPU training ran in that test.

The BDD100K job remains active. Its full model and calibration have completed, and its sentinel detector and risk heads are still training. The running shell is left untouched. It may encounter the same launcher error after completing its training loop.

The detached `csa_robust_training_check` session waits for `csa_robust_training` to end, then runs `scripts/02_check_training.sh`. It starts no training or attacks. After it exits, inspect

```bash
cat results/logs/csa_robust_training_check.log
cat results/logs/csa_robust_training_check.log.exitcode
```

Proceed to evaluation only if that verification returns code 0 and confirms all four checkpoints and calibrations. An absent exit-code file means verification has not finished. A failure requires inspecting its log before any further experiment starts.
