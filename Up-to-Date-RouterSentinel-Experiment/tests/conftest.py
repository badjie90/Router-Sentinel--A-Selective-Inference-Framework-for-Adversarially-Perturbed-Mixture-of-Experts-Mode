"""Keep synthetic test outputs separate from configured experiment results."""
import pytest


@pytest.fixture(autouse=True)
def isolate_experiment_output(monkeypatch):
    # common.sh exports this for real jobs. Tests select their own tmp_path.
    monkeypatch.delenv('ROBUST_OUTPUT_DIR', raising=False)
