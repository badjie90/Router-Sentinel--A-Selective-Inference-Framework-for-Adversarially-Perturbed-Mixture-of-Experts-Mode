"""CSA-GMoE mitigation with observed-image detection and selective policies."""
from pathlib import Path
import os
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK_ROOT = Path(os.environ.get('ROBUST_EVAL_ROOT', str(
    PROJECT_ROOT.parents[1] / 'Revision-Adv-Evaluation-ESWA/revised_experiments'))).expanduser().resolve()
if not (FRAMEWORK_ROOT / 'revision/adapters.py').is_file():
    raise FileNotFoundError(f'Controlled evaluation framework is missing at {FRAMEWORK_ROOT}')
if str(FRAMEWORK_ROOT) not in sys.path:
    sys.path.insert(0, str(FRAMEWORK_ROOT))
