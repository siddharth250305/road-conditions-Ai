"""Conformal prediction sets on saved probabilities. Runs without pip install.

python scripts/conformal_sets.py [--run PROBS.npz:MODEL ...] [--alpha 0.1 ...]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roadcond.conformal import conformal_main  # noqa: E402

if __name__ == "__main__":
    conformal_main()
