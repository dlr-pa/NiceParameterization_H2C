"""
Shared test setup.

NiceParameterization.py loads its weight and scale files at import time from the
relative path './WeightsAndScales/'. The tests therefore switch to the repository
root before the module is imported, so they can be run from any directory.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
os.chdir(REPO_ROOT)
sys.path.insert(0, str(REPO_ROOT))

import NiceParameterization as nice  # noqa: E402


@pytest.fixture(scope="session")
def nice_module():
    return nice


@pytest.fixture
def ambient_column():
    """Ambient conditions as column vectors (nr_samples, 1) for three temperatures."""
    n = 3
    return {
        "Temp_amb": np.array([[228.0], [220.0], [240.0]]),
        "pr_amb": np.full((n, 1), 30000.0),
        "RHice_amb": np.full((n, 1), 120.0),
        "numberptc": np.full((n, 1), 600e6),
        "hygrosc": np.full((n, 1), 0.5),
        "rad_dry": np.full((n, 1), 15e-9),
    }
