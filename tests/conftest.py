from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

# Keep the real data/markers.db out of the test process: app_next imports
# create_app at module load, and a schema bump would otherwise recreate the
# working database during pytest.
_TEST_DB_DIR = Path(tempfile.mkdtemp(prefix="ai_next_pytest_"))
os.environ.setdefault("MARKERS_DB_PATH", str(_TEST_DB_DIR / "markers.db"))

import config  # noqa: E402
import libdatas as ld  # noqa: E402


@pytest.fixture(scope="session")
def csv_4x20() -> np.ndarray:
    return ld._load_csv_as_array(str(config.DEFAULT_CSV))


@pytest.fixture()
def small_matrix() -> np.ndarray:
    return np.array(
        [
            [1, 2],
            [3, 4],
            [5, 6],
            [7, 8],
            [9, 10],
            [11, 12],
        ],
        dtype=int,
    )
