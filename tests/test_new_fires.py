"""
Synthetic tests for new_fires.py. They need no data.

    uv run pytest tests/test_new_fires.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from new_fires import at_threshold, bootstrap_diff, is_new  # noqa: E402


def test_new_means_zero_hotspots_and_missing_history_is_not_new():
    df = pd.DataFrame({"focos_7d": [0, 1, 12, np.nan]})
    assert is_new(df).tolist() == [True, False, False, False]


def test_precision_and_recall_at_threshold():
    r = at_threshold([1, 1, 0, 0], [0.9, 0.2, 0.5, 0.1], 0.5)
    assert (r["alerts"], r["precision"], r["recall"]) == (2, 0.5, 0.5)


def test_no_alerts_has_no_precision():
    r = at_threshold([1, 0], [0.1, 0.1], 0.5)
    assert (r["alerts"], r["precision"], r["recall"]) == (0, None, 0.0)


def test_bootstrap_interval_sees_a_real_difference_and_not_a_fake_one():
    rng = np.random.default_rng(0)
    dates = np.repeat(pd.date_range("2024-01-01", periods=140), 10)
    y = rng.random(len(dates)) < 0.2
    good, noise = y + rng.normal(0, 0.5, len(y)), rng.random(len(y))
    lo, hi = bootstrap_diff(dates, y, good, noise, n=50)
    assert 0 < lo < hi
    assert bootstrap_diff(dates, y, good, good, n=50) == (0.0, 0.0)
