"""Week-ahead targets, situations and scores (no data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fine_data as D  # noqa: E402
import week_ahead as W  # noqa: E402

DAYS = pd.date_range("2024-03-01", periods=30)


def test_each_question_looks_only_at_its_own_days():
    own = pd.DataFrame({1: 0.0}, index=DAYS)
    own.iloc[10] = 3
    y = {name: D.future_fire(own, a, b)[1] for name, (a, b) in D.TARGETS.items()}
    assert list(np.flatnonzero(y["y_day1"] == 1)) == [9]
    assert list(np.flatnonzero(y["y_week1"] == 1)) == list(range(3, 10))
    assert list(np.flatnonzero(y["y_week2"] == 1)) == [0, 1, 2]
    assert y["y_week2"].isna().sum() == 14            # the answer is not known yet


def test_a_day_is_dropped_if_any_of_the_next_14_was_not_observed():
    ok = D.observed(DAYS, [DAYS[20]])
    assert list(np.flatnonzero(~ok)) == list(range(6, 20))


def test_new_needs_quiet_neighbours_and_a_working_satellite():
    df = pd.DataFrame({"fecha": DAYS[[15] * 3 + [21]], "focos_7d": [2, 0, 0, 0], "focos_vecinos_7d": [0, 5, 0, 5]})
    assert list(D.situation(df, [DAYS[20]])) == ["continuing", "nearby", "new", "unknown"]


def test_average_precision_matches_sklearn_with_weights():
    rng = np.random.default_rng(0)
    y, p, w = rng.integers(0, 2, 500), rng.random(500), rng.integers(0, 4, 500).astype(float)
    got = W.average_precision(y, np.argsort(-p), w)
    assert np.isclose(got, average_precision_score(y, p, sample_weight=w))
