"""
Tests for satellite.py. They need no data.

    uv run pytest tests/test_satellite.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import satellite as S  # noqa: E402


def test_outage_is_a_zero_day_in_season_only():
    n = pd.Series([0, 5, 0], index=pd.to_datetime(["2024-01-10", "2024-07-10", "2024-07-11"]))
    assert list(S.outages(n)) == [pd.Timestamp("2024-07-11")]


def test_situation_and_target_around_an_outage():
    lost = [pd.Timestamp("2024-07-10")]
    df = pd.DataFrame({"fecha": pd.to_datetime(["2024-07-09", "2024-07-10", "2024-07-16", "2024-07-17", "2024-07-12"]),
                       "focos_7d": [0, 0, 0, 0, 3]})
    assert list(S.situation(df, lost)) == ["new", "unknown", "unknown", "new", "continuing"]
    assert list(S.target_seen(df, lost)) == [False, True, True, True, True]


def test_missing_history_is_not_new():
    df = pd.DataFrame({"fecha": pd.to_datetime(["2012-01-03"]), "focos_7d": [float("nan")]})
    assert list(S.situation(df, [])) == ["unknown"]
