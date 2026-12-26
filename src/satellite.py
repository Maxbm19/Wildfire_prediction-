"""
satellite.py
=====================================================================
Days when the satellite was blind, and what that does to "new" fires.

Suomi NPP sometimes stops sending data for hours or weeks. FIRMS publishes
nothing for those days, so they look exactly like days without fire. Rule
used here: a day from June to November with no hotspot in all of Bolivia is
an outage. Checked against a second satellite (NOAA-20) for June 2018 to
October 2026: of the 66 days that the rule finds, NOAA-20 saw more than 40
hotspots on 46 and fewer than 10 on the other 20, so the rule also drops a
few days that were really quiet.

A cell is then in one of three situations on day t:
  continuing  it had a hotspot in the last 7 days
  new         it had none, and the satellite was working on all 7 days
  unknown     it had none, but some of those days were not observed
"""
import numpy as np
import pandas as pd

import config as C

SEASON = range(6, 12)          # June to November
FIRES_2026 = C.DATA_PROC / "focos_2026.parquet"
SITUATIONS = ("continuing", "new", "unknown")


def outages(per_day):
    """Dates with zero hotspots, June to November, in a daily series."""
    return per_day.index[(per_day == 0) & per_day.index.month.isin(SEASON)]


def daily_counts():
    """Hotspots per day in Bolivia, 2012 to the last day with data."""
    paths = [C.FIRES_GRID] + ([FIRES_2026] if FIRES_2026.exists() else [])
    dates = pd.concat([pd.read_parquet(p, columns=["fecha"])["fecha"] for p in paths])
    n = dates.value_counts()
    return n.reindex(pd.date_range(f"{C.YEARS[0]}-01-01", n.index.max()), fill_value=0)


def situation(df, lost):
    """'continuing', 'new' or 'unknown' for each row (see above)."""
    lost = pd.DatetimeIndex(lost)
    near = {d + pd.Timedelta(days=k) for d in lost for k in range(7)}   # t-6 .. t includes d
    blind = df["fecha"].isin(near).to_numpy()
    quiet = (df["focos_7d"] == 0).to_numpy()                            # missing history is not quiet
    return np.select([(df["focos_7d"] > 0).to_numpy(), quiet & ~blind], ["continuing", "new"], "unknown")


def target_seen(df, lost):
    """False where the day to predict was not observed."""
    days = pd.DatetimeIndex(lost)
    seen = np.ones(len(df), bool)
    for h in range(1, C.HORIZON_DIAS + 1):
        seen &= ~(df["fecha"] + pd.Timedelta(days=h)).isin(days).to_numpy()
    return seen
