"""
season_2026.py
=====================================================================
The 2026 rows, with the same columns and the same code as the main dataset,
to test on a year that nothing was tuned on.

The yearly country files of FIRMS stop at 2025, so 2026 hotspots come from
the FIRMS API (needs a free FIRMS_MAP_KEY): standard processing where it
exists, near real time after that. Weather is NASA POWER only; the last days,
which POWER has not published yet, are left out instead of being filled.

Two things are different from the yearly files and cannot be avoided: near
real time hotspots are not the final version, and the API does not say which
hotspots are industrial, so known fixed sources are masked by position.

Suomi NPP stopped sending data on 2 November 2026, so the season ends there:
the last day that can be checked is 1 November. Shorter outages stay in the
file and are handled by satellite.py, the same way as in the other years.

    uv run python src/season_2026.py
"""
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd

import config as C
import fuentes_vivo as V
import satellite as S
from build_dataset import a_filas, conteos_anchos, features, poligono_scz, power_ancho, suma_vecinos, target

START = date(2026, 1, 1)


def main():
    cells = pd.read_parquet(C.CELLS)
    scz = cells.loc[cells["en_scz"], "cell_id"].to_numpy()
    first, today = START - timedelta(days=C.VENTANA_DIAS), V.hoy_local()

    weather = V.power_ventana(first, min(today, date(2026, 12, 31)))
    problems = V.validar_power(weather, cells)
    if problems:
        raise SystemExit("NASA POWER did not pass the quality check:\n  - " + "\n  - ".join(problems))
    key = V.map_key()
    available = V.disponibilidad(key)[C.FIRMS_API_NRT][1]
    fires = V.focos_ventana(first, min(today - timedelta(days=1), available), cells, poligono_scz(), key=key)

    last_seen = fires["fecha"].max()                    # after this the satellite is silent
    days = pd.date_range(first, last_seen, freq="D")
    wide = {p: power_ancho(weather[p], p, cells, days) for p in C.POWER_PARAMS}
    complete = pd.concat([w[scz].notna().all(axis=1) for w in wide.values()], axis=1).all(axis=1)
    last = complete[complete].index.max()

    own = conteos_anchos(fires[fires["en_scz"]], cells, days)
    box = conteos_anchos(fires, cells, days)
    F = features(wide, own, suma_vecinos(box, cells["lat"].nunique(), cells["lon"].nunique()))
    rows_for = pd.date_range(START, min(last, days[-1] - pd.Timedelta(days=C.HORIZON_DIAS)), freq="D")
    df = a_filas(F, rows_for, scz, cells)
    df["focos_futuro"] = target(own, C.HORIZON_DIAS).loc[rows_for, scz].to_numpy(dtype="float32").ravel()

    df["y"] = (df["focos_futuro"] > 0).astype("int8")

    expected = pd.read_parquet(C.DATASET, filters=[("fecha", "==", pd.Timestamp("2025-01-01"))])
    assert list(df.columns) == list(expected.columns), set(df.columns) ^ set(expected.columns)
    df.to_parquet(C.DATASET_2026, index=False)

    year = fires[fires["fecha"] >= pd.Timestamp(START)]
    year.to_parquet(S.FIRES_2026, index=False)
    lost = S.outages(S.daily_counts().loc[str(START):])
    info = {"first_day": str(rows_for[0].date()), "last_day": str(rows_for[-1].date()), "last_day_with_hotspots": str(last_seen.date()), "rows": len(df),
            "fire_rate": round(float(df["y"].mean()), 4),
            "hotspots_by_source": {s: {"from": str(g.min().date()), "to": str(g.max().date()), "n": len(g)}
                                   for s, g in year.groupby("fuente")["fecha"]},
            "days_without_satellite_data": [str(d.date()) for d in lost],
            "missing_feature_share": round(float(np.isnan(df.select_dtypes("number").to_numpy(float)).mean()), 6)}
    (C.OUT_TAB / "season_2026.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
