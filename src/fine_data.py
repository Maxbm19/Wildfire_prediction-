"""
fine_data.py
=====================================================================
The table for the week-ahead experiment on 11 x 11 km cells: 2023 to 2026,
one row per cell and day, with the same features as the main dataset plus
fuel, roads and people (fuel.py), and three questions per row:

  y_day1   fire tomorrow (day t+1)
  y_week1  fire on any of the next 7 days (t+1 to t+7)
  y_week2  fire on any of the 7 days after those (t+8 to t+14)

It downloads no hotspots or weather: it uses the files of the base grid (run
season_2026.py first), so both grids see the same fires. Only the vegetation
is downloaded again, because it is averaged per cell.

A row is kept only if the satellite was working on all 14 days that follow,
so the three questions are scored on the same rows. "situation" says what the
cell looked like on day t:
  continuing  it had a hotspot in the last 7 days
  nearby      it had none, but one of the 8 cells around it did
  new         no hotspot in the 3 x 3 block (about 33 km) in the last 7 days
  unknown     none seen, but some of those days were not observed

    WF_RES=010 uv run python src/fine_data.py
"""
import numpy as np
import pandas as pd

import config as C
import fuel
import satellite as S
from build_dataset import (a_filas, armar_celdas, centro, conteos_anchos, ejes_grilla, features,
                           focos_en_grilla, leer_power, poligono_scz, preparar_power, suma_vecinos)

BASE = C.rutas("base")
PARTS = C.DATA_PROC / "week_ahead"
TARGETS = {"y_day1": (1, 1), "y_week1": (1, 7), "y_week2": (8, 14)}
LAST_LEAD = max(b for _, b in TARGETS.values())
FIRST = pd.Timestamp(f"{C.RECENT_YEARS[0]}-01-01")
SPIN_UP = FIRST - pd.Timedelta(days=C.VENTANA_DIAS)


def fires():
    """Hotspots of the base grid, assigned to the cells of this one."""
    f = pd.concat([pd.read_parquet(BASE["FIRES_GRID"], filters=[("fecha", ">=", SPIN_UP)]),
                   pd.read_parquet(BASE["DATA_PROC"] / "focos_2026.parquet")], ignore_index=True)
    return f.drop(columns="cell_id").assign(
        cell_lat=centro(f["latitude"], C.GRID_DLAT, C.GRID_ORIGEN_LAT),
        cell_lon=centro(f["longitude"], C.GRID_DLON, C.GRID_ORIGEN_LON))


def future_fire(own, first, last):
    """1 if the cell has a hotspot on any day from t+first to t+last; missing
    where that goes past the end of the data."""
    total = sum(own.shift(-k) for k in range(first, last + 1))
    return (total > 0).astype("float32").where(total.notna())


def observed(days, lost):
    """True for the days t whose next LAST_LEAD days were all observed."""
    lost = set(pd.DatetimeIndex(lost))
    return np.array([not any(d + pd.Timedelta(days=k) in lost for k in range(1, LAST_LEAD + 1)) for d in days])


def situation(df, lost):
    """The one of satellite.py, with 'nearby' taken out of 'new'."""
    s = S.situation(df, lost)
    return np.where((s == "new") & (df["focos_vecinos_7d"] > 0).to_numpy(), "nearby", s)


def weather(param, days):
    paths = [C.POWER_DIR / f"{param}_{y}.csv" for y in range(days[0].year, C.YEARS[-1] + 1)]
    paths.append(C.LIVE_CACHE / "power" / f"{param}_2026.csv")
    return preparar_power(pd.concat([leer_power(p) for p in paths]), param, days)


def main():
    if C.RES != "010":
        raise SystemExit("run it as: WF_RES=010 uv run python src/fine_data.py")
    poly = poligono_scz()
    lats, lons = ejes_grilla(poly)
    cells = armar_celdas(lats, lons, poly)
    inside = cells[cells["en_scz"]].reset_index(drop=True)
    scz = inside["cell_id"].to_numpy()

    f = fires()
    days = pd.date_range(SPIN_UP, f["fecha"].max(), freq="D")
    per_day = f["fecha"].value_counts().reindex(days, fill_value=0)      # all of the base box, as in satellite.py
    lost = S.outages(per_day)
    f = focos_en_grilla(f, cells)
    own = conteos_anchos(f[f["en_scz"]], cells, days)
    near = suma_vecinos(conteos_anchos(f, cells, days), len(lats), len(lons))
    rows_for = pd.date_range(FIRST, days[-1] - pd.Timedelta(days=LAST_LEAD), freq="D")
    rows_for = rows_for[observed(rows_for, lost)]
    print(f"{len(scz)} cells, {len(rows_for)} days to {rows_for[-1].date()}, {len(lost)} days without satellite", flush=True)

    prep = {p: weather(p, days) for p in C.POWER_PARAMS}
    static = fuel.roads_people(inside)
    veg = fuel.add_anomaly(pd.concat([fuel.modis_year(y, inside) for y in range(C.HISTORY_FROM, 2027)],
                                     ignore_index=True))
    PARTS.mkdir(exist_ok=True)
    for old in PARTS.glob("*.parquet"):
        old.unlink()
    n = 0
    for k in range(0, len(scz), C.BLOQUE_CELDAS):
        ids = scz[k:k + C.BLOQUE_CELDAS]
        block = inside[inside["cell_id"].isin(ids)]
        climate = {p: wide(block) for p, wide in prep.items()}
        F = features(climate, own[ids], near[ids])
        F.update(fuel.dryness_wide({p.lower(): w for p, w in climate.items()}))
        F.update({name: future_fire(own[ids], a, b) for name, (a, b) in TARGETS.items()})
        df = a_filas(F, rows_for, ids, cells).merge(static, on="cell_id", how="left")
        df = fuel.as_of(df, veg[veg["cell_id"].isin(ids)])
        df["situation"] = situation(df, lost)
        small = df.select_dtypes("float64").columns
        df = df.astype({c: "float32" for c in small})
        assert df[list(TARGETS)].notna().all().all() and len(df) == len(ids) * len(rows_for)
        df.to_parquet(PARTS / f"{k // C.BLOQUE_CELDAS:02d}.parquet", index=False)
        n += len(df)
        print(f"  {k + len(ids)}/{len(scz)} cells", flush=True)
    print(f"{n:,} rows -> {PARTS.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
