"""
fuel.py
=====================================================================
What can burn, how dry it is, and who is around: extra features per cell
(and day) that the main model does not have. All sources are free and need
no key.

  dry_*   fuel moisture codes of the Canadian Fire Weather Index (FFMC, DMC,
          DC), computed from the NASA POWER weather already in the dataset
  veg_*   MODIS MOD13A1 every 16 days (500 m): greenness (NDVI) and
          vegetation moisture (NBR), and their anomaly for the time of year
  uso_*   land use fractions, ESA WorldCover 2021 (see uso_suelo.py)
  hum_*   roads (GRIP4 density) and people (WorldPop 2012)

No future information: a MODIS composite is used only VEG_LAG_DAYS after it
starts (it spans 16 days, plus processing), and "normal" vegetation is
computed on 2019-2022, before the years used to train and test for 2026.

Gap in the source: Planetary Computer has no composites from mid-July to
mid-November 2025, so veg_* is missing from September to early December of that
year (XGBoost handles missing values).

Covers 2019 to 2026 (run season_2026.py first).

    uv run python src/fuel.py       # download and build
"""
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio
import requests

import config as C
import uso_suelo
from descargas import descargar

CONTEXT = C.DATA_PROC / "context.parquet"
MODIS_DIR = C.DATA_RAW / "modis"
ROADS_ZIP = C.DATA_RAW / "grip4_density_total.zip"
POP_TIF = C.DATA_RAW / "worldpop_bol_2012_1km.tif"
ROADS_URL = "https://dataportaal.pbl.nl/data/GRIP4/GRIP4_density_total.zip"
POP_URL = ("https://data.worldpop.org/GIS/Population/Global_2000_2020_1km/2012/BOL/"
           "bol_ppp_2012_1km_Aggregated.tif")

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SIGN = "https://planetarycomputer.microsoft.com/api/sas/v1/sign"
MODIS = "modis-13A1-061"
BANDS = {"ndvi": "500m_16_days_NDVI", "nir": "500m_16_days_NIR_reflectance",
         "mir": "500m_16_days_MIR_reflectance"}
VALID = {"ndvi": (-2000, 10000), "nir": (0, 10000), "mir": (0, 10000)}
REDUCTION = 8              # reads the COG overview (~4 km): plenty for these cells
VEG_LAG_DAYS = 20
NORMAL_YEARS = range(C.HISTORY_FROM, 2023)
WEATHER = ["t2m_max", "qv2m", "ps", "ws2m", "prectotcorr"]
R_SINUSOIDAL = 6371007.181
GDAL = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_USE_HEAD="NO",
            GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3", GDAL_HTTP_TIMEOUT="60")


# --- fuel moisture codes (Van Wagner & Pickett 1985) ---------------------
# Day length for 10-30 degrees south (DMC) and near the equator (DC).
DMC_DAY_LENGTH = [10.1, 9.6, 9.1, 8.5, 8.1, 7.8, 7.9, 8.3, 8.9, 9.4, 9.9, 10.2]
DC_DAY_LENGTH = [1.4] * 12


def moisture_codes(temp, rh, wind, rain, month, start=(85.0, 6.0, 15.0),
                   dmc_len=DMC_DAY_LENGTH, dc_len=DC_DAY_LENGTH):
    """FFMC, DMC and DC, day by day. Inputs are arrays day x cell: noon
    temperature (C), relative humidity (%), wind at 10 m (km/h) and rain in
    24 h (mm). The higher the code, the drier that layer of fuel: FFMC is
    litter (hours), DMC loose organic matter (weeks), DC deep layers (months)."""
    f, p, d = (np.full(temp.shape[1], v, float) for v in start)
    out = np.empty((3, *temp.shape))
    for t in range(len(temp)):
        T, H, W, r = temp[t], np.clip(rh[t], 0, 100), wind[t], rain[t]
        k = month[t] - 1
        with np.errstate(all="ignore"):
            # FFMC
            mo = 147.2 * (101 - f) / (59.5 + f)
            rf = np.maximum(r - 0.5, 1e-9)
            wet = mo + 42.5 * rf * np.exp(-100 / (251 - mo)) * (1 - np.exp(-6.93 / rf))
            wet = np.where(mo > 150, wet + 0.0015 * (mo - 150) ** 2 * np.sqrt(rf), wet)
            mo = np.where(r > 0.5, np.minimum(wet, 250), mo)
            ed = 0.942 * H**0.679 + 11 * np.exp((H - 100) / 10) + 0.18 * (21.1 - T) * (1 - np.exp(-0.115 * H))
            ew = 0.618 * H**0.753 + 10 * np.exp((H - 100) / 10) + 0.18 * (21.1 - T) * (1 - np.exp(-0.115 * H))

            def rate(h):
                return ((0.424 * (1 - h**1.7) + 0.0694 * np.sqrt(W) * (1 - h**8)) * 0.581 * np.exp(0.0365 * T))
            dry = ed + (mo - ed) * 10 ** -rate(H / 100)
            moist = ew - (ew - mo) * 10 ** -rate((100 - H) / 100)
            m = np.where(mo > ed, dry, np.where(mo < ew, moist, mo))
            f = np.clip(59.5 * (250 - m) / (147.2 + m), 0, 101)
            # DMC
            rk = 1.894 * (np.maximum(T, -1.1) + 1.1) * (100 - H) * dmc_len[k] * 1e-4
            rw = 0.92 * r - 1.27
            wmi = 20 + 280 / np.exp(0.023 * p)
            b = np.where(p <= 33, 100 / (0.5 + 0.3 * p), np.where(p <= 65, 14 - 1.3 * np.log(p), 6.2 * np.log(p) - 17.2))
            pr = 43.43 * (5.6348 - np.log(wmi + 1000 * rw / (48.77 + b * rw) - 20))
            p = np.maximum(np.where(r > 1.5, pr, p), 0) + rk
            # DC
            pe = np.maximum((0.36 * (np.maximum(T, -2.8) + 2.8) + dc_len[k]) / 2, 0)
            smi = 800 * np.exp(-d / 400)
            dr = d - 400 * np.log(1 + 3.937 * (0.83 * r - 1.27) / smi)
            d = np.where(r > 2.8, np.maximum(dr, 0), d) + pe
        out[:, t] = f, p, d
    return out


def dryness(df):
    """The three codes for every row of the dataset."""
    codes = dryness_wide({c: df.pivot(index="fecha", columns="cell_id", values=c) for c in WEATHER})
    return pd.concat([w.stack().rename(n) for n, w in codes.items()], axis=1).reset_index()


def dryness_wide(wide):
    """The same from (and to) tables day x cell."""
    wide = {c: wide[c].ffill().bfill() for c in WEATHER}
    temp, ref = wide["t2m_max"].to_numpy(), wide["t2m_max"]
    q = wide["qv2m"].to_numpy() / 1000
    e = q * wide["ps"].to_numpy() / (0.622 + 0.378 * q)            # vapour pressure, kPa
    rh = 100 * e / (0.6108 * np.exp(17.27 * temp / (temp + 237.3)))   # humidity at the hottest hour
    wind = wide["ws2m"].to_numpy() / 0.748 * 3.6                   # 2 m -> 10 m, m/s -> km/h
    codes = moisture_codes(temp, rh, wind, wide["prectotcorr"].to_numpy(), ref.index.month)
    return {n: pd.DataFrame(a, ref.index, ref.columns).astype("float32")
            for a, n in zip(codes, ("dry_ffmc", "dry_dmc", "dry_dc"))}


# --- pixels -> cells --------------------------------------------------------
class Cells:
    """Averages pixels over the cells of the grid (by pixel centre)."""

    def __init__(self, cells):
        self.lat0, self.lon0 = cells["lat"].min(), cells["lon"].min()
        i, j = self._ij(cells["lat"].to_numpy(), cells["lon"].to_numpy())
        self.grid = np.full((i.max() + 1, j.max() + 1), -1)
        self.grid[i, j] = cells["cell_id"].to_numpy()
        self.n = int(cells["cell_id"].max()) + 1

    def _ij(self, lat, lon):
        return (np.round((lat - self.lat0) / C.GRID_DLAT).astype(int),
                np.round((lon - self.lon0) / C.GRID_DLON).astype(int))

    def ids(self, lat, lon):
        i, j = self._ij(lat, lon)
        ok = (i >= 0) & (i < self.grid.shape[0]) & (j >= 0) & (j < self.grid.shape[1])
        return np.where(ok, self.grid[np.where(ok, i, 0), np.where(ok, j, 0)], -1)

    def sums(self, ids, values, valid):
        ok = (ids >= 0) & valid
        return (np.bincount(ids[ok], values[ok], self.n), np.bincount(ids[ok], minlength=self.n))


def lonlat_grid(ds):
    y, x = np.mgrid[0:ds.height, 0:ds.width] + 0.5
    t = ds.transform
    return t.f + t.e * y, t.c + t.a * x


# --- vegetation (MODIS) -----------------------------------------------------
def modis_items(year):
    lat0, lat1, lon0, lon1 = C.BBOX
    body = {"collections": [MODIS], "bbox": [lon0, lat0, lon1, lat1], "limit": 250,
            "datetime": f"{year}-01-01/{year}-12-31"}
    items, url = {}, STAC
    while url:
        r = requests.post(url, json=body, timeout=90)
        r.raise_for_status()
        page = r.json()
        for it in page["features"]:
            sat, date, tile = it["id"].split(".")[:3]
            if sat == "MOD13A1" and date[1:5] == str(year):       # Terra; the last version wins
                items[date, tile] = max(items.get((date, tile), it), it, key=lambda x: x["id"])
        nxt = [x for x in page.get("links", []) if x["rel"] == "next"]
        url, body = (nxt[0]["href"], nxt[0].get("body", body)) if nxt else (None, None)
    return items


def modis_year(year, cells):
    """Mean NDVI and NBR per cell and composite, for one year."""
    path = MODIS_DIR / f"mod13a1_{C.RES}_{year}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    items, where = modis_items(year), Cells(cells)
    href = lambda it, b: it["assets"][BANDS[b]]["href"].split("?")[0]
    r = requests.get(SIGN, params={"href": href(next(iter(items.values())), "ndvi")}, timeout=60)
    r.raise_for_status()
    sas = r.json()["href"].split("?", 1)[1]        # the signature covers the whole container
    n = 2400 // REDUCTION

    def tile(key):
        it, a = items[key], {}
        with rasterio.Env(**GDAL):
            for b in BANDS:
                with rasterio.open(href(it, b) + "?" + sas) as ds:
                    a[b], t = ds.read(1, out_shape=(n, n)).astype(float), ds.transform
        yy, xx = np.mgrid[0:n, 0:n] + 0.5
        lat = (t.f + t.e * REDUCTION * yy) / R_SINUSOIDAL
        lon = (t.c + t.a * REDUCTION * xx) / (R_SINUSOIDAL * np.cos(lat))
        ids = where.ids(np.degrees(lat), np.degrees(lon))
        ok = {b: (a[b] >= lo) & (a[b] <= hi) for b, (lo, hi) in VALID.items()}
        both = ok["nir"] & ok["mir"] & (a["nir"] + a["mir"] > 0)
        nbr = (a["nir"] - a["mir"]) / np.where(both, a["nir"] + a["mir"], 1)
        return key[0], where.sums(ids, a["ndvi"] / 1e4, ok["ndvi"]), where.sums(ids, nbr, both)

    acc = {}
    with ThreadPoolExecutor(12) as ex:
        for date, *res in ex.map(tile, items):
            acc.setdefault(date, np.zeros((2, 2, where.n)))
            acc[date] += np.array(res)
    ids = cells["cell_id"].to_numpy()
    rows = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for date, s in sorted(acc.items()):
            mean = s[:, 0] / s[:, 1]
            rows.append(pd.DataFrame({"start": pd.to_datetime(date[1:], format="%Y%j"), "cell_id": ids,
                                      "veg_ndvi": mean[0, ids], "veg_nbr": mean[1, ids]}))
    out = pd.concat(rows, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path)
    print(f"ok MODIS {year}: {len(acc)} composites, {len(items)} tiles", flush=True)
    return out


def add_anomaly(veg):
    """Difference from what is normal for that cell and time of year, with
    'normal' taken from NORMAL_YEARS."""
    veg = veg.assign(k=(veg["start"].dt.dayofyear - 1) // 16)
    normal = (veg[veg["start"].dt.year.isin(NORMAL_YEARS)]
              .groupby(["cell_id", "k"])[["veg_ndvi", "veg_nbr"]].mean().add_suffix("_normal"))
    veg = veg.join(normal, on=["cell_id", "k"])
    for c in ("veg_ndvi", "veg_nbr"):
        veg[f"{c}_anom"] = veg[c] - veg[f"{c}_normal"]
    return veg.drop(columns=["k", "veg_ndvi_normal", "veg_nbr_normal"])


def as_of(keys, veg):
    """Latest composite already available on each date."""
    veg = veg.assign(available=(veg["start"] + pd.Timedelta(days=VEG_LAG_DAYS)).astype(keys["fecha"].dtype))
    m = pd.merge_asof(keys.sort_values("fecha"), veg.drop(columns="start").sort_values("available"),
                      left_on="fecha", right_on="available", by="cell_id",
                      tolerance=pd.Timedelta(days=48))
    return m.drop(columns="available")


# --- roads, people and land use (static) ------------------------------------
def static(cells):
    """Roads, people and land use of each cell."""
    out = roads_people(cells)
    for tile in uso_suelo.mosaicos():
        if not uso_suelo.ruta(tile).exists():
            uso_suelo.bajar(tile)
    return out.merge(uso_suelo.fracciones(cells, C.GRID_DLAT, C.GRID_DLON), on="cell_id")


def roads_people(cells):
    where, ids = Cells(cells), cells["cell_id"].to_numpy()
    if not ROADS_ZIP.exists():
        descargar(ROADS_URL, ROADS_ZIP)
    if not POP_TIF.exists():
        descargar(POP_URL, POP_TIF)
    with zipfile.ZipFile(ROADS_ZIP) as z:
        asc = next(n for n in z.namelist() if n.endswith("total_dens_m_km2.asc"))   # the zip also holds land area
        with rasterio.MemoryFile(io.BytesIO(z.read(asc)), ext=".asc") as mem, mem.open() as ds:
            lat, lon = lonlat_grid(ds)
            a = ds.read(1).astype(float)
            if C.GRID_NATIVA:
                s, n = where.sums(where.ids(lat, lon), a, a >= 0)
                roads = (s / np.maximum(n, 1))[ids]
            else:             # the pixel (~9 km) is about as large as the cell: take the nearest one
                i, j = rasterio.transform.rowcol(ds.transform, cells["lon"].to_numpy(), cells["lat"].to_numpy())
                roads = np.maximum(a[i, j], 0)
    out = pd.DataFrame({"cell_id": ids, "hum_roads": roads})
    with rasterio.open(POP_TIF) as ds:
        lat, lon = lonlat_grid(ds)
        a = ds.read(1).astype(float)
        s, _ = where.sums(where.ids(lat, lon), a, a >= 0)
    out["hum_people"] = np.log1p(s)[ids]
    return out


def main():
    cells = pd.read_parquet(C.CELLS)
    cols = ["fecha", "cell_id"] + WEATHER
    df = pd.concat([pd.read_parquet(p, columns=cols) for p in (C.DATASET, C.DATASET_2026)], ignore_index=True)
    df = df[df["fecha"].dt.year >= C.HISTORY_FROM].reset_index(drop=True)
    cells = cells[cells["cell_id"].isin(df["cell_id"].unique())].reset_index(drop=True)
    st = static(cells)
    veg = add_anomaly(pd.concat([modis_year(y, cells) for y in range(C.HISTORY_FROM, 2027)], ignore_index=True))
    out = as_of(df[["fecha", "cell_id"]], veg)
    out = out.merge(dryness(df), on=["fecha", "cell_id"]).merge(st, on="cell_id")
    assert len(out) == len(df)
    out.sort_values(["fecha", "cell_id"]).reset_index(drop=True).to_parquet(CONTEXT)
    print(out.describe().T[["count", "min", "mean", "max"]].round(3).to_string())


if __name__ == "__main__":
    main()
