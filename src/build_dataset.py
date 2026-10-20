"""
build_dataset.py
=====================================================================
Arma el panel celda x dia de Santa Cruz a partir de los crudos:

  1. Grilla: celdas MERRA-2 (0.5 x 0.625 grados, ~55 x 65 km) que tocan
     el departamento, con la fraccion de su area que cae adentro.
  2. Focos FIRMS: solo vegetacion (type 0), sin confianza baja, fecha
     convertida a hora local de Bolivia y asignados a su celda.
  3. Clima POWER: un archivo por parametro/anio -> tablas anchas.
  4. Features (todas con informacion hasta el dia t):
       - clima del dia y VPD aproximado
       - acumulados de lluvia 7 / 7-14 / 30 / 90 dias (los de Micuna
         eran 7 y 7-14) y dias seguidos sin lluvia
       - medias de 7 dias y secado del suelo
       - historial de focos de la celda y de sus 8 vecinas
       - estacionalidad
  5. Target y: >= 1 foco en la celda en t+1 .. t+HORIZON_DIAS.

Salidas: data/processed/{dataset,celdas,focos_scz}.parquet

    uv run python src/build_dataset.py
"""
import json

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import box, shape

import config as C


# --- 1. area de estudio y grilla ---------------------------------------
def poligono_scz():
    gj = json.loads(C.BOUNDARY_GEOJSON.read_text())
    feats = [f for f in gj["features"] if f["properties"]["shapeName"] == C.DEPARTAMENTO]
    if not feats:
        raise ValueError(f"no se encontro {C.DEPARTAMENTO!r} en {C.BOUNDARY_GEOJSON.name}")
    return shape(feats[0]["geometry"])


def centro(x, paso, origen=0.0):
    """Centro de la celda que contiene a x, en una grilla con centros en
    origen + k * paso (base: multiplos del paso, como MERRA-2)."""
    return np.round((np.asarray(x) - origen) / paso) * paso + origen


def ejes_grilla(poly):
    """Centros (lat, lon) de la grilla. En la base son los puntos de POWER;
    en las finas, una grilla regular que cubre el departamento."""
    if C.GRID_NATIVA:
        muestra = leer_power(C.POWER_DIR / f"{C.POWER_PARAMS[0]}_{C.YEARS[0]}.csv")
        return np.sort(muestra["LAT"].unique()), np.sort(muestra["LON"].unique())
    lon0, lat0, lon1, lat1 = poly.bounds
    lats = np.arange(centro(lat0, C.GRID_DLAT, C.GRID_ORIGEN_LAT),
                     centro(lat1, C.GRID_DLAT, C.GRID_ORIGEN_LAT) + C.GRID_DLAT / 2, C.GRID_DLAT)
    lons = np.arange(centro(lon0, C.GRID_DLON, C.GRID_ORIGEN_LON),
                     centro(lon1, C.GRID_DLON, C.GRID_ORIGEN_LON) + C.GRID_DLON / 2, C.GRID_DLON)
    return lats, lons


def armar_celdas(lats, lons, poly):
    """Todas las celdas del rectangulo (sirven para contar focos vecinos)
    y la fraccion de cada una dentro de Santa Cruz."""
    filas = []
    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            celda = box(lon - C.GRID_DLON / 2, lat - C.GRID_DLAT / 2,
                        lon + C.GRID_DLON / 2, lat + C.GRID_DLAT / 2)
            frac = celda.intersection(poly).area / celda.area
            filas.append((i * len(lons) + j, lat, lon, frac))
    celdas = pd.DataFrame(filas, columns=["cell_id", "lat", "lon", "frac_area"])
    celdas["en_scz"] = celdas["frac_area"] > 0
    return celdas


# --- 2. focos FIRMS ----------------------------------------------------
FIRMS_COLS = ["latitude", "longitude", "acq_date", "acq_time", "confidence", "frp", "daynight"]
FIJA_RES = 0.005   # ~550 m: radio para reconocer una fuente fija (industria, quemador)


def _confianza_ok(conf: pd.Series) -> pd.Series:
    if C.FIRMS_SOURCE == "modis":          # MODIS: 0-100
        return pd.to_numeric(conf, errors="coerce") >= 30
    # VIIRS: l/n/h en el archivo anual; la API NRT puede traer low/nominal/high
    return ~conf.astype(str).str.lower().str[0].isin(C.FIRMS_CONF_EXCLUIR)


def leer_focos_archivo(years):
    frames = []
    for y in years:
        path = C.FIRMS_DIR / f"{C.FIRMS_SOURCE}_{y}_Bolivia.csv"
        frames.append(pd.read_csv(path, usecols=FIRMS_COLS + ["type"],
                                  dtype={"acq_time": str, "confidence": str}))
    return pd.concat(frames, ignore_index=True)


def _claves_fijas(lat, lon):
    return (np.round(np.asarray(lat) / FIJA_RES).astype(np.int64) * 100_000
            + np.round(np.asarray(lon) / FIJA_RES).astype(np.int64))


def en_fuente_fija(f, fijas):
    """True para focos a <= ~1 pixel de una fuente fija conocida (type 2 del
    archivo historico). La API NRT no trae la columna `type`, asi que esta
    mascara cumple ese papel en vivo."""
    if fijas is None or fijas.empty:
        return np.zeros(len(f), dtype=bool)
    base = _claves_fijas(fijas["latitude"], fijas["longitude"])
    claves = np.unique(np.concatenate([base + di * 100_000 + dj
                                       for di in (-1, 0, 1) for dj in (-1, 0, 1)]))
    return np.isin(_claves_fijas(f["latitude"], f["longitude"]), claves)


def procesar_focos(f, poly, fijas=None):
    """Filtra (vegetacion, confianza), pasa a fecha local y asigna celda.
    `f` puede venir del archivo anual (con `type`) o de la API (sin `type`:
    se usa la mascara de fuentes fijas)."""
    if "type" in f.columns and f["type"].notna().all():
        f = f[f["type"] == C.FIRMS_TYPE_VEGETACION]
    else:
        f = f[~en_fuente_fija(f, fijas)]
    f = f[_confianza_ok(f["confidence"])].copy()

    hhmm = f["acq_time"].astype(str).str.zfill(4)
    minutos = hhmm.str[:2].astype(int) * 60 + hhmm.str[2:].astype(int)
    utc = pd.to_datetime(f["acq_date"]) + pd.to_timedelta(minutos, unit="min")
    f["fecha"] = (utc + pd.Timedelta(hours=C.UTC_OFFSET_HORAS)).dt.normalize()

    f["cell_lat"] = centro(f["latitude"], C.GRID_DLAT, C.GRID_ORIGEN_LAT)
    f["cell_lon"] = centro(f["longitude"], C.GRID_DLON, C.GRID_ORIGEN_LON)
    f["en_scz"] = shapely.contains_xy(poly, f["longitude"].to_numpy(), f["latitude"].to_numpy())
    return f


def cargar_focos(poly):
    crudos = leer_focos_archivo(C.YEARS)
    fijas = crudos.loc[crudos["type"] == 2, ["latitude", "longitude"]]
    f = procesar_focos(crudos, poly)
    print(f"focos Bolivia: {len(crudos):,} crudos -> {len(f):,} vegetacion/confianza ok "
          f"-> {f['en_scz'].sum():,} dentro de {C.DEPARTAMENTO}")
    return f, fijas


def conteos_anchos(f, celdas, fechas):
    """Matriz dia x celda con la cantidad de focos."""
    if "cell_id" not in f.columns:      # los de focos_en_grilla ya traen la celda
        key = celdas.set_index(["lat", "lon"])["cell_id"]
        f = f.join(key, on=["cell_lat", "cell_lon"], how="inner")
    w = f.groupby(["fecha", "cell_id"]).size().unstack(fill_value=0)
    return w.reindex(index=fechas, columns=celdas["cell_id"], fill_value=0).astype("float32")


# --- 3. clima POWER ----------------------------------------------------
def leer_power(path):
    with open(path) as fh:
        salto = next(k for k, linea in enumerate(fh) if linea.startswith("LAT,LON"))
    df = pd.read_csv(path, skiprows=salto)
    df["fecha"] = pd.to_datetime(df["YEAR"] * 1000 + df["DOY"], format="%Y%j")
    return df.drop(columns=["YEAR", "DOY"])


def clima_ancho(param, celdas, fechas):
    df = pd.concat([leer_power(C.POWER_DIR / f"{param}_{y}.csv") for y in C.YEARS])
    return power_ancho(df, param, celdas, fechas)


def power_ancho(df, param, celdas, fechas):
    """Tabla larga de POWER (LAT, LON, fecha, param) -> matriz dia x celda.
    En la grilla base cada celda es un punto de POWER; en las finas el
    valor se interpola de los 4 puntos de POWER que la rodean. La usan
    build_dataset y predict.py, asi entrenamiento y vivo interpolan igual."""
    df = df.copy()
    df[param] = df[param].replace(-999, np.nan)
    if not C.GRID_NATIVA:
        return _interpolar_power(df, param, celdas, fechas)
    key = celdas.set_index(["lat", "lon"])["cell_id"]
    df = df.join(key, on=["LAT", "LON"], how="inner")
    w = df.pivot_table(index="fecha", columns="cell_id", values=param, aggfunc="mean")
    return w.reindex(index=fechas, columns=celdas["cell_id"]).astype("float32")


def _interpolar_power(df, param, celdas, fechas):
    """Interpolacion bilineal de la grilla MERRA-2 (0.5 x 0.625) a los
    centros de las celdas; fuera del borde de POWER se usa el punto mas
    cercano (np.interp acota)."""
    plats, plons = np.sort(df["LAT"].unique()), np.sort(df["LON"].unique())
    cubo = df.pivot_table(index="fecha", columns=["LAT", "LON"], values=param, aggfunc="mean")
    cubo = cubo.reindex(index=fechas, columns=pd.MultiIndex.from_product([plats, plons]))
    a = cubo.to_numpy(dtype="float64").reshape(len(fechas), len(plats), len(plons))
    fi = np.interp(celdas["lat"].to_numpy(), plats, np.arange(len(plats)))
    fj = np.interp(celdas["lon"].to_numpy(), plons, np.arange(len(plons)))
    i0 = np.clip(np.floor(fi).astype(int), 0, len(plats) - 2)
    j0 = np.clip(np.floor(fj).astype(int), 0, len(plons) - 2)
    wi, wj = fi - i0, fj - j0
    v = (a[:, i0, j0] * (1 - wi) * (1 - wj) + a[:, i0 + 1, j0] * wi * (1 - wj)
         + a[:, i0, j0 + 1] * (1 - wi) * wj + a[:, i0 + 1, j0 + 1] * wi * wj)
    return pd.DataFrame(v, index=fechas, columns=celdas["cell_id"].to_numpy()).astype("float32")


# --- 4. features -------------------------------------------------------
def suma_vecinos(w, nlat, nlon):
    """Suma de las 8 celdas vecinas (sin la propia), sobre la grilla rectangular."""
    a = w.to_numpy().reshape(len(w), nlat, nlon)
    p = np.pad(a, ((0, 0), (1, 1), (1, 1)))
    s = sum(p[:, 1 + di:1 + di + nlat, 1 + dj:1 + dj + nlon]
            for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0))
    return pd.DataFrame(s.reshape(len(w), -1), index=w.index, columns=w.columns)


def dias_desde(evento: pd.DataFrame, tope: int = 365) -> pd.DataFrame:
    """Dias desde la ultima vez que `evento` fue True (0 = hoy), con tope."""
    ev = evento.to_numpy()
    out = np.empty(ev.shape, dtype="float32")
    cnt = np.full(ev.shape[1], tope, dtype="float32")
    for t in range(len(ev)):
        cnt = np.where(ev[t], 0, np.minimum(cnt + 1, tope))
        out[t] = cnt
    return pd.DataFrame(out, index=evento.index, columns=evento.columns)


def features(clima, focos, focos_bbox, nlat, nlon):
    roll = lambda w, n: w.rolling(n, min_periods=n)
    F = {}
    for p, w in clima.items():
        F[p.lower()] = w

    t, rh = clima["T2M_MAX"], clima["RH2M"]
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3))       # kPa (Tetens)
    F["vpd_aprox"] = es * (1 - rh / 100)
    F["amplitud_termica"] = clima["T2M_MAX"] - clima["T2M_MIN"]

    lluvia = clima["PRECTOTCORR"]
    F["lluvia_7d"] = roll(lluvia, 7).sum()
    F["lluvia_7a14d"] = roll(lluvia.shift(7), 7).sum()
    F["lluvia_30d"] = roll(lluvia, 30).sum()
    F["lluvia_90d"] = roll(lluvia, 90).sum()
    F["dias_sin_lluvia"] = dias_desde(lluvia >= 1.0)

    F["t2m_max_media_7d"] = roll(clima["T2M_MAX"], 7).mean()
    F["rh2m_media_7d"] = roll(clima["RH2M"], 7).mean()
    F["ws2m_media_7d"] = roll(clima["WS2M"], 7).mean()
    F["vpd_media_7d"] = roll(F["vpd_aprox"], 7).mean()
    F["gwettop_media_7d"] = roll(clima["GWETTOP"], 7).mean()
    F["gwettop_cambio_7d"] = clima["GWETTOP"] - clima["GWETTOP"].shift(7)

    F["focos_hoy"] = focos
    F["focos_7d"] = roll(focos, 7).sum()
    F["focos_30d"] = roll(focos, 30).sum()
    F["focos_365d"] = roll(focos, 365).sum()
    # misma ventana del anio pasado: t-380 .. t-350
    F["focos_anio_pasado"] = roll(focos, 31).sum().shift(350)
    F["dias_desde_foco"] = dias_desde(focos > 0)

    vec = suma_vecinos(focos_bbox, nlat, nlon)
    F["focos_vecinos_hoy"] = vec
    F["focos_vecinos_7d"] = roll(vec, 7).sum()
    return F


def target(focos, h):
    futuro = sum(focos.shift(-k) for k in range(1, h + 1))
    return futuro


def a_filas(F, fechas, scz, celdas):
    """Features anchas -> una fila por (fecha, celda de Santa Cruz), con
    ubicacion y estacionalidad. La usan el entrenamiento (todas las fechas)
    y predict.py (un solo dia), asi ambos arman las features igual."""
    fechas = pd.DatetimeIndex(fechas)
    pos = F["focos_hoy"].index.get_indexer(fechas)
    if (pos < 0).any():
        raise ValueError("hay fechas pedidas fuera de la ventana de features")
    n_d, n_c = len(fechas), len(scz)
    df = pd.DataFrame({
        "fecha": np.repeat(fechas.to_numpy(), n_c),
        "cell_id": np.tile(scz, n_d),
    })
    for nombre, w in F.items():
        df[nombre] = w[scz].to_numpy(dtype="float32")[pos].ravel()
    df = df.merge(celdas[["cell_id", "lat", "lon", "frac_area"]], on="cell_id", how="left")

    doy = df["fecha"].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25).astype("float32")
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25).astype("float32")
    df["mes"] = df["fecha"].dt.month.astype("int8")
    return df


def focos_en_grilla(f, celdas):
    """Focos procesados que caen en alguna celda de la grilla (para vecinas)."""
    key = celdas.set_index(["lat", "lon"])["cell_id"]
    f = f.join(key, on=["cell_lat", "cell_lon"], how="inner")
    cols = ["latitude", "longitude", "fecha", "frp", "confidence", "daynight",
            "cell_lat", "cell_lon", "cell_id", "en_scz"]
    cols += [c for c in ("fuente",) if c in f.columns]   # origen del dato en vivo (archivo/SP/NRT)
    return f[cols].reset_index(drop=True)


# --- armado ------------------------------------------------------------
def main():
    poly = poligono_scz()
    fechas = pd.date_range(f"{C.YEARS[0]}-01-01", f"{C.YEARS[-1]}-12-31", freq="D")

    lats, lons = ejes_grilla(poly)
    celdas = armar_celdas(lats, lons, poly)
    nlat, nlon = len(lats), len(lons)
    scz = celdas.loc[celdas["en_scz"], "cell_id"].to_numpy()
    print(f"grilla {C.RES} ({C.GRID_KM} km): {nlat}x{nlon} = {len(celdas)} celdas; "
          f"{len(scz)} tocan {C.DEPARTAMENTO}")

    f, fijas = cargar_focos(poly)
    focos_en_grilla(f, celdas).to_parquet(C.FIRES_GRID, index=False)
    fijas.to_parquet(C.FIXED_SOURCES, index=False)
    focos = conteos_anchos(f[f["en_scz"]], celdas, fechas)
    focos_bbox = conteos_anchos(f, celdas, fechas)

    clima = {p: clima_ancho(p, celdas, fechas) for p in C.POWER_PARAMS}
    faltantes = {p: float(w[scz].isna().to_numpy().mean()) for p, w in clima.items()}
    print("faltantes clima (fraccion):", {p: round(v, 4) for p, v in faltantes.items() if v > 0} or "ninguno")
    # climatologia mensual (media sobre celdas de Santa Cruz): referencia para
    # detectar en vivo datos de POWER corruptos (ver fuentes_vivo.validar_power)
    pd.DataFrame({p: w[scz].mean(axis=1).groupby(w.index.month).mean() for p, w in clima.items()}
                 ).rename_axis("mes").to_parquet(C.CLIMA_MENSUAL)

    F = features(clima, focos, focos_bbox, nlat, nlon)
    futuro = target(focos, C.HORIZON_DIAS)

    df = a_filas(F, fechas, scz, celdas)
    df["focos_futuro"] = futuro[scz].to_numpy(dtype="float32").ravel()
    df = df[df["focos_futuro"].notna()].copy()
    df["y"] = (df["focos_futuro"] > 0).astype("int8")

    celdas.to_parquet(C.CELLS, index=False)
    df.to_parquet(C.DATASET, index=False)
    print(f"dataset: {len(df):,} filas x {df.shape[1]} columnas; "
          f"tasa de positivos {df['y'].mean():.3%} -> {C.DATASET.relative_to(C.ROOT)}")
    print(df.groupby(df["fecha"].dt.year)["y"].mean().map("{:.2%}".format).to_string())


if __name__ == "__main__":
    main()
