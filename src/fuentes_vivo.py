"""
fuentes_vivo.py
=====================================================================
Datos recientes para predecir en vivo. Cada funcion devuelve lo mismo
que usa el entrenamiento (focos procesados y tablas de POWER), asi
predict.py arma las features con el mismo codigo que build_dataset.py.

  - Focos: archivo anual (hasta FIRMS_ARCHIVO_HASTA, ya procesado en
    data/processed/focos_grilla.parquet) + API de FIRMS: SP donde ya
    existe y NRT para lo mas reciente. Necesita FIRMS_MAP_KEY.
  - Clima: POWER (archivos anuales + el anio en curso, que se vuelve a
    bajar) y, para los dias que POWER todavia no publico (~3), Open-Meteo
    empalmado a la escala de POWER con una regresion por celda.

Chequear la MAP_KEY y hasta donde llega cada fuente de FIRMS:
    uv run python src/fuentes_vivo.py chequear
"""
import io
import json
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import shapely
from shapely.geometry import shape

import config as C
from build_dataset import FIRMS_COLS, focos_en_grilla, leer_power, procesar_focos
from descargas import descargar
from download_power import bajar as bajar_power

FIRMS_ATRASO_MAX = 2   # dias que la API puede venir atrasada antes de negarse a predecir
ARCHIVO_HASTA = date.fromisoformat(C.FIRMS_ARCHIVO_HASTA)


def hoy_utc() -> date:
    return datetime.now(timezone.utc).date()


def hoy_local() -> date:
    return (datetime.now(timezone.utc) + timedelta(hours=C.UTC_OFFSET_HORAS)).date()


# --- FIRMS --------------------------------------------------------------
def exigir_grilla_base():
    """Las grillas finas (WF_RES) por ahora son solo para entrenar y simular
    con --historico: el control de calidad de POWER y el empalme con
    Open-Meteo estan validados en la grilla base."""
    if not C.GRID_NATIVA:
        raise SystemExit(f"La grilla WF_RES={C.RES} todavia no se usa en vivo; "
                         "usa --historico o corre sin WF_RES.")


def map_key(requerida: bool = True):
    exigir_grilla_base()
    key = os.environ.get("FIRMS_MAP_KEY")
    env = C.ROOT / ".env"
    if not key and env.exists():
        for linea in env.read_text().splitlines():
            if linea.strip().startswith("FIRMS_MAP_KEY="):
                key = linea.split("=", 1)[1].strip().strip("\"'")
    if requerida and not key:
        raise SystemExit(
            "Falta FIRMS_MAP_KEY. Pedila gratis en https://firms.modaps.eosdis.nasa.gov/api/map_key/ "
            "y guardala en .env (ver .env.example), o corre con --historico.")
    return key


def _get_firms(url: str, key: str, destino=None) -> str:
    """GET a FIRMS sin dejar la MAP_KEY en mensajes de error ni logs."""
    try:
        if destino is not None:
            descargar(url, destino, timeout=120)
            return destino.read_text()
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        return r.text
    except requests.RequestException as e:
        raise RuntimeError(f"FIRMS fallo: {str(e).replace(key, '***')}") from None


def disponibilidad(key: str) -> dict:
    """{fuente: (fecha_min, fecha_max)} para las fuentes VIIRS S-NPP."""
    txt = _get_firms(f"{C.FIRMS_API}/data_availability/csv/{key}/ALL", key)
    try:
        df = pd.read_csv(io.StringIO(txt)).rename(columns=str.lower)
        df = df.set_index("data_id")
        return {s: (pd.Timestamp(df.loc[s, "min_date"]).date(), pd.Timestamp(df.loc[s, "max_date"]).date())
                for s in (C.FIRMS_API_SP, C.FIRMS_API_NRT) if s in df.index}
    except Exception:
        raise RuntimeError(f"respuesta inesperada de FIRMS data_availability: {txt[:300]!r}") from None


def area_grilla(celdas) -> str:
    """bbox de la grilla para la API: west,south,east,north."""
    return ",".join(f"{v:.4f}" for v in (
        celdas["lon"].min() - C.GRID_DLON / 2, celdas["lat"].min() - C.GRID_DLAT / 2,
        celdas["lon"].max() + C.GRID_DLON / 2, celdas["lat"].max() + C.GRID_DLAT / 2))


def _tramo(key, fuente, inicio: date, dias: int, area: str, refrescar: bool) -> pd.DataFrame:
    destino = C.LIVE_CACHE / "firms" / f"{fuente}_{inicio}_{dias}d.csv"
    if refrescar or not destino.exists():
        url = f"{C.FIRMS_API}/area/csv/{key}/{fuente}/{area}/{dias}/{inicio}"
        txt = _get_firms(url, key, destino)
        if not txt.startswith("latitude"):
            destino.unlink(missing_ok=True)
            raise RuntimeError(f"FIRMS respondio para {fuente} {inicio}: {txt[:200]!r}")
        time.sleep(0.5)
    return pd.read_csv(destino, dtype={"acq_time": str, "confidence": str})


def focos_api(key, desde: date, hasta: date, celdas, refrescar_dias: int = 10) -> pd.DataFrame:
    """Focos crudos (fechas UTC desde..hasta) de la grilla, por API. Usa SP
    donde existe y NRT despues; parte los tramos en el borde entre ambos."""
    disp = disponibilidad(key)
    if C.FIRMS_API_NRT not in disp:
        raise RuntimeError(f"FIRMS no informa disponibilidad de {C.FIRMS_API_NRT}: {disp}")
    sp_max = disp.get(C.FIRMS_API_SP, (None, None))[1]
    nrt_min, nrt_max = disp[C.FIRMS_API_NRT]
    # sin datos no es lo mismo que sin fuego: S-NPP dejo de transmitir el
    # 2-nov-2026 y la API seguia respondiendo "0 focos" sin ningun error
    if (hasta - nrt_max).days > FIRMS_ATRASO_MAX:
        raise RuntimeError(f"{C.FIRMS_API_NRT} no tiene datos desde {nrt_max} (se pidio hasta {hasta}): "
                           "el satelite puede estar fuera de servicio")
    area, frames, d = area_grilla(celdas), [], desde
    while d <= hasta:
        fin = min(d + timedelta(days=C.FIRMS_API_DIAS - 1), hasta)
        if sp_max and d <= sp_max < fin:
            fin = sp_max
        fuente = C.FIRMS_API_SP if (sp_max and fin <= sp_max) else C.FIRMS_API_NRT
        if fuente == C.FIRMS_API_NRT and d < nrt_min:
            raise RuntimeError(f"hueco en FIRMS: no hay SP ni NRT para {d} "
                               f"(SP hasta {sp_max}, NRT desde {nrt_min})")
        dias = (fin - d).days + 1
        refrescar = fin >= hoy_utc() - timedelta(days=refrescar_dias)
        frames.append(_tramo(key, fuente, d, dias, area, refrescar).assign(fuente=fuente))
        d = fin + timedelta(days=1)
    f = pd.concat(frames, ignore_index=True)
    # un tramo sin focos llega como CSV con solo el encabezado: pandas lo lee
    # como texto y contamina el tipo de las columnas al concatenar
    for col in ("latitude", "longitude", "frp"):
        f[col] = pd.to_numeric(f[col], errors="coerce")
    return f.dropna(subset=["latitude", "longitude"])[FIRMS_COLS + ["fuente"]]


def poligono_bolivia():
    gj = json.loads(C.BOUNDARY_GEOJSON.read_text())
    return shapely.union_all([shape(f["geometry"]) for f in gj["features"]])


def focos_ventana(desde: date, hasta: date, celdas, poly_scz, historico=False, key=None):
    """Focos procesados como en el entrenamiento, con fecha local en
    [desde, hasta]: archivo anual + API para lo posterior."""
    rango = [("fecha", ">=", pd.Timestamp(desde)), ("fecha", "<=", pd.Timestamp(hasta))]
    partes = [pd.read_parquet(C.FIRES_GRID, filters=rango)]
    partes[0]["fuente"] = "archivo"
    if hasta > ARCHIVO_HASTA:
        if historico:
            raise SystemExit(f"--historico solo tiene focos hasta {ARCHIVO_HASTA}")
        # la API va en fechas UTC: un dia extra cubre la noche local (UTC-4)
        ini = max(desde, ARCHIVO_HASTA + timedelta(days=1))
        fin = min(hasta + timedelta(days=1), hoy_utc())
        crudos = focos_api(key, ini, fin, celdas)
        # el archivo anual es solo Bolivia: la API trae tambien Brasil/Paraguay
        crudos = crudos[shapely.contains_xy(poligono_bolivia(), crudos["longitude"].to_numpy(),
                                            crudos["latitude"].to_numpy())]
        p = focos_en_grilla(procesar_focos(crudos, poly_scz, pd.read_parquet(C.FIXED_SOURCES)), celdas)
        partes.append(p[(p["fecha"] >= pd.Timestamp(desde)) & (p["fecha"] <= pd.Timestamp(hasta))])
    return pd.concat(partes, ignore_index=True)


# --- POWER --------------------------------------------------------------
def power_ventana(desde: date, hasta: date, historico=False, factor_lluvia=None) -> dict:
    """{param: tabla larga de POWER} para [desde, hasta]. Los anios cerrados
    salen de data/raw/power; el anio en curso se baja a la cache (se
    refresca si tiene mas de 6 horas) y queda marcado con en_vivo=True.

    factor_lluvia: divide la lluvia del anio en curso por ese factor. Es una
    correccion MANUAL para cuando POWER publica la lluvia mal escalada (el
    20-oct-2026 vino x24); validar_power() es la que lo detecta."""
    out = {}
    for p in C.POWER_PARAMS:
        partes = []
        for y in range(desde.year, hasta.year + 1):
            arch, en_vivo = C.POWER_DIR / f"{p}_{y}.csv", False
            if not arch.exists():
                if historico:
                    raise SystemExit(f"--historico: falta {arch.name}")
                exigir_grilla_base()
                arch, en_vivo = C.LIVE_CACHE / "power" / f"{p}_{y}.csv", True
                if arch.exists() and time.time() - arch.stat().st_mtime > 6 * 3600:
                    arch.unlink()
                bajar_power(p, y, destino=arch, hasta=min(date(y, 12, 31), hoy_local()))
            partes.append(leer_power(arch).assign(en_vivo=en_vivo))
        df = pd.concat(partes, ignore_index=True)
        df = df[(df["fecha"] >= pd.Timestamp(desde)) & (df["fecha"] <= pd.Timestamp(hasta))].copy()
        if p == "PRECTOTCORR" and factor_lluvia:
            m = df["en_vivo"] & (df[p] != -999)
            df.loc[m, p] = df.loc[m, p] / factor_lluvia
        out[p] = df
    return out


# Control de calidad de POWER en vivo. Tolerancias amplias a proposito:
# atrapan errores de unidades o de procesamiento, no anomalias reales.
QC_RANGO = {"T2M_MAX": (-10, 50), "T2M_MIN": (-15, 40), "RH2M": (0, 100), "PRECTOTCORR": (0, 400),
            "WS2M": (0, 30), "GWETTOP": (0, 1), "GWETROOT": (0, 1), "QV2M": (0, 30), "PS": (60, 110)}
QC_COCIENTE = {"PRECTOTCORR": (1 / 3, 3), "WS2M": (0.5, 2)}      # media en vivo / historica
QC_DIFERENCIA = {"T2M_MAX": 4, "T2M_MIN": 4, "RH2M": 15, "QV2M": 3, "PS": 1.5,
                 "GWETTOP": 0.2, "GWETROOT": 0.2}                # |media en vivo - historica|


def validar_power(pw: dict, celdas) -> list:
    """Compara el anio en curso de POWER con la climatologia de los mismos
    meses (2012-2025, data/processed/clima_mensual.parquet) y revisa rangos
    fisicos. Devuelve la lista de problemas (vacia = ok)."""
    clim = pd.read_parquet(C.CLIMA_MENSUAL)
    scz = celdas.loc[celdas["en_scz"], ["lat", "lon"]].rename(columns={"lat": "LAT", "lon": "LON"})
    problemas = []
    for p, df in pw.items():
        v = df.merge(scz, on=["LAT", "LON"])
        v = v[v[p] != -999]
        lo, hi = QC_RANGO[p]
        fuera = int(((v[p] < lo) | (v[p] > hi)).sum())
        if fuera:
            problemas.append(f"{p}: {fuera} valores fuera de [{lo}, {hi}] (max {v[p].max():.1f})")
        viv = v[v["en_vivo"]]
        if viv.empty:
            continue
        por_mes = viv.groupby(viv["fecha"].dt.month)[p]
        n = por_mes.size()
        actual = float((por_mes.mean() * n).sum() / n.sum())
        historica = float((clim.loc[n.index, p] * n).sum() / n.sum())
        meses = f"meses {n.index.min()}-{n.index.max()}"
        if p in QC_COCIENTE:
            a, b = QC_COCIENTE[p]
            if not a <= actual / historica <= b:
                problemas.append(f"{p}: media {actual:.2f} vs historica {historica:.2f} en {meses} "
                                 f"(x{actual / historica:.1f})")
        elif abs(actual - historica) > QC_DIFERENCIA[p]:
            problemas.append(f"{p}: media {actual:.2f} vs historica {historica:.2f} en {meses}")
    return problemas


# --- Open-Meteo ---------------------------------------------------------
OM_DAILY = [
    "temperature_2m_max", "temperature_2m_min", "relative_humidity_2m_mean",
    "precipitation_sum", "wind_speed_10m_mean", "dew_point_2m_mean",
    "surface_pressure_mean", "soil_moisture_0_to_7cm_mean", "soil_moisture_0_to_100cm_mean",
]


OM_LOTE = 30          # celdas por request (si uno falla se reintenta solo ese lote)
OM_PESO_MINUTO = 450  # el limite gratuito es 600 llamadas/min; dejamos margen
OM_HISTORIA = C.LIVE_CACHE / "open_meteo_historia.parquet"


def _peso(n_celdas, dias):
    """Open-Meteo cuenta cada ubicacion como una llamada, y cada bloque de
    14 dias como otra (https://open-meteo.com/en/terms)."""
    return n_celdas * max(1.0, dias / 14)


def _open_meteo_lote(lote, past_days, forecast_days, intentos=5):
    """Un request para un lote de celdas. El servidor a veces responde 200
    con 'timeoutReached' en vez de JSON (en rachas) o 429 si se paso el
    limite por minuto: en ambos casos se espera y se reintenta."""
    params = {
        "latitude": ",".join(f"{v:.4f}" for v in lote["lat"]),
        "longitude": ",".join(f"{v:.4f}" for v in lote["lon"]),
        "daily": ",".join(OM_DAILY),
        "wind_speed_unit": "ms",
        "timezone": C.TIMEZONE,
        "past_days": past_days,
        "forecast_days": forecast_days,
    }
    motivo = ""
    for i in range(1, intentos + 1):
        try:
            r = requests.get(C.OPEN_METEO_URL, params=params, timeout=120)
            if r.status_code == 429:
                motivo = "429 (limite por minuto)"
                time.sleep(65)
                continue
            r.raise_for_status()
            data = r.json()
        except (requests.RequestException, ValueError) as e:
            motivo = str(e)[:200]
            time.sleep(10 * i)
            continue
        if isinstance(data, dict) and data.get("error"):
            motivo = data.get("reason", "")
            time.sleep(10 * i)
            continue
        data = data if isinstance(data, list) else [data]
        if len(data) != len(lote):
            raise RuntimeError(f"Open-Meteo devolvio {len(data)} ubicaciones para {len(lote)} celdas")
        return data
    raise RuntimeError(f"Open-Meteo fallo {intentos} veces: {motivo}")


def _a_variables_power(om):
    td, p_kpa = om["dew_point_2m_mean"], om["surface_pressure_mean"] / 10
    e = 0.6108 * np.exp(17.27 * td / (td + 237.3))            # presion de vapor (kPa)
    return pd.DataFrame({
        "cell_id": om["cell_id"],
        "fecha": pd.to_datetime(om["time"]),
        "T2M_MAX": om["temperature_2m_max"],
        "T2M_MIN": om["temperature_2m_min"],
        "RH2M": om["relative_humidity_2m_mean"],
        "PRECTOTCORR": om["precipitation_sum"],
        "WS2M": om["wind_speed_10m_mean"] * 0.748,             # 10 m -> 2 m (perfil log, FAO-56)
        "GWETTOP": om["soil_moisture_0_to_7cm_mean"],
        "GWETROOT": om["soil_moisture_0_to_100cm_mean"],
        "QV2M": 622 * e / (p_kpa - 0.378 * e),                 # humedad especifica (g/kg)
        "PS": p_kpa,
    })


def _bajar_open_meteo(celdas, past_days, forecast_days):
    filas, peso_acum = [], 0.0
    peso_lote = _peso(OM_LOTE, past_days + forecast_days)
    for k in range(0, len(celdas), OM_LOTE):
        if peso_acum and peso_acum + peso_lote > OM_PESO_MINUTO:
            print(f"  open-meteo: pausa de 61 s para no pasar el limite por minuto")
            time.sleep(61)
            peso_acum = 0.0
        lote = celdas.iloc[k:k + OM_LOTE]
        data = _open_meteo_lote(lote, past_days, forecast_days)
        filas += [pd.DataFrame(d["daily"]).assign(cell_id=cid) for cid, d in zip(lote["cell_id"], data)]
        peso_acum += _peso(len(lote), past_days + forecast_days)
    return _a_variables_power(pd.concat(filas, ignore_index=True))


def open_meteo(celdas, forecast_days=1) -> pd.DataFrame:
    """Clima diario de Open-Meteo por celda, en las variables de POWER
    (mismos nombres; el empalme corrige escalas, p. ej. humedad del suelo
    volumetrica vs. fraccion de saturacion en GWET*).

    Mantiene una historia local (data/live/cache/open_meteo_historia.parquet):
    la primera corrida baja OPEN_METEO_PAST_DAYS dias; las siguientes, solo
    los ultimos ~7 (los recientes se re-bajan porque el modelo los corrige),
    asi cada corrida diaria pesa ~130 llamadas en vez de ~900."""
    hist = pd.read_parquet(OM_HISTORIA) if OM_HISTORIA.exists() else None
    completa = hist is not None and set(celdas["cell_id"]) <= set(hist["cell_id"])
    if completa:
        atraso = (pd.Timestamp(hoy_local()) - hist["fecha"].max()).days
        past_days = int(min(C.OPEN_METEO_PAST_DAYS, max(7, atraso + 7)))
    else:
        past_days = C.OPEN_METEO_PAST_DAYS
    nuevo = _bajar_open_meteo(celdas, past_days, forecast_days)
    hist = nuevo if hist is None else pd.concat([hist, nuevo], ignore_index=True)
    hist = hist.drop_duplicates(subset=["cell_id", "fecha"], keep="last")
    hist = hist[hist["fecha"] >= hist["fecha"].max() - pd.Timedelta(days=200)]
    OM_HISTORIA.parent.mkdir(parents=True, exist_ok=True)
    hist.sort_values(["fecha", "cell_id"]).to_parquet(OM_HISTORIA, index=False)
    return hist[hist["cell_id"].isin(celdas["cell_id"])].reset_index(drop=True)


LIMITES = {"PRECTOTCORR": (0, None), "RH2M": (0, 100), "GWETTOP": (0, 1),
           "GWETROOT": (0, 1), "WS2M": (0, None), "QV2M": (0, None)}


def empalmar(power_w: pd.DataFrame, om_w: pd.DataFrame, param: str):
    """Llena los dias sin POWER con Open-Meteo llevado a la escala de POWER.

    Por celda se ajusta POWER ~ a + b * OpenMeteo en los dias donde hay
    ambos (~89). La lluvia usa solo un factor (cociente de totales) para no
    inventar lluvia con el intercepto. Devuelve la matriz llenada, la
    mascara de celdas-dia llenadas y un diagnostico (R2 del ajuste)."""
    out, llenado = power_w.copy(), pd.DataFrame(False, index=power_w.index, columns=power_w.columns)
    r2s, n_solape = [], []
    lo, hi = LIMITES.get(param, (None, None))
    for c in power_w.columns:
        y, x = power_w[c], om_w[c]
        hueco = y.isna() & x.notna()
        if not hueco.any():
            continue
        m = y.notna() & x.notna()
        n_solape.append(int(m.sum()))
        if m.sum() >= C.EMPALME_MIN_DIAS and x[m].std() > 0:
            if param == "PRECTOTCORR":
                a, b = 0.0, y[m].sum() / max(x[m].sum(), 1e-6)
            else:
                b, a = np.polyfit(x[m], y[m], 1)
            ajuste = a + b * x[m]
            sst = ((y[m] - y[m].mean()) ** 2).sum()
            r2s.append(float(1 - ((y[m] - ajuste) ** 2).sum() / sst) if sst > 0 else np.nan)
        else:   # poco solape: solo corregir el sesgo medio
            a, b = (float((y[m] - x[m]).mean()) if m.any() else 0.0), 1.0
            r2s.append(np.nan)
        out.loc[hueco, c] = (a + b * x[hueco]).clip(lo, hi).astype(out[c].dtype)
        llenado.loc[hueco, c] = True
    diag = {
        "dias_llenados": int(llenado.any(axis=1).sum()),
        "r2_mediana": round(float(np.nanmedian(r2s)), 3) if r2s and not np.all(np.isnan(r2s)) else None,
        "solape_dias_mediana": int(np.median(n_solape)) if n_solape else 0,
    }
    return out, llenado, diag


# --- chequeo de la MAP_KEY ------------------------------------------------
def chequear():
    key = map_key()
    disp = disponibilidad(key)
    print("MAP_KEY ok. Disponibilidad FIRMS:")
    for s, (a, b) in disp.items():
        print(f"  {s:16s} {a} -> {b}")
    celdas = pd.read_parquet(C.CELLS)
    ayer = hoy_utc() - timedelta(days=1)
    f = focos_api(key, ayer, ayer, celdas, refrescar_dias=99)
    print(f"focos crudos en la grilla el {ayer} (UTC): {len(f):,}")


if __name__ == "__main__":
    if sys.argv[1:] == ["chequear"]:
        chequear()
    else:
        print(__doc__)
