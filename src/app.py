"""
app.py
=====================================================================
Interfaz grafica (Dash) del monitor de riesgo de incendios:

  - mapa de riesgo por zona para el dia elegido, con los focos que el
    satelite detecto ese dia (cuando ya se conocen)
  - detalle de una zona: su probabilidad y por que el modelo se la da
    (contribuciones SHAP agrupadas en factores legibles)
  - zonas con mas riesgo del dia
  - modo sombra: alertas vs. fuego observado dia a dia

Dos tamanos de zona (las grillas de config.RESOLUCIONES que ya tengan
modelo entrenado: 55 x 65 km y, si se corrio WF_RES=025, 27 x 27 km) y dos
fuentes de predicciones, que escribe predict.py:
  - Simulacion historica: data/live[/g025]/historico/ (predict.py --historico)
  - En vivo:              data/live/sombra/ (solo la grilla base por ahora)

La app solo lee esos archivos; los botones "Calcular" y "Predecir hoy"
corren predict.py como proceso aparte con la grilla elegida (WF_RES), igual
que la linea de comandos.

    uv run python src/app.py        # http://127.0.0.1:8050
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import xgboost as xgb
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update

import config as C
import fuentes_vivo as V
from build_dataset import poligono_scz
from train import metricas

# --- paleta (ver src/assets/estilo.css para la del resto de la interfaz) ----
INK, INK2, MUTED, LINE, SURFACE = "#18221D", "#4D5852", "#6F7973", "#D9DED8", "#FAFBF8"
ACCENT = "#234A3B"
BRASA = [[0.0, "#FBF3EC"], [0.15, "#F9DCC4"], [0.30, "#F5B98D"], [0.50, "#EB8A4F"],
         [0.70, "#D2602A"], [0.85, "#A8411A"], [1.0, "#6E2410"]]
SUBE, BAJA = "#C4521E", "#3D7A8A"          # "por que": sube / baja el riesgo
SERIE_OBS, SERIE_ALERTA = "#2a78d6", "#eb6834"
FUENTE = '"Atkinson Hyperlegible Next", system-ui, -apple-system, "Segoe UI", sans-serif'

MODOS = {"historico": "Simulación histórica", "vivo": "En vivo"}
MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
# primer dia objetivo con 400 dias de historia completos, y ultimo del archivo
HIST_MIN = date(C.YEARS[0], 1, 1) + timedelta(days=C.VENTANA_DIAS + C.HORIZON_DIAS)
HIST_MAX = V.ARCHIVO_HASTA + timedelta(days=C.HORIZON_DIAS)

POLY = poligono_scz()


class Grilla:
    """Todo lo de un tamano de zona: celdas, rutas y modelo."""

    def __init__(self, res):
        self.res, self.r = res, C.rutas(res)
        g = C.RESOLUCIONES[res]
        self.dlat, self.dlon, self.km, self.nativa = g["dlat"], g["dlon"], g["km"], g["nativa"]
        self.celdas = celdas = pd.read_parquet(self.r["CELLS"])
        self.scz = celdas[celdas["en_scz"]].set_index("cell_id")
        self.lats, self.lons = np.sort(celdas["lat"].unique()), np.sort(celdas["lon"].unique())
        self._modelo = {}

    def registro_dir(self, modo):
        return self.r["LIVE_HIST"] if modo == "historico" else self.r["LIVE_SOMBRA"]

    def predicciones_dir(self, modo):   # donde predict.py deja <dia>.{csv,png,json}
        return (self.r["LIVE_HIST"] if modo == "historico" else self.r["DATA_LIVE"]) / "predicciones"

    def modelo(self):
        v = self.r["MODEL_PATH"].stat().st_mtime_ns
        if self._modelo.get("v") != v:
            bst = xgb.Booster()
            bst.load_model(self.r["MODEL_PATH"])
            umbral = json.loads(self.r["METRICS_JSON"].read_text())["umbral_alerta"]
            version = hashlib.sha1(self.r["MODEL_PATH"].read_bytes()).hexdigest()[:10]
            self._modelo = dict(v=v, bst=bst, umbral=umbral, version=version)
        return self._modelo["bst"], self._modelo["umbral"], self._modelo["version"]


GRILLAS = {res: Grilla(res) for res in C.RESOLUCIONES
           if C.rutas(res)["CELLS"].exists() and C.rutas(res)["MODEL_PATH"].exists()}
if not GRILLAS:
    raise SystemExit("No hay modelo entrenado: corre primero `uv run snakemake -c1`.")
GRILLA_INICIAL = "base" if "base" in GRILLAS else next(iter(GRILLAS))


def grilla(res) -> Grilla:
    return GRILLAS.get(res) or GRILLAS[GRILLA_INICIAL]


# --- formato -----------------------------------------------------------------
def fecha_txt(d) -> str:
    d = pd.Timestamp(d)
    return f"{d.day} {MESES[d.month - 1]} {d.year}"


def pct(p) -> str:
    p = float(p)
    return "< 1 %" if p < 0.005 else f"{p * 100:.0f} %"


def zona_txt(g, cell_id) -> str:
    r = g.scz.loc[int(cell_id)]
    lat, lon = abs(r["lat"]), abs(r["lon"])
    return f"{lat:.1f}° S, {lon:.1f}° O".replace(".", ",")


def num(v, dec=0) -> str:
    return f"{v:,.{dec}f}".replace(",", " ").replace(".", ",")


# factores del modelo en lenguaje del usuario; los que van juntos se suman
FACTORES = {
    "focos_hoy": ("Focos en la zona ese día", lambda v: num(v)),
    "focos_7d": ("Focos en la zona, últimos 7 días", lambda v: num(v)),
    "focos_30d": ("Focos en la zona, últimos 30 días", lambda v: num(v)),
    "focos_365d": ("Focos en la zona, último año", lambda v: num(v)),
    "focos_anio_pasado": ("Focos en esta época el año pasado", lambda v: num(v)),
    "dias_desde_foco": ("Días desde el último foco", lambda v: "más de un año" if v >= 365 else num(v)),
    "focos_vecinos_hoy": ("Focos en zonas vecinas ese día", lambda v: num(v)),
    "focos_vecinos_7d": ("Focos en zonas vecinas, 7 días", lambda v: num(v)),
    "prectotcorr": ("Lluvia del día", lambda v: f"{num(v, 1)} mm"),
    "lluvia_7d": ("Lluvia de los últimos 7 días", lambda v: f"{num(v)} mm"),
    "lluvia_7a14d": ("Lluvia de hace 7 a 14 días", lambda v: f"{num(v)} mm"),
    "lluvia_30d": ("Lluvia del último mes", lambda v: f"{num(v)} mm"),
    "lluvia_90d": ("Lluvia de los últimos 3 meses", lambda v: f"{num(v)} mm"),
    "dias_sin_lluvia": ("Días seguidos sin lluvia", lambda v: num(v)),
    "t2m_max": ("Temperatura máxima", lambda v: f"{num(v)} °C"),
    "t2m_min": ("Temperatura mínima", lambda v: f"{num(v)} °C"),
    "t2m_max_media_7d": ("Temperatura máxima, media de 7 días", lambda v: f"{num(v)} °C"),
    "amplitud_termica": ("Diferencia entre día y noche", lambda v: f"{num(v)} °C"),
    "rh2m": ("Humedad del aire", lambda v: f"{num(v)} %"),
    "rh2m_media_7d": ("Humedad del aire, media de 7 días", lambda v: f"{num(v)} %"),
    "qv2m": ("Humedad específica del aire", lambda v: f"{num(v, 1)} g/kg"),
    "vpd_aprox": ("Sequedad del aire", lambda v: f"{num(v, 1)} kPa"),
    "vpd_media_7d": ("Sequedad del aire, media de 7 días", lambda v: f"{num(v, 1)} kPa"),
    "ws2m": ("Viento", lambda v: f"{num(v, 1)} m/s"),
    "ws2m_media_7d": ("Viento, media de 7 días", lambda v: f"{num(v, 1)} m/s"),
    "gwettop": ("Humedad del suelo superficial", lambda v: f"{num(v * 100)} %"),
    "gwettop_media_7d": ("Humedad del suelo, media de 7 días", lambda v: f"{num(v * 100)} %"),
    "gwettop_cambio_7d": ("Cambio de humedad del suelo en 7 días", lambda v: f"{num(v * 100, 0)} pts"),
    "gwetroot": ("Humedad del suelo profundo", lambda v: f"{num(v * 100)} %"),
    "ps": ("Presión atmosférica", lambda v: f"{num(v, 1)} kPa"),
}
GRUPOS = {"Época del año": ["doy_sin", "doy_cos", "mes"],
          "Ubicación de la zona": ["lat", "lon", "frac_area"]}


# --- lectura de datos (cacheada por fecha de modificacion) -------------------
_cache: dict = {}


def _leer(path, **kw):
    if not path.exists():
        return None
    clave = (str(path), path.stat().st_mtime_ns, repr(kw))
    if clave not in _cache:
        try:
            _cache[clave] = pd.read_parquet(path, **kw)
        except Exception:      # se esta escribiendo en este momento
            return None
    return _cache[clave]


def registro(g, modo):
    return _leer(g.registro_dir(modo) / "predicciones.parquet")


def dias_disponibles(g, modo):
    reg = registro(g, modo)
    if reg is None or reg.empty:
        return []
    return sorted(reg["fecha_objetivo"].dt.date.unique())


def prediccion(g, modo, dia):
    reg = registro(g, modo)
    if reg is None:
        return None
    d = reg[reg["fecha_objetivo"] == pd.Timestamp(dia)]
    return d if len(d) else None


def info_dia(g, modo, dia):
    p = g.predicciones_dir(modo) / f"{dia}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def focos_dia(g, modo, dia):
    """Puntos de focos detectados en Santa Cruz el dia objetivo (solo para
    la simulacion: en vivo el archivo anual todavia no existe)."""
    if modo != "historico" or dia > V.ARCHIVO_HASTA:
        return None
    d = pd.Timestamp(dia)
    f = _leer(g.r["FIRES_GRID"], columns=["latitude", "longitude", "fecha", "cell_id", "en_scz"],
              filters=[("fecha", "==", d)])
    return None if f is None else f[f["en_scz"]]


def observado(g, modo, desde, hasta):
    """Focos observados por (fecha_objetivo, cell_id) en Santa Cruz."""
    if modo == "historico":
        hasta = min(hasta, V.ARCHIVO_HASTA)
        if hasta < desde:
            return None
        f = _leer(g.r["FIRES_GRID"], columns=["fecha", "cell_id", "en_scz"],
                  filters=[("fecha", ">=", pd.Timestamp(desde)), ("fecha", "<=", pd.Timestamp(hasta))])
        if f is None:
            return None
        f = f[f["en_scz"]]
        return (f.groupby(["fecha", "cell_id"]).size().rename("focos_observados")
                 .rename_axis(["fecha_objetivo", "cell_id"]).reset_index())
    obs = _leer(g.r["LIVE_SOMBRA"] / "observado.parquet")   # lo escribe evaluar_sombra.py
    return None if obs is None else obs[["fecha_objetivo", "cell_id", "focos_observados"]]


def vector(g, modo, dia, cell_id):
    """Las features que vio el modelo para (dia objetivo, zona)."""
    bst, *_ = g.modelo()
    f = _leer(g.registro_dir(modo) / "features.parquet")
    if f is not None:
        fila = f[(f["fecha_objetivo"] == pd.Timestamp(dia)) & (f["cell_id"] == int(cell_id))]
        if len(fila):
            return fila.iloc[0][bst.feature_names]
    if modo == "historico":    # las simulaciones viejas no guardaban el vector
        t = pd.Timestamp(dia) - pd.Timedelta(days=C.HORIZON_DIAS)
        fila = pd.read_parquet(g.r["DATASET"], columns=["fecha", "cell_id"] + bst.feature_names,
                               filters=[("fecha", "==", t), ("cell_id", "==", int(cell_id))])
        if len(fila):
            return fila.iloc[0][bst.feature_names]
    return None


def factores(g, fila):
    """Contribuciones SHAP (log-odds) agrupadas en factores legibles."""
    bst, *_ = g.modelo()
    x = pd.DataFrame([fila.astype("float64").to_numpy()], columns=bst.feature_names)
    contrib = pd.Series(bst.predict(xgb.DMatrix(x), pred_contribs=True)[0][:-1], index=bst.feature_names)
    filas = []
    for nombre, cols in GRUPOS.items():
        filas.append((nombre, float(contrib[cols].sum()), ""))
    for col, (nombre, fmt) in FACTORES.items():
        if col in contrib:
            filas.append((nombre, float(contrib[col]), fmt(float(fila[col])) if pd.notna(fila[col]) else "sin dato"))
    df = pd.DataFrame(filas, columns=["factor", "efecto", "valor"])
    return df.reindex(df["efecto"].abs().sort_values(ascending=False).index)


# --- estado de las fuentes en vivo y drift -------------------------------------
_memo: dict = {}


def _memo_de(clave, segundos, fn):
    ahora = time.time()
    if clave in _memo and ahora - _memo[clave][0] < segundos:
        return _memo[clave][1]
    valor = fn()
    _memo[clave] = (ahora, valor)
    return valor


def estado_vivo(refrescar=False):
    """FIRMS (key y hasta donde llega) y POWER (hasta donde llega y si pasa el
    control de calidad), como lo veria predict.py ahora. Cacheado unos minutos."""
    if refrescar:
        _memo.clear()
    est = {"key": bool(V.map_key(requerida=False))}
    if est["key"]:
        try:
            est["firms"] = _memo_de("firms", 3600, lambda: V.disponibilidad(V.map_key()))
        except Exception as e:
            est["firms_error"] = str(e)[:300]
    try:
        t = V.hoy_local() - timedelta(days=C.HORIZON_DIAS)
        pw = _memo_de("power", 1800, lambda: V.power_ventana(t - timedelta(days=C.VENTANA_DIAS), t))
        lluvia = pw["PRECTOTCORR"]
        est["power_hasta"] = lluvia.loc[lluvia["PRECTOTCORR"] != -999, "fecha"].max()
        est["power_problemas"] = V.validar_power(pw, grilla("base").celdas)
    except (SystemExit, Exception) as e:
        est["power_error"] = str(e)[:300]
    return est


def ultima_vivo(g):
    """Resumen (.json) de la ultima prediccion en vivo de la grilla."""
    jsons = sorted(g.predicciones_dir("vivo").glob("*.json"))
    if not jsons:
        return None, {}
    return date.fromisoformat(jsons[-1].stem), json.loads(jsons[-1].read_text())


def drift_de(g, modo):
    p = g.registro_dir(modo) / "drift.json"
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except ValueError:          # se esta escribiendo
        return None


def nombre_factor(col):
    return FACTORES[col][0] if col in FACTORES else col


def valor_factor(col, v):
    return FACTORES[col][1](float(v)) if col in FACTORES else num(v, 1)


CLIMA_TXT = {"power": "NASA POWER", "open-meteo (empalmado)": "Open-Meteo ajustado a POWER"}


def problema_txt(pr):
    """Mensajes de validar_power() en lenguaje comun (el resto pasa igual)."""
    if not pr.startswith("PRECTOTCORR"):
        return pr
    m = re.search(r"\(x([\d.]+)\)", pr)
    if m:
        return f"la lluvia de este año sale {float(m[1]):.0f} veces más alta que lo normal para estos meses"
    m = re.search(r"(\d+) valores fuera de .* \(max ([\d.]+)\)", pr)
    if m:
        return f"hay {num(int(m[1]))} datos de lluvia imposibles (hasta {num(float(m[2]))} mm en un día)"
    return pr


# --- figuras -----------------------------------------------------------------
# El mapa es un grafico propio (sin teselas): la grilla de zonas como heatmap
# sobre ejes lon/lat, con los limites de Bolivia y algunas ciudades. No
# depende de servicios externos ni de claves, y la tipografia es la de la app.
# ciudades de referencia (verificadas dentro del poligono de Santa Cruz)
CIUDADES = {  # en orden de importancia: en pantallas chicas solo se nombran las 6 primeras
    "Santa Cruz de la Sierra": (-17.78, -63.18), "San Ignacio de Velasco": (-16.37, -60.96),
    "Puerto Suárez": (-18.96, -57.80), "Camiri": (-20.05, -63.52), "Ascensión de Guarayos": (-15.89, -63.19),
    "Roboré": (-18.33, -59.76), "Concepción": (-16.13, -62.03), "San José de Chiquitos": (-17.85, -60.75),
    "San Matías": (-16.36, -58.40), "Vallegrande": (-18.49, -64.11)}
VECINOS = {"Beni": (-13.9, -64.4), "Cochabamba": (-17.6, -65.3), "Chuquisaca": (-20.0, -64.9),
           "Brasil": (-15.6, -57.6), "Paraguay": (-20.7, -59.6)}


def _lineas(geoms):
    xs, ys = [], []
    for g in geoms:
        for parte in getattr(g, "geoms", [g]):
            x, y = parte.exterior.xy
            xs += list(x) + [None]
            ys += list(y) + [None]
    return xs, ys


def _departamentos():
    gj = json.loads(C.BOUNDARY_GEOJSON.read_text())
    from shapely.geometry import shape
    return _lineas([shape(f["geometry"]) for f in gj["features"] if f["properties"]["shapeName"] != C.DEPARTAMENTO])


CONTORNO = _lineas([POLY])
OTROS_DEPTOS = _departamentos()


def _bordes(g, ids):
    xs, ys = [], []
    for cid in ids:
        r = g.scz.loc[int(cid)]
        x0, x1 = r["lon"] - g.dlon / 2, r["lon"] + g.dlon / 2
        y0, y1 = r["lat"] - g.dlat / 2, r["lat"] + g.dlat / 2
        xs += [x0, x1, x1, x0, x0, None]
        ys += [y0, y0, y1, y1, y0, None]
    return xs, ys


def _matriz(g, d, col):
    m = d.pivot_table(index="lat", columns="lon", values=col, aggfunc="first")
    return m.reindex(index=g.lats, columns=g.lons)


def fig_mapa(g, pred, umbral, sel=None, focos=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=OTROS_DEPTOS[0], y=OTROS_DEPTOS[1], mode="lines",
                             line=dict(color=LINE, width=1), hoverinfo="skip"))
    if pred is not None:
        d = pred.copy()
        d["zona"] = d["cell_id"].map(lambda c: zona_txt(g, c))
        d["prob_txt"] = d["prob"].map(pct)
        d["estado"] = np.where(d["alerta"], "en alerta", "sin alerta")
        z = _matriz(g, d, "prob")
        extra = np.dstack([_matriz(g, d, c).to_numpy(dtype=object)
                           for c in ("zona", "prob_txt", "estado", "focos_hoy", "focos_7d", "dias_sin_lluvia")])
        fig.add_trace(go.Heatmap(
            x=g.lons, y=g.lats, z=z.to_numpy(), zmin=0, zmax=1, colorscale=BRASA, showscale=False,
            xgap=2 if g.nativa else 1, ygap=2 if g.nativa else 1, hoverongaps=False, customdata=extra,
            hovertemplate=("<b>%{customdata[0]}</b><br>Riesgo %{customdata[1]}, %{customdata[2]}"
                           "<br>Focos el día anterior: %{customdata[3]:.0f}"
                           "<br>Focos en 7 días: %{customdata[4]:.0f}"
                           "<br>Días sin lluvia: %{customdata[5]:.0f}<extra></extra>"),
        ))
        xs, ys = _bordes(g, d.loc[d["alerta"], "cell_id"])
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=INK, width=1.6), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=CONTORNO[0], y=CONTORNO[1], mode="lines",
                             line=dict(color=INK2, width=1.4), hoverinfo="skip"))
    if focos is not None and len(focos):
        fig.add_trace(go.Scattergl(x=focos["longitude"], y=focos["latitude"], mode="markers",
                                   marker=dict(size=3, color="#1F3A5F", opacity=0.5), hoverinfo="skip"))
    if sel is not None and pred is not None:
        xs, ys = _bordes(g, [sel])
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=ACCENT, width=3.5), hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=[v[1] for v in CIUDADES.values()], y=[v[0] for v in CIUDADES.values()], mode="markers",
        hoverinfo="skip", marker=dict(size=5, color=INK, line=dict(color=SURFACE, width=1.5))))
    for nombre, (la, lo) in CIUDADES.items():
        fig.add_annotation(x=lo, y=la, text=nombre, showarrow=False, yshift=11,
                           font=dict(family=FUENTE, size=11, color=INK),
                           bgcolor="rgba(250,251,248,0.82)", borderpad=1)
    fig.add_trace(go.Scatter(
        x=[v[1] for v in VECINOS.values()], y=[v[0] for v in VECINOS.values()], mode="text",
        text=list(VECINOS), hoverinfo="skip", textfont=dict(family=FUENTE, size=12, color=MUTED)))
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0), showlegend=False, dragmode="pan",
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, uirevision="mapa",
        xaxis=dict(range=[-66.2, -56.6], visible=False, constrain="domain"),
        # escala lat/lon a ~17 S, para que las zonas no se vean estiradas
        yaxis=dict(range=[-21.2, -12.9], visible=False, scaleanchor="x", scaleratio=1 / np.cos(np.radians(17)),
                   constrain="domain"),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=LINE, font=dict(family=FUENTE, color=INK)),
    )
    return fig


def lista_factores(df, n=7):
    d = df.head(n)
    tope = max(float(d["efecto"].abs().max()), 1e-6)
    filas = [html.Div(className="factores-ejes", **{"aria-hidden": "true"},
                      children=[html.Span("baja el riesgo"), html.Span("sube el riesgo")])]
    for r in d.itertuples():
        sube = r.efecto > 0
        ancho = f"{abs(r.efecto) / tope * 100:.0f}%"
        relleno = html.Span(className="factor-relleno " + ("sube" if sube else "baja"), style={"width": ancho})
        filas.append(html.Div(
            className="factor", title=f"{'Sube' if sube else 'Baja'} el riesgo ({r.efecto:+.2f} en log-odds)",
            children=[
                html.Div(className="factor-texto", children=[
                    html.Span(r.factor), html.Span(r.valor, className="factor-valor")]),
                html.Div(className="factor-barra", children=[
                    html.Div(className="mitad izq", children=None if sube else relleno),
                    html.Div(className="mitad der", children=relleno if sube else None),
                ]),
            ]))
    return filas


def fig_sombra(diario):
    fechas = pd.to_datetime(diario["fecha_objetivo"])
    paso = max(1, round(len(fechas) / 9))
    marcas = fechas.iloc[::paso]
    fig = go.Figure()
    for col, nombre, color in (("celdas_con_foco", "Zonas con fuego (observado)", SERIE_OBS),
                               ("alertas", "Zonas en alerta (predicho)", SERIE_ALERTA)):
        fig.add_trace(go.Scatter(x=diario["fecha_objetivo"], y=diario[col], name=nombre, mode="lines",
                                 line=dict(color=color, width=2),
                                 hovertemplate="%{y:.0f} zonas<extra>" + nombre + "</extra>"))
    fig.update_layout(
        height=260, margin=dict(l=40, r=16, t=8, b=32), hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FUENTE, size=13, color=INK2),
        legend=dict(orientation="h", y=1.12, x=0, font=dict(color=INK)),
        xaxis=dict(showgrid=False, linecolor=LINE, tickvals=marcas,
                   ticktext=[f"{d.day} {MESES[d.month - 1]}" for d in marcas], hoverformat="%d/%m/%Y"),
        yaxis=dict(gridcolor=LINE, zeroline=False, rangemode="tozero", title=None),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=LINE, font=dict(family=FUENTE, color=INK)),
    )
    return fig


def fig_semanal(semanas):
    d = pd.DataFrame(semanas)
    d["etiqueta"] = [f"{fecha_txt(a)[:-5]} – {fecha_txt(b)[:-5]}" for a, b in zip(d["desde"], d["hasta"])]
    fig = go.Figure()
    for col, nombre, color in (("pr_auc", "Modelo", SERIE_ALERTA),
                               ("pr_auc_persistencia", "Persistencia (fuego de la última semana)", SERIE_OBS)):
        fig.add_trace(go.Scatter(x=d["etiqueta"], y=d[col], name=nombre, mode="lines+markers",
                                 line=dict(color=color, width=2), marker=dict(size=8),
                                 hovertemplate="PR-AUC %{y:.2f}<extra>" + nombre + "</extra>"))
    fig.update_layout(
        height=220, margin=dict(l=40, r=16, t=8, b=32), hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FUENTE, size=13, color=INK2),
        legend=dict(orientation="h", y=1.18, x=0, font=dict(color=INK)),
        xaxis=dict(showgrid=False, linecolor=LINE, type="category"),
        yaxis=dict(gridcolor=LINE, zeroline=False, range=[0, 1], title=None),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=LINE, font=dict(family=FUENTE, color=INK)),
    )
    return fig


# --- app -----------------------------------------------------------------
app = Dash(
    __name__, title="Riesgo de incendio en Santa Cruz", suppress_callback_exceptions=True,
    external_stylesheets=["https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible+Next:wght@400;600;700&display=swap"],
)

leyenda = html.Div(className="leyenda", children=[
    html.Div(className="leyenda-escala", children=[
        html.Span("Riesgo de foco"),
        html.Div(className="rampa", **{"aria-hidden": "true"}),
        html.Div(className="rampa-marcas", children=[html.Span("0 %"), html.Span("50 %"), html.Span("100 %")]),
    ]),
    html.Div(className="leyenda-items", children=[
        html.Span([html.I(className="marca marca-alerta"), "borde oscuro: zona en alerta"]),
        html.Span(id="leyenda-focos", children=[html.I(className="marca marca-foco"), "puntos: focos detectados ese día"]),
    ]),
])

app.layout = html.Div(className="app", children=[
    html.Header(className="barra", children=[
        html.Div(children=[
            html.H1("Riesgo de incendio en Santa Cruz"),
            html.P(id="estado-modelo", className="sub"),
        ]),
        html.Div(className="controles", children=[
            dcc.RadioItems(id="grilla", className="modo", value=GRILLA_INICIAL, inline=True,
                           options=[{"label": f"Zonas de {g.km} km", "value": res} for res, g in GRILLAS.items()],
                           style={} if len(GRILLAS) > 1 else {"display": "none"}),
            dcc.RadioItems(id="modo", className="modo", value="historico", inline=True,
                           options=[{"label": v, "value": k} for k, v in MODOS.items()]),
        ]),
    ]),
    html.Main(className="tablero", children=[
        html.Section(className="mapa", **{"aria-label": "Mapa de riesgo por zona"}, children=[
            dcc.Graph(id="mapa", className="mapa-graf", figure=fig_mapa(grilla(GRILLA_INICIAL), None, None),
                      config={"displayModeBar": False, "scrollZoom": True, "responsive": True,
                              "doubleClick": "reset"}),
            leyenda,
        ]),
        html.Aside(className="panel", children=[
            html.Div(className="dia", children=[
                html.Button("‹", id="dia-ant", className="paso", title="Día anterior", **{"aria-label": "Día anterior"}),
                dcc.DatePickerSingle(id="fecha", display_format="DD/MM/YYYY", first_day_of_week=1,
                                     className="selector-fecha"),
                html.Button("›", id="dia-sig", className="paso", title="Día siguiente", **{"aria-label": "Día siguiente"}),
            ]),
            html.P(id="resumen", className="resumen"),
            dcc.Loading(type="dot", color=ACCENT, children=html.Div(id="accion", className="accion")),
            html.Section(id="estado-datos", className="estado", style={"display": "none"}),
            html.Section(className="zona", children=[
                html.H2(id="zona-titulo"),
                html.P(id="zona-prob", className="zona-prob"),
                html.Div(id="porque", className="factores"),
                html.P(id="zona-nota", className="nota"),
            ]),
            html.Section(className="ranking", children=[
                html.H2("Zonas con más riesgo"),
                html.Ol(id="ranking"),
            ]),
        ]),
    ]),
    html.Section(className="sombra", children=[
        html.H2("Cómo le viene yendo al modelo"),
        html.P(id="sombra-resumen", className="sombra-resumen"),
        dcc.Graph(id="sombra-graf", style={"height": "280px"},
                  config={"displayModeBar": False, "responsive": True}),
        html.P("Toca un día del gráfico para verlo en el mapa.", id="sombra-nota", className="nota"),
        html.Div(id="drift", className="drift"),
    ]),
    dcc.Store(id="zona-sel"),
    dcc.Store(id="refrescar", data={"n": 0, "dia": None}),
])


@app.callback(Output("fecha", "date"), Output("fecha", "min_date_allowed"), Output("fecha", "max_date_allowed"),
              Input("grilla", "value"), Input("modo", "value"), Input("refrescar", "data"),
              Input("dia-ant", "n_clicks"), Input("dia-sig", "n_clicks"), Input("sombra-graf", "clickData"),
              State("fecha", "date"))
def elegir_fecha(res, modo, refrescar, _ant, _sig, click, actual):
    dias = dias_disponibles(grilla(res), modo)
    if modo == "historico":
        lo, hi = HIST_MIN, HIST_MAX
    else:
        lo, hi = date(C.YEARS[-1] + 1, 1, 1), V.hoy_local()
    disparo = ctx.triggered_id
    actual = date.fromisoformat(actual) if actual else None
    if disparo == "refrescar" and refrescar.get("dia"):
        nuevo = date.fromisoformat(refrescar["dia"])
    elif disparo in ("dia-ant", "dia-sig") and actual:
        paso = -1 if disparo == "dia-ant" else 1
        candidatos = [d for d in dias if (d < actual if paso < 0 else d > actual)]
        nuevo = (max(candidatos) if paso < 0 else min(candidatos)) if candidatos else actual + timedelta(days=paso)
    elif disparo == "sombra-graf" and click:
        nuevo = pd.Timestamp(click["points"][0]["x"]).date()
    elif disparo == "grilla" and actual and actual in dias:
        nuevo = actual          # mismo dia en la otra grilla, si ya esta calculado
    elif disparo in ("modo", "grilla") or not actual:
        nuevo = dias[-1] if dias else (hi if modo == "vivo" else date(2025, 9, 11))
    else:
        nuevo = actual
    nuevo = min(max(nuevo, lo), hi)
    return nuevo.isoformat(), lo.isoformat(), hi.isoformat()


@app.callback(Output("zona-sel", "data"),
              Input("mapa", "clickData"), Input({"tipo": "zona", "id": ALL}, "n_clicks"),
              Input("grilla", "value"), prevent_initial_call=True)
def elegir_zona(click, _filas, res):
    if ctx.triggered_id == "grilla":
        return None
    if ctx.triggered_id == "mapa":
        g = grilla(res)
        pts = (click or {}).get("points") or []
        if pts and "x" in pts[0] and "y" in pts[0]:
            r = g.scz[(np.isclose(g.scz["lon"], pts[0]["x"])) & (np.isclose(g.scz["lat"], pts[0]["y"]))]
            if len(r):
                return int(r.index[0])
        return no_update
    if isinstance(ctx.triggered_id, dict) and any(_filas):
        return int(ctx.triggered_id["id"])
    return no_update


@app.callback(Output("mapa", "figure"), Output("resumen", "children"), Output("ranking", "children"),
              Output("estado-modelo", "children"), Output("leyenda-focos", "style"),
              Input("grilla", "value"), Input("modo", "value"), Input("fecha", "date"),
              Input("zona-sel", "data"), Input("refrescar", "data"), prevent_initial_call=True)
def dibujar_dia(res, modo, fecha, sel, _r):
    g = grilla(res)
    _, umbral, version = g.modelo()
    estado = (f"Modelo {version}, alerta desde {pct(umbral)} de riesgo. "
              f"Cada zona mide unos {g.km} km ({len(g.scz)} zonas).")
    if not fecha:
        return fig_mapa(g, None, umbral), "", [], estado, {"display": "none"}
    dia = date.fromisoformat(fecha)
    pred = prediccion(g, modo, dia)
    if pred is None:
        return fig_mapa(g, None, umbral), f"No hay predicción para el {fecha_txt(dia)}.", [], estado, {"display": "none"}

    focos = focos_dia(g, modo, dia)
    sel = sel if sel in set(pred["cell_id"]) else int(pred.loc[pred["prob"].idxmax(), "cell_id"])
    n_alerta = int(pred["alerta"].sum())
    partes = [html.Strong(f"{fecha_txt(dia)}: "),
              f"{n_alerta} de {len(pred)} zonas en alerta."]
    if focos is not None:
        con_fuego = set(focos["cell_id"])
        aciertos = int(pred.loc[pred["alerta"], "cell_id"].isin(con_fuego).sum())
        if len(focos):
            partes += [f" El satélite detectó {num(len(focos))} focos en {len(con_fuego)} zonas; ",
                       f"{aciertos} de ellas estaban en alerta."]
        else:
            partes += [" El satélite no detectó focos ese día."]
    else:
        info = info_dia(g, modo, dia)
        if info:
            partes += [f" Datos de focos hasta el {fecha_txt(info['focos_ultima_fecha'])}"
                       if info.get("focos_ultima_fecha") else "",
                       f", clima del día anterior: {CLIMA_TXT.get(info.get('clima_dia_t'), info.get('clima_dia_t', '?'))}."]
        partes += [" Lo que pasó realmente se sabe al día siguiente."]

    top = pred.sort_values("prob", ascending=False).head(10)
    filas = [html.Li(html.Button(
        id={"tipo": "zona", "id": int(r.cell_id)},
        className="fila" + (" fila-sel" if int(r.cell_id) == sel else ""),
        children=[html.Span(zona_txt(g, r.cell_id), className="fila-zona"),
                  html.Span(className="fila-barra", children=html.Span(style={"width": f"{r.prob * 100:.0f}%"})),
                  html.Span(pct(r.prob), className="fila-prob")]))
        for r in top.itertuples()]
    estilo_focos = {} if focos is not None else {"display": "none"}
    return fig_mapa(g, pred, umbral, sel, focos), partes, filas, estado, estilo_focos


@app.callback(Output("zona-titulo", "children"), Output("zona-prob", "children"),
              Output("porque", "children"), Output("porque", "style"), Output("zona-nota", "children"),
              Input("grilla", "value"), Input("modo", "value"), Input("fecha", "date"),
              Input("zona-sel", "data"), Input("refrescar", "data"))
def detalle_zona(res, modo, fecha, sel, _r):
    g = grilla(res)
    vacio = None
    pred = prediccion(g, modo, date.fromisoformat(fecha)) if fecha else None
    if pred is None:
        return "", "", vacio, {"display": "none"}, ""
    if sel not in set(pred["cell_id"]):
        sel = int(pred.loc[pred["prob"].idxmax(), "cell_id"])
    fila = pred[pred["cell_id"] == sel].iloc[0]
    estado = "en alerta" if fila["alerta"] else "sin alerta"
    titulo = f"Zona {zona_txt(g, sel)}"
    prob = [html.Span(pct(fila["prob"]), className="zona-cifra"), f" de riesgo, {estado}"]
    v = vector(g, modo, date.fromisoformat(fecha), sel)
    if v is None:
        return titulo, prob, vacio, {"display": "none"}, "No hay detalle de factores para esta predicción."
    nota = ("Por qué: cada barra es cuánto empuja ese factor el riesgo de esta zona hacia arriba o "
            "hacia abajo, comparado con un día y una zona promedio.")
    return titulo, prob, lista_factores(factores(g, v)), {}, nota


@app.callback(Output("accion", "children"),
              Input("grilla", "value"), Input("modo", "value"), Input("fecha", "date"), Input("refrescar", "data"))
def mostrar_accion(res, modo, fecha, refrescar):
    if not fecha:
        return None
    g = grilla(res)
    dia = date.fromisoformat(fecha)
    msg = (refrescar.get("msg") if refrescar.get("modo") == modo and refrescar.get("res") == res
           and refrescar.get("dia") in (None, fecha) else None)
    hijos = []
    if msg:
        hijos.append(html.Pre(msg, className="aviso"))
    if modo == "vivo" and not g.nativa:
        hijos.append(html.P(f"Las zonas de {g.km} km todavía no se usan en vivo: el control de calidad del "
                            "clima está validado solo en las de 55 × 65 km. Usa la simulación histórica.",
                            className="nota"))
        return hijos
    if prediccion(g, modo, dia) is None:
        if modo == "historico":
            hijos.append(html.P("Este día todavía no se simuló. Calcularlo tarda unos segundos.", className="nota"))
            hijos.append(html.Button("Calcular este día", id="calcular", className="boton"))
        else:
            hijos.append(html.P("Todavía no hay predicción en vivo para este día.", className="nota"))
    if modo == "vivo":
        hijos.append(html.Button("Predecir hoy con los datos de ayer", id="predecir-hoy", className="boton"))
        problemas = estado_vivo().get("power_problemas") or []
        if any(pr.startswith("PRECTOTCORR") for pr in problemas):
            hijos.append(html.Button("Predecir corrigiendo la lluvia de POWER (÷ 24)", id="predecir-corregido",
                                     className="boton boton-secundario"))
            hijos.append(html.P("POWER está publicando la lluvia de este año 24 veces más alta. La corrección "
                                "queda anotada en la predicción.", className="nota"))
        hijos.append(html.P("Baja los focos y el clima más recientes: puede tardar un par de minutos.",
                            className="nota"))
    return hijos


def _correr(res, t, historico, factor_lluvia=None):
    """Corre predict.py como proceso aparte con la grilla elegida (WF_RES);
    devuelve None si salio bien o el mensaje de error para mostrar."""
    cmd = [sys.executable, str(C.ROOT / "src" / "predict.py"), "--fecha", t.isoformat()]
    if historico:
        cmd.append("--historico")
    if factor_lluvia:
        cmd += ["--factor-lluvia-power", str(factor_lluvia)]
    env = {**os.environ, "WF_RES": res}
    try:
        r = subprocess.run(cmd, cwd=C.ROOT, env=env, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        return "predict.py tardó más de 30 minutos; revisa la conexión con FIRMS y POWER."
    if r.returncode == 0:
        return None
    lineas = [l for l in (r.stderr or r.stdout).strip().splitlines() if l.strip()]
    # SystemExit deja el mensaje como ultimas lineas; un error inesperado, su traza
    msg = "\n".join(lineas[-6:]) if lineas else f"predict.py terminó con código {r.returncode}"
    return msg.replace("o corre con --historico.", "o usa la simulación histórica.")


@app.callback(Output("refrescar", "data", allow_duplicate=True),
              Input("calcular", "n_clicks"), State("grilla", "value"), State("fecha", "date"),
              State("refrescar", "data"), prevent_initial_call=True)
def calcular(n, res, fecha, r):
    if not n:
        return no_update
    objetivo = date.fromisoformat(fecha)
    msg = _correr(res, objetivo - timedelta(days=C.HORIZON_DIAS), historico=True)
    return {"n": r["n"] + 1, "dia": fecha, "modo": "historico", "res": res, "msg": msg}


@app.callback(Output("refrescar", "data", allow_duplicate=True),
              Input("predecir-hoy", "n_clicks"), State("grilla", "value"), State("refrescar", "data"),
              prevent_initial_call=True)
def predecir_hoy(n, res, r):
    if not n:
        return no_update
    hoy = V.hoy_local()
    msg = _correr(res, hoy - timedelta(days=C.HORIZON_DIAS), historico=False)
    return {"n": r["n"] + 1, "dia": None if msg else hoy.isoformat(), "modo": "vivo", "res": res, "msg": msg}


@app.callback(Output("refrescar", "data", allow_duplicate=True),
              Input("predecir-corregido", "n_clicks"), State("grilla", "value"), State("refrescar", "data"),
              prevent_initial_call=True)
def predecir_corregido(n, res, r):
    if not n:
        return no_update
    hoy = V.hoy_local()
    msg = _correr(res, hoy - timedelta(days=C.HORIZON_DIAS), historico=False, factor_lluvia=24)
    return {"n": r["n"] + 1, "dia": None if msg else hoy.isoformat(), "modo": "vivo", "res": res, "msg": msg}


@app.callback(Output("estado-datos", "children"), Output("estado-datos", "style"),
              Input("grilla", "value"), Input("modo", "value"), Input("refrescar", "data"))
def estado_datos(res, modo, r):
    """Modo en vivo: de donde salen los datos ahora y con que se hizo la ultima prediccion."""
    if modo != "vivo" or not grilla(res).nativa:
        return None, {"display": "none"}
    est = estado_vivo(refrescar=ctx.triggered_id == "refrescar")
    filas = [html.H2("Estado de los datos")]

    if not est["key"]:
        focos = "Falta la MAP_KEY de FIRMS en .env: sin ella no hay focos de este año."
    elif "firms" in est:
        nrt = est["firms"].get(C.FIRMS_API_NRT, (None, None))[1]
        sp = est["firms"].get(C.FIRMS_API_SP, (None, None))[1]
        focos = (f"Disponibles hasta el {fecha_txt(nrt)} (casi tiempo real); procesamiento estándar "
                 f"hasta el {fecha_txt(sp)}." if nrt else "FIRMS no informó disponibilidad.")
    else:
        focos = f"No se pudo consultar FIRMS: {est.get('firms_error', '')}"
    filas.append(html.P([html.Strong("Focos (NASA FIRMS). "), focos]))

    if "power_error" in est:
        clima = [f"No se pudo leer POWER: {est['power_error']}"]
    else:
        clima = [f"POWER llega hasta el {fecha_txt(est['power_hasta'])}; los días siguientes se completan "
                 "con Open-Meteo."]
        if est["power_problemas"]:
            clima += [html.Br(), html.Strong("No pasa el control de calidad: "),
                      "; ".join(problema_txt(pr) for pr in est["power_problemas"]),
                      ". La predicción automática se frena."]
        else:
            clima += [" Pasa el control de calidad."]
    filas.append(html.P([html.Strong("Clima (NASA POWER). "), *clima]))

    dia, info = ultima_vivo(grilla(res))
    if dia:
        detalle = [f"Para el {fecha_txt(dia)}, con focos hasta el {fecha_txt(info['focos_ultima_fecha'])} "
                   f"y clima del día anterior de {CLIMA_TXT.get(info.get('clima_dia_t'), info.get('clima_dia_t', '?'))}."]
        if info.get("factor_lluvia_power"):
            detalle += [f" Lluvia de POWER corregida a mano (÷ {info['factor_lluvia_power']:g})."]
        filas.append(html.P([html.Strong("Última predicción. "), *detalle]))
    else:
        filas.append(html.P([html.Strong("Última predicción. "), "Todavía no hay ninguna en vivo."]))
    return filas, {}


@app.callback(Output("drift", "children"),
              Input("grilla", "value"), Input("modo", "value"), Input("refrescar", "data"))
def panel_drift(res, modo, _r):
    """Resumen de src/drift.py (si ya corrio para este registro)."""
    d = drift_de(grilla(res), modo)
    if not d:
        return None
    v, feats = d["ventana"], d["features"]
    alerta = [f for f in feats if f["estado"] == "alerta"]
    moderado = [f for f in feats if f["estado"] == "moderado"]
    hijos = [html.H3("¿Cambiaron los datos? (drift)"),
             html.P([f"En los últimos {v['dias']} días ({fecha_txt(v['desde'])} al {fecha_txt(v['hasta'])}), ",
                     html.Strong(f"{len(alerta)} de {len(feats)} variables cambiaron mucho"),
                     f" y {len(moderado)} algo, comparadas con lo que el modelo vio al entrenar en esas mismas "
                     "fechas de otros años."], className="sombra-resumen")]
    top = sorted(feats, key=lambda f: -f["psi"])[:6]
    hijos.append(html.Table(className="tabla-drift", children=[
        html.Thead(html.Tr([html.Th("Variable"), html.Th("Al entrenar"), html.Th("Ahora"),
                            html.Th("Cambio (PSI)")])),
        html.Tbody([html.Tr([
            html.Td(nombre_factor(f["feature"])),
            html.Td(valor_factor(f["feature"], f["media_ref"])), html.Td(valor_factor(f["feature"], f["media_ventana"])),
            html.Td([num(f["psi"], 2), " ", html.Span(f["estado"], className=f"etiqueta {f['estado']}")]),
        ]) for f in top]),
    ]))
    pred = d.get("prediccion") or []
    if pred:
        partes = [f"{p['referencia']}: {p['estado']} (PSI {num(p['psi'], 2)})" for p in pred]
        hijos.append(html.P("Las probabilidades que da el modelo, comparadas con " + "; ".join(partes) + ".",
                            className="nota"))
    if d.get("desempeno_semanal"):
        hijos.append(html.P("Acierto semana a semana (PR-AUC): el modelo contra la persistencia.",
                            className="sombra-resumen"))
        hijos.append(dcc.Graph(figure=fig_semanal(d["desempeno_semanal"]), style={"height": "230px"},
                               config={"displayModeBar": False, "responsive": True}))
    hijos.append(html.P("PSI menor a 0,1: estable; de 0,1 a 0,25: cambio moderado; más de 0,25: cambio "
                        "grande. Un cambio no es un error: en un año seco la lluvia cambia, y lo que importa es "
                        "si el acierto semanal se mantiene.", className="nota"))
    return hijos


@app.callback(Output("sombra-graf", "figure"), Output("sombra-graf", "style"), Output("sombra-resumen", "children"),
              Output("sombra-nota", "style"), Input("grilla", "value"), Input("modo", "value"),
              Input("refrescar", "data"))
def sombra(res, modo, _r):
    fig, estilo, texto = _sombra(grilla(res), modo)
    return fig, estilo, texto, ({} if estilo.get("display") != "none" else {"display": "none"})


def _sombra(g, modo):
    oculto = {"display": "none"}
    reg = registro(g, modo)
    if reg is None or reg.empty:
        texto = ("Todavía no hay predicciones registradas. " +
                 ("Simula un período con predict.py --historico o con el botón Calcular."
                  if modo == "historico" else
                  "Guarda la MAP_KEY de FIRMS en .env y corre scripts/diario.sh todos los días."))
        return go.Figure(), oculto, texto
    desde, hasta = reg["fecha_objetivo"].min().date(), reg["fecha_objetivo"].max().date()
    obs = observado(g, modo, desde, hasta)
    if obs is None or obs.empty:
        n = reg["fecha_objetivo"].nunique()
        return go.Figure(), oculto, (f"{n} días predichos. Todavía no se conoce lo que pasó en ninguno: "
                                     "evaluar_sombra.py lo trae de FIRMS al día siguiente.")
    corte = pd.Timestamp(V.ARCHIVO_HASTA) if modo == "historico" else obs["fecha_objetivo"].max()
    cerrado = reg[reg["fecha_objetivo"] <= corte].merge(
        obs, on=["fecha_objetivo", "cell_id"], how="left")
    cerrado["focos_observados"] = cerrado["focos_observados"].fillna(0)
    cerrado["y"] = (cerrado["focos_observados"] > 0).astype(int)
    por_dia = cerrado.groupby("fecha_objetivo")
    diario = pd.DataFrame({"celdas_con_foco": por_dia["y"].sum(), "alertas": por_dia["alerta"].sum()}).reset_index()

    m = metricas(cerrado["y"], cerrado["prob"])
    p = metricas(cerrado["y"], cerrado["focos_7d"].fillna(0), prob=False)
    tp = int((cerrado["alerta"] & (cerrado["y"] == 1)).sum())
    prec = tp / max(int(cerrado["alerta"].sum()), 1)
    rec = tp / max(int(cerrado["y"].sum()), 1)
    texto = [f"En {len(diario)} días ({fecha_txt(diario['fecha_objetivo'].min())} al "
             f"{fecha_txt(diario['fecha_objetivo'].max())}), ",
             html.Strong(f"{prec * 100:.0f} de cada 100 alertas acertaron"),
             f" y se alertó a tiempo el {rec * 100:.0f} % de las zonas que tuvieron fuego. ",
             f"PR-AUC {num(m['pr_auc'], 2)} contra {num(p['pr_auc'], 2)} de la regla "
             "“habrá fuego donde lo hubo esta semana”."]
    if modo == "historico":
        texto.append(" Simulación con clima de POWER: en vivo se usan datos más recientes y algo menos precisos.")
    return fig_sombra(diario), {"height": "280px"}, texto


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=int(os.environ.get("PORT", 8050)))
