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

Dos fuentes de predicciones, que escribe predict.py:
  - Simulacion historica: data/live/historico/ (predict.py --historico)
  - En vivo:              data/live/sombra/    (predict.py, scripts/diario.sh)

La app solo lee esos archivos; los botones "Calcular" y "Predecir hoy"
llaman a predict.predecir() igual que la linea de comandos.

    uv run python src/app.py                      # http://127.0.0.1:8050
    WF_RES=025 PORT=8051 uv run python src/app.py # cuadros de ~27 km
"""
import json
import os
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import xgboost as xgb
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update

import config as C
import fuentes_vivo as V
import predict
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

MODOS = {
    "historico": {"base": C.LIVE_HIST, "nombre": "Simulación histórica"},
    "vivo": {"base": C.LIVE_SOMBRA, "nombre": "En vivo"},
}
MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
# primer dia objetivo con 400 dias de historia completos, y ultimo del archivo
HIST_MIN = date(C.YEARS[0], 1, 1) + timedelta(days=C.VENTANA_DIAS + C.HORIZON_DIAS)
HIST_MAX = V.ARCHIVO_HASTA + timedelta(days=C.HORIZON_DIAS)

CELDAS = pd.read_parquet(C.CELLS)
SCZ = CELDAS[CELDAS["en_scz"]].set_index("cell_id")
POLY = poligono_scz()


# --- formato -----------------------------------------------------------------
def fecha_txt(d) -> str:
    d = pd.Timestamp(d)
    return f"{d.day} {MESES[d.month - 1]} {d.year}"


def pct(p) -> str:
    p = float(p)
    return "< 1 %" if p < 0.005 else f"{p * 100:.0f} %"


def zona_txt(cell_id) -> str:
    r = SCZ.loc[int(cell_id)]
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


def registro(modo):
    return _leer(MODOS[modo]["base"] / "predicciones.parquet")


def dias_disponibles(modo):
    reg = registro(modo)
    if reg is None or reg.empty:
        return []
    return sorted(reg["fecha_objetivo"].dt.date.unique())


def prediccion(modo, dia):
    reg = registro(modo)
    if reg is None:
        return None
    d = reg[reg["fecha_objetivo"] == pd.Timestamp(dia)]
    return d if len(d) else None


def info_dia(modo, dia):
    p = MODOS[modo]["base"] / "predicciones" / f"{dia}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def focos_dia(modo, dia):
    """Puntos de focos detectados en Santa Cruz el dia objetivo (solo para
    la simulacion: en vivo el archivo anual todavia no existe)."""
    if modo != "historico" or dia > V.ARCHIVO_HASTA:
        return None
    d = pd.Timestamp(dia)
    f = _leer(C.FIRES_GRID, columns=["latitude", "longitude", "fecha", "cell_id", "en_scz"],
              filters=[("fecha", "==", d)])
    return None if f is None else f[f["en_scz"]]


def observado(modo, desde, hasta):
    """Focos observados por (fecha_objetivo, cell_id) en Santa Cruz."""
    if modo == "historico":
        hasta = min(hasta, V.ARCHIVO_HASTA)
        if hasta < desde:
            return None
        f = _leer(C.FIRES_GRID, columns=["fecha", "cell_id", "en_scz"],
                  filters=[("fecha", ">=", pd.Timestamp(desde)), ("fecha", "<=", pd.Timestamp(hasta))])
        if f is None:
            return None
        f = f[f["en_scz"]]
        return (f.groupby(["fecha", "cell_id"]).size().rename("focos_observados")
                 .rename_axis(["fecha_objetivo", "cell_id"]).reset_index())
    obs = _leer(C.LIVE_SOMBRA / "observado.parquet")   # lo escribe evaluar_sombra.py
    return None if obs is None else obs[["fecha_objetivo", "cell_id", "focos_observados"]]


_modelo = {}


def modelo():
    v = C.MODEL_PATH.stat().st_mtime_ns
    if _modelo.get("v") != v:
        bst, umbral, version = predict.cargar_modelo()
        _modelo.update(v=v, bst=bst, umbral=umbral, version=version)
    return _modelo["bst"], _modelo["umbral"], _modelo["version"]


def vector(modo, dia, cell_id):
    """Las features que vio el modelo para (dia objetivo, zona)."""
    bst, *_ = modelo()
    f = _leer(MODOS[modo]["base"] / "features.parquet")
    if f is not None:
        fila = f[(f["fecha_objetivo"] == pd.Timestamp(dia)) & (f["cell_id"] == int(cell_id))]
        if len(fila):
            return fila.iloc[0][bst.feature_names]
    if modo == "historico":    # las simulaciones viejas no guardaban el vector
        t = pd.Timestamp(dia) - pd.Timedelta(days=C.HORIZON_DIAS)
        fila = pd.read_parquet(C.DATASET, columns=["fecha", "cell_id"] + bst.feature_names,
                               filters=[("fecha", "==", t), ("cell_id", "==", int(cell_id))])
        if len(fila):
            return fila.iloc[0][bst.feature_names]
    return None


def factores(fila):
    """Contribuciones SHAP (log-odds) agrupadas en factores legibles."""
    bst, *_ = modelo()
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


# --- figuras -----------------------------------------------------------------
# El mapa es un grafico propio (sin teselas): la grilla de zonas como heatmap
# sobre ejes lon/lat, con los limites de Bolivia y algunas ciudades. No
# depende de servicios externos ni de claves, y la tipografia es la de la app.
LATS = np.sort(CELDAS["lat"].unique())
LONS = np.sort(CELDAS["lon"].unique())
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


def _bordes(ids):
    xs, ys = [], []
    for cid in ids:
        r = SCZ.loc[int(cid)]
        x0, x1 = r["lon"] - C.GRID_DLON / 2, r["lon"] + C.GRID_DLON / 2
        y0, y1 = r["lat"] - C.GRID_DLAT / 2, r["lat"] + C.GRID_DLAT / 2
        xs += [x0, x1, x1, x0, x0, None]
        ys += [y0, y0, y1, y1, y0, None]
    return xs, ys


def _matriz(d, col):
    m = d.pivot_table(index="lat", columns="lon", values=col, aggfunc="first")
    return m.reindex(index=LATS, columns=LONS)


def fig_mapa(pred, umbral, sel=None, focos=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=OTROS_DEPTOS[0], y=OTROS_DEPTOS[1], mode="lines",
                             line=dict(color=LINE, width=1), hoverinfo="skip"))
    if pred is not None:
        d = pred.copy()
        d["zona"] = d["cell_id"].map(zona_txt)
        d["prob_txt"] = d["prob"].map(pct)
        d["estado"] = np.where(d["alerta"], "en alerta", "sin alerta")
        z = _matriz(d, "prob")
        extra = np.dstack([_matriz(d, c).to_numpy(dtype=object)
                           for c in ("zona", "prob_txt", "estado", "focos_hoy", "focos_7d", "dias_sin_lluvia")])
        fig.add_trace(go.Heatmap(
            x=LONS, y=LATS, z=z.to_numpy(), zmin=0, zmax=1, colorscale=BRASA, showscale=False,
            xgap=2, ygap=2, hoverongaps=False, customdata=extra,
            hovertemplate=("<b>%{customdata[0]}</b><br>Riesgo %{customdata[1]}, %{customdata[2]}"
                           "<br>Focos el día anterior: %{customdata[3]:.0f}"
                           "<br>Focos en 7 días: %{customdata[4]:.0f}"
                           "<br>Días sin lluvia: %{customdata[5]:.0f}<extra></extra>"),
        ))
        xs, ys = _bordes(d.loc[d["alerta"], "cell_id"])
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=INK, width=1.6), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=CONTORNO[0], y=CONTORNO[1], mode="lines",
                             line=dict(color=INK2, width=1.4), hoverinfo="skip"))
    if focos is not None and len(focos):
        fig.add_trace(go.Scattergl(x=focos["longitude"], y=focos["latitude"], mode="markers",
                                   marker=dict(size=3, color="#1F3A5F", opacity=0.5), hoverinfo="skip"))
    if sel is not None and pred is not None:
        xs, ys = _bordes([sel])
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
        dcc.RadioItems(id="modo", className="modo", value="historico", inline=True,
                       options=[{"label": v["nombre"], "value": k} for k, v in MODOS.items()]),
    ]),
    html.Main(className="tablero", children=[
        html.Section(className="mapa", **{"aria-label": "Mapa de riesgo por zona"}, children=[
            dcc.Graph(id="mapa", className="mapa-graf", figure=fig_mapa(None, None),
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
    ]),
    dcc.Store(id="zona-sel"),
    dcc.Store(id="refrescar", data={"n": 0, "dia": None}),
])


@app.callback(Output("fecha", "date"), Output("fecha", "min_date_allowed"), Output("fecha", "max_date_allowed"),
              Input("modo", "value"), Input("refrescar", "data"), Input("dia-ant", "n_clicks"),
              Input("dia-sig", "n_clicks"), Input("sombra-graf", "clickData"), State("fecha", "date"))
def elegir_fecha(modo, refrescar, _ant, _sig, click, actual):
    dias = dias_disponibles(modo)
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
    elif disparo == "modo" or not actual:
        nuevo = dias[-1] if dias else (hi if modo == "vivo" else date(2025, 9, 11))
    else:
        nuevo = actual
    nuevo = min(max(nuevo, lo), hi)
    return nuevo.isoformat(), lo.isoformat(), hi.isoformat()


@app.callback(Output("zona-sel", "data"),
              Input("mapa", "clickData"), Input({"tipo": "zona", "id": ALL}, "n_clicks"),
              prevent_initial_call=True)
def elegir_zona(click, _filas):
    if ctx.triggered_id == "mapa":
        pts = (click or {}).get("points") or []
        if pts and "x" in pts[0] and "y" in pts[0]:
            r = SCZ[(np.isclose(SCZ["lon"], pts[0]["x"])) & (np.isclose(SCZ["lat"], pts[0]["y"]))]
            if len(r):
                return int(r.index[0])
        return no_update
    if isinstance(ctx.triggered_id, dict) and any(_filas):
        return int(ctx.triggered_id["id"])
    return no_update


@app.callback(Output("mapa", "figure"), Output("resumen", "children"), Output("ranking", "children"),
              Output("estado-modelo", "children"), Output("leyenda-focos", "style"),
              Input("modo", "value"), Input("fecha", "date"), Input("zona-sel", "data"),
              Input("refrescar", "data"), prevent_initial_call=True)
def dibujar_dia(modo, fecha, sel, _r):
    _, umbral, version = modelo()
    estado = f"Modelo {version}, alerta desde {pct(umbral)} de riesgo. Cada zona mide unos {C.GRID_KM} km."
    if not fecha:
        return fig_mapa(None, umbral), "", [], estado, {"display": "none"}
    dia = date.fromisoformat(fecha)
    pred = prediccion(modo, dia)
    if pred is None:
        return fig_mapa(None, umbral), f"No hay predicción para el {fecha_txt(dia)}.", [], estado, {"display": "none"}

    focos = focos_dia(modo, dia)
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
        info = info_dia(modo, dia)
        if info:
            partes += [f" Datos de focos hasta el {fecha_txt(info['focos_ultima_fecha'])}"
                       if info.get("focos_ultima_fecha") else "",
                       f", clima del día anterior: {info.get('clima_dia_t', '?')}."]
        partes += [" Lo que pasó realmente se sabe al día siguiente."]

    top = pred.sort_values("prob", ascending=False).head(10)
    filas = [html.Li(html.Button(
        id={"tipo": "zona", "id": int(r.cell_id)},
        className="fila" + (" fila-sel" if int(r.cell_id) == sel else ""),
        children=[html.Span(zona_txt(r.cell_id), className="fila-zona"),
                  html.Span(className="fila-barra", children=html.Span(style={"width": f"{r.prob * 100:.0f}%"})),
                  html.Span(pct(r.prob), className="fila-prob")]))
        for r in top.itertuples()]
    estilo_focos = {} if focos is not None else {"display": "none"}
    return fig_mapa(pred, umbral, sel, focos), partes, filas, estado, estilo_focos


@app.callback(Output("zona-titulo", "children"), Output("zona-prob", "children"),
              Output("porque", "children"), Output("porque", "style"), Output("zona-nota", "children"),
              Input("modo", "value"), Input("fecha", "date"), Input("zona-sel", "data"),
              Input("refrescar", "data"))
def detalle_zona(modo, fecha, sel, _r):
    vacio = None
    pred = prediccion(modo, date.fromisoformat(fecha)) if fecha else None
    if pred is None:
        return "", "", vacio, {"display": "none"}, ""
    if sel not in set(pred["cell_id"]):
        sel = int(pred.loc[pred["prob"].idxmax(), "cell_id"])
    fila = pred[pred["cell_id"] == sel].iloc[0]
    estado = "en alerta" if fila["alerta"] else "sin alerta"
    titulo = f"Zona {zona_txt(sel)}"
    prob = [html.Span(pct(fila["prob"]), className="zona-cifra"), f" de riesgo, {estado}"]
    v = vector(modo, date.fromisoformat(fecha), sel)
    if v is None:
        return titulo, prob, vacio, {"display": "none"}, "No hay detalle de factores para esta predicción."
    nota = ("Por qué: cada barra es cuánto empuja ese factor el riesgo de esta zona hacia arriba o "
            "hacia abajo, comparado con un día y una zona promedio.")
    return titulo, prob, lista_factores(factores(v)), {}, nota


@app.callback(Output("accion", "children"),
              Input("modo", "value"), Input("fecha", "date"), Input("refrescar", "data"))
def mostrar_accion(modo, fecha, refrescar):
    if not fecha:
        return None
    dia = date.fromisoformat(fecha)
    msg = (refrescar.get("msg") if refrescar.get("modo") == modo
           and refrescar.get("dia") in (None, fecha) else None)
    hijos = []
    if msg:
        hijos.append(html.Pre(msg, className="aviso"))
    if prediccion(modo, dia) is None:
        if modo == "historico":
            hijos.append(html.P("Este día todavía no se simuló. Calcularlo tarda unos segundos.", className="nota"))
            hijos.append(html.Button("Calcular este día", id="calcular", className="boton"))
        else:
            hijos.append(html.P("Todavía no hay predicción en vivo para este día.", className="nota"))
    if modo == "vivo":
        hijos.append(html.Button("Predecir hoy con los datos de ayer", id="predecir-hoy", className="boton"))
    return hijos


def _correr(t, historico):
    try:
        predict.predecir(t, historico)
        return None
    except SystemExit as e:
        return str(e).replace("o corre con --historico.", "o usa la simulación histórica.")
    except Exception as e:  # que la app no se caiga por un error de una API
        return f"{type(e).__name__}: {e}"


@app.callback(Output("refrescar", "data", allow_duplicate=True),
              Input("calcular", "n_clicks"), State("fecha", "date"), State("refrescar", "data"),
              prevent_initial_call=True)
def calcular(n, fecha, r):
    if not n:
        return no_update
    objetivo = date.fromisoformat(fecha)
    msg = _correr(objetivo - timedelta(days=C.HORIZON_DIAS), historico=True)
    return {"n": r["n"] + 1, "dia": fecha, "modo": "historico", "msg": msg}


@app.callback(Output("refrescar", "data", allow_duplicate=True),
              Input("predecir-hoy", "n_clicks"), State("refrescar", "data"), prevent_initial_call=True)
def predecir_hoy(n, r):
    if not n:
        return no_update
    hoy = V.hoy_local()
    msg = _correr(hoy - timedelta(days=C.HORIZON_DIAS), historico=False)
    return {"n": r["n"] + 1, "dia": None if msg else hoy.isoformat(), "modo": "vivo", "msg": msg}


@app.callback(Output("sombra-graf", "figure"), Output("sombra-graf", "style"), Output("sombra-resumen", "children"),
              Output("sombra-nota", "style"), Input("modo", "value"), Input("refrescar", "data"))
def sombra(modo, _r):
    fig, estilo, texto = _sombra(modo)
    return fig, estilo, texto, ({} if estilo.get("display") != "none" else {"display": "none"})


def _sombra(modo):
    oculto = {"display": "none"}
    reg = registro(modo)
    if reg is None or reg.empty:
        texto = ("Todavía no hay predicciones registradas. " +
                 ("Simula un período con predict.py --historico o con el botón Calcular."
                  if modo == "historico" else
                  "Guarda la MAP_KEY de FIRMS en .env y corre scripts/diario.sh todos los días."))
        return go.Figure(), oculto, texto
    desde, hasta = reg["fecha_objetivo"].min().date(), reg["fecha_objetivo"].max().date()
    obs = observado(modo, desde, hasta)
    if obs is None or obs.empty:
        n = reg["fecha_objetivo"].nunique()
        return go.Figure(), oculto, (f"{n} días predichos. Todavía no se conoce lo que pasó en ninguno: "
                                     "evaluar_sombra.py lo trae de FIRMS al día siguiente.")
    corte = pd.Timestamp(V.ARCHIVO_HASTA) if modo == "historico" else obs["fecha_objetivo"].max()
    cerrado = reg[reg["fecha_objetivo"] <= corte].merge(
        obs, on=["fecha_objetivo", "cell_id"], how="left")
    cerrado["focos_observados"] = cerrado["focos_observados"].fillna(0)
    cerrado["y"] = (cerrado["focos_observados"] > 0).astype(int)
    g = cerrado.groupby("fecha_objetivo")
    diario = pd.DataFrame({"celdas_con_foco": g["y"].sum(), "alertas": g["alerta"].sum()}).reset_index()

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
