"""
config.py
=====================================================================
Configuracion central del pipeline: rutas, area de estudio, fuentes
de datos y parametros del modelo. Rutas absolutas derivadas de la
raiz del repo, asi los scripts funcionan sin importar el cwd (clave
para Snakemake y uv).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --- resolucion de la grilla ---------------------------------------------
# "base": la grilla nativa de POWER / MERRA-2 (0.5 x 0.625 grados, ~55 x 65
#         km): cada celda tiene su propio dato de clima.
# "025":  cuadros de 0.25 x 0.25 grados (~27 x 27 km). Los focos se cuentan
#         a esa escala; el clima de POWER se interpola (bilineal) a cada
#         cuadro, porque POWER no tiene mas detalle.
# "010":  cuadros de 0.1 x 0.1 grados (~11 x 11 km), como "025" y ademas
#         con el uso de suelo de ESA WorldCover (10 m) por cuadro: la
#         fraccion de bosque, pastizal, cultivo, etc. (ver uso_suelo.py).
#         ERA5-Land (~9 km) no entra en el limite gratuito de Open-Meteo
#         (ver README), asi que el clima sigue siendo POWER interpolado.
# Se elige con la variable de entorno WF_RES (por defecto "base"). Cada
# resolucion guarda dataset, modelo y salidas en carpetas propias, asi el
# experimento no pisa el modelo base que usan predict.py y la app.
RESOLUCIONES = {
    "base": dict(dlat=0.5, dlon=0.625, origen_lat=0.0, origen_lon=0.0, nativa=True, km="55 × 65"),
    "025": dict(dlat=0.25, dlon=0.25, origen_lat=0.125, origen_lon=0.125, nativa=False, km="27 × 27"),
    "010": dict(dlat=0.1, dlon=0.1, origen_lat=0.05, origen_lon=0.05, nativa=False, km="11 × 11",
                uso_suelo=True),
}
RES = os.environ.get("WF_RES", "base")
if RES not in RESOLUCIONES:
    raise SystemExit(f"WF_RES={RES!r} no existe; opciones: {', '.join(RESOLUCIONES)}")

DATA_RAW = ROOT / "data" / "raw"


def rutas(res: str) -> dict:
    """Rutas de los productos de una resolucion (la base usa las de siempre)."""
    sub = "" if res == "base" else f"g{res}"
    proc, models = ROOT / "data" / "processed" / sub, ROOT / "models" / sub
    fig, tab = ROOT / "outputs" / "figures" / sub, ROOT / "outputs" / "tables" / sub
    live = ROOT / "data" / "live" / sub   # cell_id cambia de significado entre grillas: no mezclar registros
    return dict(
        DATA_PROC=proc, MODELS=models, OUT_FIG=fig, OUT_TAB=tab,
        DATA_LIVE=live, LIVE_PRED=live / "predicciones", LIVE_SOMBRA=live / "sombra", LIVE_HIST=live / "historico",
        DATASET=proc / "dataset.parquet", CELLS=proc / "celdas.parquet",
        CLIMA_MENSUAL=proc / "clima_mensual.parquet", FIRES_GRID=proc / "focos_grilla.parquet",
        FIXED_SOURCES=proc / "fuentes_fijas.parquet",
        MODEL_PATH=models / "xgb_fuego.json", METRICS_JSON=tab / "metricas.json",
    )


_R = rutas(RES)
DATA_PROC, MODELS, OUT_FIG, OUT_TAB = _R["DATA_PROC"], _R["MODELS"], _R["OUT_FIG"], _R["OUT_TAB"]
for _d in (DATA_RAW, DATA_PROC, MODELS, OUT_FIG, OUT_TAB):
    _d.mkdir(parents=True, exist_ok=True)

# --- area de estudio --------------------------------------------------
# Departamento de Santa Cruz (geoBoundaries ADM1, dominio publico).
# El commit va fijo para que el limite no cambie entre corridas.
DEPARTAMENTO = "Santa Cruz"
BOUNDARY_URL = (
    "https://github.com/wmgeolab/geoBoundaries/raw/9469f09/releaseData/"
    "gbOpen/BOL/ADM1/geoBoundaries-BOL-ADM1_simplified.geojson"
)
BOUNDARY_GEOJSON = DATA_RAW / "geoBoundaries-BOL-ADM1_simplified.geojson"

# bbox de la grilla: (lat_min, lat_max, lon_min, lon_max). El departamento
# va de lon -64.84 a -57.45 y lat -20.47 a -13.48; lon_min = -65.1 hace
# que POWER incluya la columna de celdas centrada en -65.0 (la de -64.375
# solo cubre hasta -64.69 y dejaria afuera el borde oeste).
BBOX = (-20.5, -13.5, -65.1, -57.4)

# --- periodo ----------------------------------------------------------
# VIIRS S-NPP arranca en 2012; FIRMS publica el archivo anual del pais
# recien cuando cierra el anio (2026 todavia no existe).
YEARS = list(range(2012, 2026))

# --- NASA FIRMS (focos de calor) ---------------------------------------
# Archivo anual por pais, publico y sin MAP_KEY:
# https://firms.modaps.eosdis.nasa.gov/country/
FIRMS_SOURCE = "viirs-snpp"   # 375 m; alternativa: "modis" (1 km, desde 2000)
FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/data/country/{source}/{year}/{source}_{year}_Bolivia.csv"
FIRMS_DIR = DATA_RAW / "firms"
FIRMS_CONF_EXCLUIR = {"l"}    # VIIRS: l/n/h; se descarta confianza baja
FIRMS_TYPE_VEGETACION = 0     # 0 = presunto incendio de vegetacion (1 volcan, 2 fuente fija, 3 offshore)
UTC_OFFSET_HORAS = -4         # Bolivia (BOT), sin horario de verano

# --- NASA POWER (clima diario, MERRA-2) --------------------------------
# Mismo API que Micuna (community AG), pero en modo regional: devuelve la
# grilla nativa de MERRA-2 (0.5 lat x 0.625 lon). El endpoint regional
# acepta 1 parametro y hasta 366 dias por request.
POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/regional"
POWER_DIR = DATA_RAW / "power"
POWER_PARAMS = [
    "T2M_MAX",      # temperatura maxima a 2 m (C)
    "T2M_MIN",      # temperatura minima a 2 m (C)
    "RH2M",         # humedad relativa a 2 m (%)
    "PRECTOTCORR",  # precipitacion (mm/dia)
    "WS2M",         # viento a 2 m (m/s)
    "GWETTOP",      # humedad del suelo superficial (0-1)
    "GWETROOT",     # humedad del suelo en zona de raices (0-1)
    "QV2M",         # humedad especifica a 2 m (g/kg)
    "PS",           # presion en superficie (kPa); la feature top de Micuna
]
# Descartados: ALLSKY_SFC_SW_DWN viene en otra grilla (CERES 1 grado) y
# WD2M trae valores de relleno en la region.
POWER_DLAT, POWER_DLON = 0.5, 0.625   # grilla del clima (MERRA-2), en cualquier resolucion

_G = RESOLUCIONES[RES]
GRID_DLAT, GRID_DLON = _G["dlat"], _G["dlon"]
# centros de celda en origen + k * paso (base: multiplos exactos del paso)
GRID_ORIGEN_LAT, GRID_ORIGEN_LON = _G["origen_lat"], _G["origen_lon"]
GRID_NATIVA = _G["nativa"]
GRID_KM = _G["km"]
GRID_USO_SUELO = _G.get("uso_suelo", False)   # columnas uso_* en celdas.parquet y en el dataset

# El panel se arma por bloques de celdas (cada bloque: ~45 matrices dia x
# celda): con 0.1 grados hay ~3.300 celdas en Santa Cruz y todas juntas no
# entran en memoria. El resultado no depende del tamano del bloque.
BLOQUE_CELDAS = 300

# --- uso de suelo (solo las grillas con uso_suelo=True) ------------------
# ESA WorldCover 2021 v200 (10 m, CC BY 4.0), en el bucket publico de AWS.
# Se lee la vista reducida x8 de cada COG (~75 m): alcanza para fracciones
# por cuadro de 11 km y baja ~MB en vez de ~GB.
WORLDCOVER_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
                  "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif")
WORLDCOVER_DIR = DATA_RAW / "worldcover"
WORLDCOVER_REDUCCION = 8
WORLDCOVER_CLASES = {   # codigo WorldCover -> feature (60 suelo desnudo y 70/95/100 casi no hay)
    10: "uso_bosque", 20: "uso_arbustal", 30: "uso_pastizal", 40: "uso_cultivo",
    50: "uso_urbano", 80: "uso_agua", 90: "uso_humedal",
}

# --- dataset y modelo --------------------------------------------------
DATASET = _R["DATASET"]
CELLS = _R["CELLS"]
CLIMA_MENSUAL = _R["CLIMA_MENSUAL"]   # media historica por mes y parametro (control de calidad en vivo)
FIRES_GRID = _R["FIRES_GRID"]         # focos procesados en la grilla (en_scz marca Santa Cruz)
FIXED_SOURCES = _R["FIXED_SOURCES"]   # focos type 2 historicos: mascara para la API NRT

# Target: hay al menos un foco en la celda en los proximos HORIZON_DIAS
# dias (t+1 .. t+H), usando solo informacion disponible hasta el dia t.
HORIZON_DIAS = 1

# Split temporal (nunca aleatorio: con series de tiempo eso filtra el futuro)
TRAIN_YEARS = list(range(2012, 2022))
VALID_YEARS = [2022, 2023]
TEST_YEARS = [2024, 2025]   # 2024 fue el anio record de incendios en Bolivia

# Second question: train on recent years only and test on 2026, a year that no
# decision of this project has seen (season_2026.py, recent_years.py).
RECENT_YEARS = [2023, 2024, 2025]
HISTORY_FROM = 2019      # the 2026 experiment (fuel.py, recent_years.py) looks no further back
DATASET_2026 = DATA_PROC / "dataset_2026.parquet"

MODEL_PATH = _R["MODEL_PATH"]
METRICS_JSON = _R["METRICS_JSON"]

# --- prediccion en vivo (src/predict.py, src/evaluar_sombra.py) ---------
# (por resolucion: con WF_RES=025 todo va a data/live/g025/)
DATA_LIVE = _R["DATA_LIVE"]
LIVE_PRED = _R["LIVE_PRED"]                # un CSV + mapa por dia objetivo
LIVE_SOMBRA = _R["LIVE_SOMBRA"]            # registro del modo sombra
LIVE_HIST = _R["LIVE_HIST"]                # simulaciones con --historico (no ensucian la sombra)
LIVE_CACHE = ROOT / "data" / "live" / "cache"   # respuestas de APIs: iguales para cualquier grilla

# Ventana de historia que necesitan las features: focos_anio_pasado mira
# hasta t-380; con 400 dias sobra.
VENTANA_DIAS = 400

# FIRMS API (https://firms.modaps.eosdis.nasa.gov/api/area/). Necesita un
# MAP_KEY gratuito en la variable FIRMS_MAP_KEY (o en un archivo .env).
# SP = procesamiento estandar (el mismo del archivo anual, con meses de
# atraso); NRT = casi tiempo real (~3 h despues del paso del satelite).
FIRMS_API = "https://firms.modaps.eosdis.nasa.gov/api"
FIRMS_API_SP = "VIIRS_SNPP_SP"     # mismo sensor que el entrenamiento: no mezclar
FIRMS_API_NRT = "VIIRS_SNPP_NRT"   # con NOAA-20/21 (cambiaria los conteos)
FIRMS_API_DIAS = 5                 # maximo de dias por request
# Ultimo dia (UTC) cubierto por los archivos anuales; desde ahi, API.
FIRMS_ARCHIVO_HASTA = f"{YEARS[-1]}-12-31"

# Open-Meteo (sin key): cubre los dias que POWER todavia no publico (~3)
# y se empalma a la escala de POWER con una regresion por celda.
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_PAST_DAYS = 92          # maximo del API; da ~89 dias de solape con POWER
EMPALME_MIN_DIAS = 30              # solape minimo para ajustar por celda
TIMEZONE = "America/La_Paz"
