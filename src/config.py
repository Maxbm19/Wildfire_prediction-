"""
config.py
=====================================================================
Configuracion central del pipeline: rutas, area de estudio, fuentes
de datos y parametros del modelo. Rutas absolutas derivadas de la
raiz del repo, asi los scripts funcionan sin importar el cwd (clave
para Snakemake y uv).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
OUT_FIG = ROOT / "outputs" / "figures"
OUT_TAB = ROOT / "outputs" / "tables"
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
GRID_DLAT = 0.5
GRID_DLON = 0.625

# --- dataset y modelo --------------------------------------------------
DATASET = DATA_PROC / "dataset.parquet"
CELLS = DATA_PROC / "celdas.parquet"
FIRES_SCZ = DATA_PROC / "focos_scz.parquet"

# Target: hay al menos un foco en la celda en los proximos HORIZON_DIAS
# dias (t+1 .. t+H), usando solo informacion disponible hasta el dia t.
HORIZON_DIAS = 1

# Split temporal (nunca aleatorio: con series de tiempo eso filtra el futuro)
TRAIN_YEARS = list(range(2012, 2022))
VALID_YEARS = [2022, 2023]
TEST_YEARS = [2024, 2025]   # 2024 fue el anio record de incendios en Bolivia

MODEL_PATH = MODELS / "xgb_fuego.json"
METRICS_JSON = OUT_TAB / "metricas.json"
