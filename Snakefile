# Snakefile — pipeline de Wildfire_prediction
# =====================================================================
# Datos NASA (FIRMS + POWER) -> panel celda x dia -> XGBoost. Correr con uv:
#     uv run snakemake -c1            # ejecuta todo lo que falte
#     uv run snakemake -c1 -n         # dry-run
#     uv run snakemake -c1 -F         # fuerza recomputar todo
#     WF_RES=025 uv run snakemake -c1 # cuadros de ~27 km (ver config.RESOLUCIONES):
#                                     # mismos crudos, productos en carpetas g025/
#     WF_RES=010 uv run snakemake -c1 # cuadros de ~11 km + uso de suelo (WorldCover);
#                                     # compara contra la base y la de 27 km (correrlas antes)
#
# -c1 a proposito: las descargas van en serie para no saturar los APIs
# de la NASA (la doc de POWER advierte bloqueos por exceso de requests).
#
# Procedencia de los crudos (data/raw/, no versionado):
#   firms/viirs-snpp_{anio}_Bolivia.csv  <- NASA FIRMS, archivo anual por pais
#   power/{PARAM}_{anio}.csv             <- NASA POWER, API diario regional (AG)
#   geoBoundaries-BOL-ADM1_simplified.geojson <- geoBoundaries (dominio publico)
#   worldcover/worldcover_2021_{mosaico}_x8.tif <- ESA WorldCover 2021 (solo WF_RES=010)
import sys

sys.path.insert(0, "src")
import config as C
from uso_suelo import mosaicos

rel = lambda p: str(p.relative_to(C.ROOT))
RAW   = "data/raw"
PROC  = rel(C.DATA_PROC)       # data/processed (o data/processed/g025 con WF_RES=025)
FIG   = rel(C.OUT_FIG)
TAB   = rel(C.OUT_TAB)
MODEL = rel(C.MODEL_PATH)
PY    = "uv run python"        # hereda WF_RES del entorno

FIRMS = expand(f"{RAW}/firms/{C.FIRMS_SOURCE}_{{year}}_Bolivia.csv", year=C.YEARS)
POWER = expand(f"{RAW}/power/{{param}}_{{year}}.csv", param=C.POWER_PARAMS, year=C.YEARS)
LIMITE = f"{RAW}/geoBoundaries-BOL-ADM1_simplified.geojson"
WORLDCOVER = f"{RAW}/worldcover/worldcover_2021_{{tile}}_x{C.WORLDCOVER_REDUCCION}.tif"
USO_SUELO = (expand(WORLDCOVER, tile=mosaicos()) + ["src/uso_suelo.py"]) if C.GRID_USO_SUELO else []
# grillas mas gruesas que la de WF_RES: la comparacion necesita sus modelos
GRUESAS = [rel(C.rutas(r)["MODEL_PATH"]) for r, g in C.RESOLUCIONES.items() if g["dlat"] > C.GRID_DLAT]

rule all:
    input:
        f"{TAB}/metricas.json",
        f"{FIG}/curva_pr.png",
        f"{FIG}/importancia_shap.png",
        f"{FIG}/mapa_riesgo.png",
        [] if C.GRID_NATIVA else f"{TAB}/comparacion_resoluciones.md",
        f"{TAB}/new_fires.md" if C.GRID_NATIVA else [],

# 1. Limite departamental (poligono de Santa Cruz)
rule limite:
    output:
        LIMITE
    shell:
        f"{PY} src/download_boundary.py"

# 2. Focos de calor FIRMS, un archivo por anio
rule firms:
    output:
        f"{RAW}/firms/{C.FIRMS_SOURCE}_{{year}}_Bolivia.csv"
    shell:
        f"{PY} src/download_firms.py {{wildcards.year}}"

# 3. Clima POWER, un archivo por parametro y anio
rule power:
    output:
        f"{RAW}/power/{{param}}_{{year}}.csv"
    shell:
        f"{PY} src/download_power.py {{wildcards.param}} {{wildcards.year}}"

# 3b. Uso de suelo (solo grillas con uso_suelo): un mosaico WorldCover de 3 grados
rule worldcover:
    output:
        WORLDCOVER
    shell:
        f"{PY} src/uso_suelo.py {{wildcards.tile}}"

# 4. Panel celda x dia con features y target
rule dataset:
    input:
        FIRMS, POWER, LIMITE, USO_SUELO,
        "src/build_dataset.py", "src/config.py",
    output:
        f"{PROC}/dataset.parquet",
        f"{PROC}/celdas.parquet",
        f"{PROC}/focos_grilla.parquet",
        f"{PROC}/fuentes_fijas.parquet",
        f"{PROC}/clima_mensual.parquet",
    shell:
        f"{PY} src/build_dataset.py"

# 5. Modelo + baselines + figuras
rule train:
    input:
        f"{PROC}/dataset.parquet",
        f"{PROC}/focos_grilla.parquet",
        "src/train.py", "src/mapas.py",
    output:
        f"{TAB}/metricas.json",
        f"{TAB}/metricas.md",
        f"{FIG}/curva_pr.png",
        f"{FIG}/importancia_shap.png",
        f"{FIG}/mapa_riesgo.png",
        MODEL,
    shell:
        f"{PY} src/train.py"

# 6. Solo grillas finas: el modelo fino contra los mas gruesos sobre la misma pregunta
rule comparar:
    input:
        MODEL, GRUESAS, "src/comparar_resoluciones.py",
    output:
        f"{TAB}/comparacion_resoluciones.md",
        f"{TAB}/comparacion_resoluciones.json",
    shell:
        f"{PY} src/comparar_resoluciones.py"

# 7. Solo la grilla base: cuanto acierta el modelo en fuego NUEVO (celdas sin focos en 7 dias)
rule new_fires:
    input:
        f"{PROC}/dataset.parquet", MODEL, f"{TAB}/metricas.json", "src/new_fires.py",
    output:
        f"{TAB}/new_fires.md",
        f"{TAB}/new_fires.json",
        f"{FIG}/new_fires.png",
    shell:
        f"{PY} src/new_fires.py"
