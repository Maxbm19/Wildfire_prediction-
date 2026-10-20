# Snakefile — pipeline de Wildfire_prediction
# =====================================================================
# Datos NASA (FIRMS + POWER) -> panel celda x dia -> XGBoost. Correr con uv:
#     uv run snakemake -c1            # ejecuta todo lo que falte
#     uv run snakemake -c1 -n         # dry-run
#     uv run snakemake -c1 -F         # fuerza recomputar todo
#     WF_RES=025 uv run snakemake -c1 # cuadros de ~27 km (ver config.RESOLUCIONES):
#                                     # mismos crudos, productos en carpetas g025/
#
# -c1 a proposito: las descargas van en serie para no saturar los APIs
# de la NASA (la doc de POWER advierte bloqueos por exceso de requests).
#
# Procedencia de los crudos (data/raw/, no versionado):
#   firms/viirs-snpp_{anio}_Bolivia.csv  <- NASA FIRMS, archivo anual por pais
#   power/{PARAM}_{anio}.csv             <- NASA POWER, API diario regional (AG)
#   geoBoundaries-BOL-ADM1_simplified.geojson <- geoBoundaries (dominio publico)
import sys

sys.path.insert(0, "src")
import config as C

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

rule all:
    input:
        f"{TAB}/metricas.json",
        f"{FIG}/curva_pr.png",
        f"{FIG}/importancia_shap.png",
        f"{FIG}/mapa_riesgo.png",
        [] if C.GRID_NATIVA else f"{TAB}/comparacion_resoluciones.md",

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

# 4. Panel celda x dia con features y target
rule dataset:
    input:
        FIRMS, POWER, LIMITE,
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

# 6. Solo grillas finas: el modelo fino contra el base sobre la misma pregunta
rule comparar:
    input:
        MODEL, rel(C.rutas("base")["MODEL_PATH"]), "src/comparar_resoluciones.py",
    output:
        f"{TAB}/comparacion_resoluciones.md",
        f"{TAB}/comparacion_resoluciones.json",
    shell:
        f"{PY} src/comparar_resoluciones.py"
