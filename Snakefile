# Snakefile — pipeline de wildfire-prediction
# =====================================================================
# Datos NASA (FIRMS + POWER) -> panel celda x dia -> XGBoost. Correr con uv:
#     uv run snakemake -c1            # ejecuta todo lo que falte
#     uv run snakemake -c1 -n         # dry-run
#     uv run snakemake -c1 -F         # fuerza recomputar todo
#     WF_RES=025 uv run snakemake -c1 # cuadros de ~27 km (ver config.RESOLUCIONES):
#                                     # mismos crudos, productos en carpetas g025/
#     WF_RES=010 uv run snakemake -c1 # cuadros de ~11 km + uso de suelo (WorldCover);
#                                     # compara contra la base y la de 27 km (correrlas antes)
#     uv run snakemake -c1 season_2026  # entrena con 2023-2025 y mide en 2026; aparte
#                                     # porque necesita una clave gratis de FIRMS en .env
#     WF_RES=010 uv run snakemake -c1 week_ahead  # lo mismo a ~11 km y a 1, 7 y 14 dias
#                                     # (correr antes season_2026)
#
# -c1 a proposito: las descargas van en serie para no saturar los APIs
# de la NASA (la doc de POWER advierte bloqueos por exceso de requests).
#
# Procedencia de los crudos (data/raw/, no versionado):
#   firms/viirs-snpp_{anio}_Bolivia.csv  <- NASA FIRMS, archivo anual por pais
#   power/{PARAM}_{anio}.csv             <- NASA POWER, API diario regional (AG)
#   geoBoundaries-BOL-ADM1_simplified.geojson <- geoBoundaries (dominio publico)
#   worldcover/worldcover_2021_{mosaico}_x8.tif <- ESA WorldCover 2021 (WF_RES=010 y season_2026)
#   modis/, grip4_density_total.zip, worldpop_bol_2012_1km.tif <- src/fuel.py (solo season_2026)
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
        f"{PROC}/dataset.parquet", MODEL, f"{TAB}/metricas.json", "src/new_fires.py", "src/satellite.py",
    output:
        f"{TAB}/new_fires.md",
        f"{TAB}/new_fires.json",
        f"{FIG}/new_fires.png",
    shell:
        f"{PY} src/new_fires.py"

# 8. Opcional, solo la grilla base: entrenar con 2023-2025 y medir en 2026.
#    Necesita FIRMS_MAP_KEY en .env; por eso no esta en `all`.
if C.GRID_NATIVA:
    rule season_2026:
        input:
            f"{TAB}/recent_years.md",
            f"{TAB}/fire_types.md",

    rule data_2026:
        input:
            f"{PROC}/dataset.parquet", "src/season_2026.py",
        output:
            f"{PROC}/dataset_2026.parquet",
            f"{PROC}/focos_2026.parquet",
            f"{TAB}/season_2026.json",
        shell:
            f"{PY} src/season_2026.py"

    # sequedad del combustible, vegetacion, uso de suelo, caminos y poblacion
    rule fuel:
        input:
            f"{PROC}/dataset.parquet", f"{PROC}/dataset_2026.parquet", "src/fuel.py",
        output:
            f"{PROC}/context.parquet",
        shell:
            f"{PY} src/fuel.py"

    rule recent_years:
        input:
            f"{PROC}/dataset.parquet", f"{PROC}/dataset_2026.parquet", f"{PROC}/focos_2026.parquet",
            f"{PROC}/context.parquet", "src/recent_years.py", "src/satellite.py",
        output:
            f"{TAB}/recent_years.md",
            f"{TAB}/recent_years.json",
            f"{FIG}/recent_years.png",
            f"{PROC}/predictions_2026.parquet",
            expand("models/recent/seed{i}.json", i=range(5)),
        shell:
            f"{PY} src/recent_years.py"

    rule fire_types:
        input:
            f"{TAB}/recent_years.md", expand("models/recent/seed{i}.json", i=range(5)), "src/fire_types.py",
        output:
            f"{TAB}/fire_types.md",
            f"{TAB}/fire_types.json",
            f"{FIG}/fire_types.png",
            f"{FIG}/fire_drivers.png",
        shell:
            f"{PY} src/fire_types.py"

# 9. Opcional, solo la grilla de 11 km: mañana, proximos 7 dias y dias 8 a 14, en 2026.
#    Usa los focos y el clima de la grilla base (correr antes season_2026).
if C.RES == "010":
    BASE = rel(C.rutas("base")["DATA_PROC"])

    rule week_ahead:
        input:
            f"{FIG}/week_ahead_map.png",
            f"{TAB}/week_ahead.md",

    rule fine_data:
        input:
            f"{BASE}/focos_grilla.parquet", f"{BASE}/focos_2026.parquet", POWER, LIMITE, USO_SUELO,
            "src/fine_data.py", "src/fuel.py",
        output:
            directory(f"{PROC}/week_ahead"),
        shell:
            f"{PY} src/fine_data.py"

    rule week_ahead_model:
        input:
            f"{PROC}/week_ahead", f"{BASE}/dataset.parquet", f"{BASE}/dataset_2026.parquet", "src/week_ahead.py",
        output:
            f"{TAB}/week_ahead.md",
            f"{TAB}/week_ahead.json",
            f"{PROC}/predictions_2026.parquet",
        shell:
            f"{PY} src/week_ahead.py"

    rule week_ahead_figures:
        input:
            f"{TAB}/week_ahead.json", f"{PROC}/predictions_2026.parquet", "src/week_ahead_figures.py",
        output:
            f"{FIG}/week_ahead_map.png",
            f"{FIG}/week_ahead_scores.png",
        shell:
            f"{PY} src/week_ahead_figures.py"
