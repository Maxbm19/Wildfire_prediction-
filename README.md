# Wildfire_prediction

Predicción de **incendios en Santa Cruz, Bolivia**: para cada celda de ~55 × 65 km
del departamento, la probabilidad de que mañana aparezca al menos un **foco de
calor de NASA FIRMS**, a partir del clima de **NASA POWER** y del historial de
focos. Modelo base: **XGBoost**, con el mismo enfoque que
[Micuna](https://github.com/Maxbm19/micunaSowProject) (NASA Space Apps 2024),
llevado de 3 puntos fijos a una grilla que cubre todo el departamento.

Orquestado con **Snakemake** y ejecutado con **uv** (Astral).

## Cómo correr

Requiere [uv](https://docs.astral.sh/uv/). En una Mac Apple Silicon también
`libomp` (para XGBoost): `brew install libomp`.

```bash
uv sync                      # crea el venv e instala dependencias
uv run snakemake -c1         # corre TODO el pipeline (lo que falte)
uv run snakemake -c1 -n      # dry-run: muestra qué haría sin ejecutarlo
uv run snakemake -c1 -F      # fuerza recomputar todo de cero
```

La primera corrida baja ~320 MB de FIRMS (14 CSVs anuales de Bolivia) y hace 126
requests a POWER (9 parámetros × 14 años); tarda unos 15–20 minutos. Ninguna
fuente necesita API key.

Las salidas quedan en `outputs/` (figuras y tablas de métricas) y el modelo en
`models/xgb_fuego.json`.

## Datos (data/raw/, no versionado)

| Archivo | Origen |
|---------|--------|
| `firms/viirs-snpp_{año}_Bolivia.csv` | [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/country/), archivo anual por país (VIIRS S-NPP, 375 m, 2012–2025) |
| `power/{PARAM}_{año}.csv` | [NASA POWER](https://power.larc.nasa.gov/), API diario **regional** (`community=AG`, grilla MERRA-2 de 0.5° × 0.625°) |
| `geoBoundaries-BOL-ADM1_simplified.geojson` | [geoBoundaries](https://www.geoboundaries.org/) ADM1 de Bolivia (dominio público) |

Limitaciones de las fuentes:

- **FIRMS** publica el archivo anual del país recién cuando cierra el año
  (2026 todavía no existe). Para predecir con datos de esta semana hace falta
  el endpoint NRT, que pide un `MAP_KEY` gratuito.
- **POWER** regional acepta 1 parámetro y hasta 366 días por request; por eso se
  baja un archivo por parámetro y año. `ALLSKY_SFC_SW_DWN` (que usaba Micuna)
  quedó afuera porque viene en otra grilla (CERES, 1°), y `WD2M` porque trae
  valores de relleno en la región.

## Pipeline (DAG)

```
limite ─┐
firms ──┼─► dataset ─► train
power ──┘
```

| Paso | Script | Qué hace |
|------|--------|----------|
| limite | `src/download_boundary.py` | Polígono de Santa Cruz |
| firms | `src/download_firms.py` | Focos de calor anuales de Bolivia |
| power | `src/download_power.py` | Clima diario para la grilla |
| dataset | `src/build_dataset.py` | Panel celda × día con features y target |
| train | `src/train.py` | XGBoost + baselines, métricas y figuras |

Toda la configuración (área, años, parámetros, split, horizonte) está en
`src/config.py`.

## Planteamiento

- **Unidad**: celda MERRA-2 × día. Se usan las celdas que tocan el
  departamento; `frac_area` es la fracción de la celda dentro de Santa Cruz.
- **Focos**: solo `type = 0` (presunto incendio de vegetación; se descartan
  volcanes, fuentes industriales fijas y offshore) y sin confianza baja. La fecha
  se pasa a hora local de Bolivia (UTC−4) antes de asignar el día.
- **Target** `y`: hay ≥ 1 foco en la celda en `t+1 … t+HORIZON_DIAS`
  (por defecto 1: "¿habrá fuego mañana?").
- **Features** (solo información hasta el día `t`):
  - clima del día: temperatura máx/mín, humedad relativa y específica, lluvia,
    viento, humedad del suelo superficial y de raíces, presión, VPD aproximado
  - lluvia acumulada 7 / 7–14 (las de Micuna) / 30 / 90 días y días seguidos
    sin lluvia
  - medias de 7 días y secado del suelo en 7 días
  - focos de la celda hoy, 7, 30 y 365 días, misma ventana del año pasado,
    días desde el último foco
  - focos en las 8 celdas vecinas (hoy y 7 días)
  - estacionalidad (día del año en seno/coseno, mes) y ubicación
- **Split temporal** (nunca aleatorio, para no filtrar el futuro):
  train 2012–2021, valid 2022–2023 (early stopping y umbral), test 2024–2025.
  2024 fue récord: ~880 mil focos VIIRS en Bolivia, 2,5 veces los de 2023.
- **Métricas**: casi ninguna celda-día tiene foco, así que la accuracy no sirve.
  Se reporta **PR-AUC** (principal), ROC-AUC, Brier y **recall@top10%**
  (qué fracción de los incendios cae en el 10 % de celdas-día de mayor riesgo).
- **Baselines**: persistencia (focos de la celda en los últimos 7 días) y
  climatología (tasa histórica de la celda en ese mes). Si el modelo no le gana
  a la persistencia, no aporta.

## Resultados (modelo base, horizonte 1 día)

132 celdas × 5.113 días = 674.916 filas. El 18 % de las celdas-día tiene al
menos un foco: con celdas de ~55 × 65 km el fuego es frecuente en la temporada
seca, y por eso la etiqueta binaria se satura (2024 tuvo 2,5 veces más focos que
2023, pero la tasa de celdas-día con fuego solo subió de 20 % a 22 %).

| conjunto | modelo | PR-AUC | ROC-AUC | recall@top10% (máx) | Brier |
|---|---|---|---|---|---|
| test 2024–25 | **xgboost** | **0.784** | **0.929** | **0.471** (0.548) | **0.076** |
| test 2024–25 | persistencia 7d | 0.649 | 0.877 | 0.404 (0.548) | — |
| test 2024–25 | climatología celda-mes | 0.535 | 0.844 | 0.331 (0.548) | 0.113 |
| test 2024 (récord) | xgboost | 0.812 | 0.926 | 0.410 (0.448) | 0.085 |
| test 2025 (año bajo) | xgboost | 0.738 | 0.928 | 0.538 (0.706) | 0.066 |

Tasa base en test: 18,3 % (un modelo al azar tendría PR-AUC ≈ 0,18). El
"máx" del recall@top10% es el techo posible: cuando hay más celdas-día con
fuego que el 10 % de las filas, ni un modelo perfecto las mete todas en el top.
Tabla completa (valid y cada año) en `outputs/tables/metricas.md`.

- **Le gana a los dos baselines en todos los conjuntos**, incluido 2024, que
  fue un año fuera de distribución (récord) y no estaba en el entrenamiento.
- **Punto de operación**: con el umbral que maximiza F1 en valid (0,35), en test
  acierta el 66 % de las alertas (precisión) y detecta el 75 % de las
  celdas-día con fuego (recall).
- **Qué aprende**: domina el historial de focos (30 y 7 días, días desde el
  último foco, vecinas): el fuego es muy persistente. Del clima pesa sobre todo
  la **lluvia del día**, y después la humedad y el VPD. El modelo es, en
  esencia, "persistencia corregida por clima", y esa corrección es la que le
  suma +0,13 de PR-AUC sobre la persistencia sola.

![Curva PR en test](outputs/figures/curva_pr.png)

![Importancia de features](outputs/figures/importancia_shap.png)

Mapa del día con más focos del test (11 sep 2024, 25.616 focos en Santa
Cruz): riesgo predicho con datos hasta el día anterior vs. focos observados.

![Mapa de riesgo](outputs/figures/mapa_riesgo.png)

### Limitaciones

- La predicción a 1 día se apoya mucho en "ya había fuego cerca". Para alerta
  temprana (antes del primer foco de la temporada) conviene medir el modelo
  solo en celdas sin focos recientes, o subir el horizonte.
- El clima es el observado (reanálisis), no un pronóstico: en operación el
  error del pronóstico va a bajar un poco el rendimiento.
- Celdas grandes: sirve para priorizar zonas a nivel regional, no para ubicar
  un incendio puntual.

## Próximos pasos

- **Predicción operativa**: un `src/predict.py` con FIRMS NRT (`MAP_KEY`) y el
  pronóstico de clima (Open-Meteo, que ya usaba Micuna) para el riesgo de mañana.
- **Más contexto**: NDVI/cobertura (MODIS MOD13Q1, como en el paper de Oulad
  Sayad et al.), uso de suelo (frontera agrícola, chaqueos), distancia a
  caminos y poblados.
- **Horizonte**: probar 3 y 7 días (`HORIZON_DIAS`) y celdas más finas.
- **Calibración y umbral** según el uso (alerta temprana vs. patrullaje).
