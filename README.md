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

## Predicción en vivo y modo sombra

`src/predict.py` calcula el riesgo de cada celda con los datos más recientes,
usando el modelo entrenado y **las mismas funciones de features** que el
entrenamiento. `src/evaluar_sombra.py` compara después esas predicciones con lo
que FIRMS detectó, para medir el modelo en vivo antes de confiar en él.

### Puesta en marcha

1. Pedir una `MAP_KEY` gratuita de FIRMS en
   <https://firms.modaps.eosdis.nasa.gov/api/map_key/> y guardarla en `.env`
   (copiando `.env.example`; `.env` no se versiona).
2. Tener el pipeline corrido (`uv run snakemake -c1`): predict usa el modelo,
   la grilla y la historia procesada.
3. Probar la key: `uv run python src/fuentes_vivo.py chequear`

```bash
uv run python src/predict.py                     # datos hasta ayer -> riesgo para hoy
uv run python src/predict.py --fecha 2026-10-19  # datos hasta esa fecha -> riesgo del día siguiente
uv run python src/evaluar_sombra.py              # métricas del modo sombra (días ya cerrados)
scripts/diario.sh                                # las dos cosas, con log en data/live/diario.log
```

Cada corrida deja en `data/live/predicciones/<día objetivo>` un `.csv` (celdas
ordenadas por riesgo, con `alerta = prob ≥ umbral`), un `.png` con el mapa y un
`.json` con qué datos se usaron, y suma la predicción al registro
`data/live/sombra/predicciones.parquet`. Por defecto usa los datos **hasta
ayer**: así todo lo que entra es observado (día completo), como en el
entrenamiento.

### De dónde salen los datos

| | Hasta 2025 | Desde 2026 |
|---|---|---|
| Focos | archivo anual (ya procesado) | API de FIRMS: `VIIRS_SNPP_SP` donde ya existe, `VIIRS_SNPP_NRT` (≈3 h de atraso) para lo reciente, en tramos de 5 días |
| Clima | POWER (archivos anuales) | POWER del año en curso (≈3 días de atraso) + **Open-Meteo** para esos últimos días |

- Solo **VIIRS S-NPP**, el sensor del entrenamiento: sumar NOAA-20/21 subiría los
  conteos de focos y el modelo leería más riesgo del real.
- La API no trae la columna `type`, así que los focos a ≤ ~1 píxel de una
  **fuente fija** histórica (industria, quemadores) se descartan con una
  máscara armada con el archivo. Y como la API trae también Brasil y Paraguay,
  se filtra a Bolivia, igual que el archivo anual.
- **Empalme Open-Meteo → POWER**: por celda se ajusta `POWER ≈ a + b·OpenMeteo`
  en los ~60 días donde hay ambos, y con eso se llenan los días que POWER todavía
  no publicó (la lluvia usa solo un factor, para no inventar lluvia con el
  intercepto). Correlación diaria medida el 20-oct-2026: presión 0,95;
  temperatura 0,85–0,89; humedad específica 0,84; humedad relativa 0,72;
  viento 0,60; lluvia 0,47; humedad de suelo 0,28 (superficial) y ≈ 0
  (raíces). Los totales de lluvia coinciden (2,4 vs 2,5 mm/día), pero no el día
  exacto de cada chubasco. Como solo se llenan 2–3 días, el modo sombra va a
  medir cuánto cuesta.
- Open-Meteo gratis es para **uso no comercial** y cuenta "llamadas
  ponderadas" (cada celda y cada 14 días cuentan). La primera corrida pide 92
  días (Open-Meteo devuelve ~2 meses con datos; ≈2 min, con pausas para no pasar
  el límite por minuto) y los guarda; las siguientes piden solo los últimos ~7.

### Control de calidad

`predict.py` **no predice con datos dudosos**: compara el año en curso de POWER
con la climatología de los mismos meses (2012–2025) y revisa rangos físicos. El
**20-oct-2026 POWER publicó la lluvia de 2026 multiplicada por 24**: la lluvia
del 8-oct en el mismo punto valía 0,52 mm consultada el 19-oct y 12,48 mm
consultada el 20-oct (2024–2025 seguían bien). Sin este control, el empalme habría escalado Open-Meteo ×22 y el modelo
habría visto un Santa Cruz empapado, sin ningún error. Ahora frena con:

```
POWER no paso el control de calidad (no se predice con datos dudosos):
  - PRECTOTCORR: 1382 valores fuera de [0, 400] (max 2358.0)
  - PRECTOTCORR: media 66.67 vs historica 2.47 en meses 1-10 (x27.0)
```

Si se confirma un factor, se puede corregir a mano con
`--factor-lluvia-power 24` (queda registrado en el `.json` de la predicción).

### Verificación

- `tests/test_consistencia.py`: para fechas del dataset, `predict.py
  --historico` reproduce **exactamente** (< 10⁻⁶) las features y probabilidades
  del entrenamiento, incluida una fecha cuya ventana cruza dos archivos anuales.
- `tests/test_fuentes_vivo.py`: tramos de la API de FIRMS y corte SP/NRT.
- `tests/test_features.py`: vecinas, días-desde, target, fuentes fijas, empalme.
- **Simulación del modo sombra** con datos históricos (agosto–septiembre 2025,
  61 días: `predict.py --fecha 2025-08-01 --hasta 2025-09-30 --historico` +
  `evaluar_sombra.py --historico`): PR-AUC 0,807 vs. 0,632 de la persistencia;
  las alertas aciertan el 63 % de las veces y cubren el 86 % de las celdas-día
  con fuego. Las etiquetas que reconstruye el evaluador coinciden 100 % con las
  del dataset. Ojo: esa simulación usa clima de POWER, no el empalme; el costo
  del empalme lo mide recién el modo sombra real.

```bash
uv run pytest                 # 15 tests
```

### Correrlo todos los días

Con datos hasta ayer, conviene correrlo temprano (p. ej. 07:00 en Bolivia): los
pasos de S-NPP de ayer ya están en FIRMS NRT. En la Mac, con `launchd` (corre al
despertar si la Mac estaba dormida a esa hora): un plist en
`~/Library/LaunchAgents/` que ejecute `scripts/diario.sh` con
`StartCalendarInterval` a las 7:00. Ojo con la época: fines de octubre ya es el
final de la temporada de fuego en Santa Cruz (lluvias desde mediados de mes),
así que las próximas semanas van a tener pocos focos; la prueba exigente del
modo sombra es la temporada 2027 (julio–octubre).

## Próximos pasos

- **Medir el empalme sin esperar**: con la API *historical forecast* de
  Open-Meteo (pronósticos archivados desde 2022) se puede re-simular 2025
  reemplazando los últimos días de POWER por Open-Meteo empalmado.
- **Riesgo para mañana** con el pronóstico de Open-Meteo (hoy predice el día
  siguiente a los datos observados) y horizontes de 3 y 7 días.
- **Más contexto**: NDVI/cobertura (MODIS MOD13Q1, como en el paper de Oulad
  Sayad et al.), uso de suelo (frontera agrícola, chaqueos), distancia a
  caminos y poblados.
- **Celdas más finas** (hoy ~55 × 65 km, la grilla de POWER).
- **Calibración y umbral** según el uso (alerta temprana vs. patrullaje).
