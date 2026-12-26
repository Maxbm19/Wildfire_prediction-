# Next-day fire prediction in Santa Cruz, Bolivia (documentación completa en español)

> La portada del repo está en inglés: [README.md](../README.md). Ahí está también el
> análisis de **fuego nuevo y fuego que continúa**, el modelo entrenado con 2023–2025 y
> medido en 2026, la prueba con combustible, caminos y población, y la predicción **a una
> semana en cuadros de 11 km**, posteriores a este texto.
>
> Suomi NPP dejó de transmitir el 2 de noviembre de 2026: la predicción en vivo se detiene
> con un aviso hasta que el proyecto use otro satélite.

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
| `worldcover/worldcover_2021_{mosaico}_x8.tif` | [ESA WorldCover](https://esa-worldcover.org/) 2021 v200 (10 m, CC BY 4.0), bucket público de AWS; solo la grilla de ~11 km. Se baja la vista reducida ×8 (~75 m) de los 9 mosaicos de 3° que cubren el área |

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
firms ──┤
power ──┼─► dataset ─► train ─► comparar   (comparar: solo grillas finas)
(worldcover, solo WF_RES=010) ──┘
```

| Paso | Script | Qué hace |
|------|--------|----------|
| limite | `src/download_boundary.py` | Polígono de Santa Cruz |
| firms | `src/download_firms.py` | Focos de calor anuales de Bolivia |
| power | `src/download_power.py` | Clima diario para la grilla |
| worldcover | `src/uso_suelo.py` | Uso de suelo (solo la grilla de ~11 km) |
| dataset | `src/build_dataset.py` | Panel celda × día con features y target |
| train | `src/train.py` | XGBoost + baselines, métricas y figuras |
| comparar | `src/comparar_resoluciones.py` | Grilla fina contra las más gruesas, sobre la misma pregunta |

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

![Curva PR en test](../outputs/figures/curva_pr.png)

![Importancia de features](../outputs/figures/importancia_shap.png)

Mapa del día con más focos del test (11 sep 2024, 25.616 focos en Santa
Cruz): riesgo predicho con datos hasta el día anterior vs. focos observados.

![Mapa de riesgo](../outputs/figures/mapa_riesgo.png)

### Limitaciones

- La predicción a 1 día se apoya mucho en "ya había fuego cerca". Para alerta
  temprana (antes del primer foco de la temporada) conviene medir el modelo
  solo en celdas sin focos recientes, o subir el horizonte.
- El clima es el observado (reanálisis), no un pronóstico: en operación el
  error del pronóstico va a bajar un poco el rendimiento.
- Celdas grandes: sirve para priorizar zonas a nivel regional, no para ubicar
  un incendio puntual.

### Cuadros más chicos (~27 km, experimento)

```bash
WF_RES=025 uv run snakemake -c1                 # mismos crudos; productos en carpetas g025/
WF_RES=025 PORT=8051 uv run python src/app.py   # la interfaz con cuadros de ~27 km
```

`WF_RES=025` arma la grilla con cuadros de 0,25° × 0,25° (~27 × 27 km): **569
cuadros** en vez de 132. Los focos se cuentan a esa escala; el clima de POWER se
**interpola** (bilineal) a cada cuadro, porque POWER no tiene más detalle. Todo
se guarda aparte (`data/processed/g025/`, `models/g025/`, `outputs/*/g025/`,
`data/live/g025/`), así que el modelo base, la app y el modo sombra no cambian.

En un cuadro chico el fuego es más raro (7,6 % de las celdas-día, contra 18 %),
así que sus métricas no se comparan directo con las de la grilla base.
`src/comparar_resoluciones.py` pone los dos modelos frente a la **misma
pregunta** en el test 2024–2025:

| pregunta | modelo | PR-AUC |
|---|---|---|
| ¿foco mañana en el cuadro de ~27 km? | **modelo fino** | **0,667** |
| | modelo base repartido en los cuadros | 0,496 |
| | persistencia 7 días del cuadro | 0,508 |
| ¿foco mañana en la celda de 55 × 65 km? | modelo base | 0,784 |
| | modelo fino juntado (1 − ∏(1 − p)) | 0,766 |

Los cuadros chicos **agregan detalle real**: ubican el fuego mucho mejor que el
modelo base repartido (que ni siquiera le gana a la persistencia a esa escala),
y juntados vuelven casi al mismo resultado que el modelo base. Con la regla de
alerta elegida en valid (≥ 31 %), en test acierta el 59 % de las alertas y
cubre el 63 % de los cuadros-día con fuego. Tabla completa en
`outputs/tables/g025/`.

Por ahora la grilla fina es **solo para entrenar y simular** (`predict.py
--historico`): en vivo frena, porque el control de calidad de POWER y el empalme
con Open-Meteo están validados en la grilla base.

### Cuadros de ~11 km (experimento)

```bash
uv run snakemake -c1 && WF_RES=025 uv run snakemake -c1   # antes: la comparación usa esos dos modelos
WF_RES=010 uv run snakemake -c1                            # productos en carpetas g010/
WF_RES=010 PORT=8052 uv run python src/app.py
```

`WF_RES=010` arma cuadros de 0,1° × 0,1° (~11 × 11 km): **3.324 cuadros** y
17 millones de filas (2,05 % con fuego). Tarda ~15 min en una Mac de 8 GB
(dataset 2 min, modelo 12 min) y reusa los crudos de siempre. Qué tiene de
nuevo, además de contar los focos a esa escala:

- **Uso de suelo con detalle real**: la fracción de cada cuadro con bosque,
  arbustal, pastizal, cultivo, urbano, agua y humedal según ESA WorldCover
  2021 (10 m; `src/uso_suelo.py`, ~75 m alcanzan para fracciones de 11 km).
  El pastizal es la 3.ª feature más importante del modelo y el cultivo la 9.ª.
  Ojo: el mapa es de 2021. Para el test es información pasada, pero en train
  el modelo ve un mapa que ya refleja parte de los desmontes y quemas de esos
  años.
- **El clima sigue siendo POWER interpolado**. ERA5-Land (~9 km) por la API
  del archivo de Open-Meteo no entra en el límite gratuito: cada cuadro cuenta
  una llamada por cada 14 días, así que 3.324 cuadros × 5.113 días / 14 ≈
  **1,2 millones de llamadas**, más de 120 días al tope de 10.000 por día (y
  4 meses al de 300.000 por mes). Además, en ERA5-Land la lluvia y el viento
  vienen del forzante de ERA5 (0,25°, ~27 km): la variable de clima que más
  pesa no ganaría detalle. Ver *Próximos pasos* para un camino sin cuota.
- **Memoria**: las features se arman por bloques de 300 cuadros
  (`BLOQUE_CELDAS`) y el dataset se reescribe ordenado por (fecha, cuadro).
  La base y la de 27 km salen **idénticas** al código anterior
  (`assert_frame_equal` exacto de los cinco parquet, también con bloques de 37
  celdas, y el mismo hash de los dos modelos). Con más de 5 millones de filas,
  `train.py` lee el parquet por años (`QuantileDMatrix`) y entrena con todos
  los positivos y 1 de cada 4 negativos, con peso 4 (valid y test van
  completos). Con los 12 millones de filas el entrenamiento swapeaba (~11 s por
  ronda); así va a ~0,5 s y 1,2 GB. Ese atajo no cuesta nada: la de 27 km
  entrenada igual da PR-AUC 0,666 contra 0,667.

Misma pregunta para las tres grillas (`src/comparar_resoluciones.py`), test
2024–2025:

| pregunta | modelo | PR-AUC | ROC-AUC | Brier |
|---|---|---|---|---|
| ¿foco mañana en el cuadro de ~11 km? (2,4 % de los cuadros-día) | **modelo 11 km** | **0,562** | **0,953** | **0,015** |
| | modelo 27 km repartido en los cuadros | 0,348 | 0,929 | 0,039 |
| | modelo base repartido en los cuadros | 0,241 | 0,909 | 0,122 |
| | persistencia 7 días del cuadro | 0,375 | 0,846 | — |
| ¿foco mañana en el cuadro de ~27 km? | modelo 27 km | 0,667 | 0,936 | 0,043 |
| | modelo 11 km juntado (1 − ∏(1 − p)) | 0,625 | 0,926 | 0,047 |
| ¿foco mañana en la celda de 55 × 65 km? | modelo base | 0,784 | 0,929 | 0,076 |
| | modelo 27 km juntado | 0,766 | 0,923 | 0,081 |
| | modelo 11 km juntado | 0,759 | 0,921 | 0,084 |

- **Achicar a 11 km agrega detalle real otra vez**: a esa escala el modelo de
  11 km saca 0,562 contra 0,348 del de 27 km repartido (+0,21; de 27 a 55 km
  la ganancia había sido +0,17), y es el único que le gana a la persistencia
  del cuadro. Cuánto de eso viene del uso de suelo y cuánto de contar los
  focos más fino se mide con `WF_RES=010 uv run python src/ablacion.py
  sin-uso-suelo` (todavía sin correr).
- **Juntado pierde un poco**: en la pregunta de 27 km da 0,625 contra 0,667
  del modelo de 27 km, y en la de 55 × 65 km, 0,759 contra 0,784. Parte es
  geométrica (0,1° no encaja en 0,25°: el cuadro se asigna por su centro) y
  parte es que 1 − ∏(1 − p) trata como independientes cuadros vecinos que no
  lo son. Para responder a 27 km, conviene el modelo de 27 km.
- Con la regla de alerta elegida en valid (≥ 23 %), en test acierta el 51 %
  de las alertas y cubre el 55 % de los cuadros-día con fuego. Tablas en
  `outputs/tables/g010/`; el control del submuestreo, en
  `outputs/tables/g025/ablacion_submuestreo.md`.

Igual que la de 27 km, es **solo para entrenar y simular** (en vivo frena con
`fuentes_vivo.exigir_grilla_base`).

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
uv run python src/drift.py                       # data drift de los últimos 14 días vs. el entrenamiento
scripts/diario.sh                                # las tres cosas, con log en data/live/diario.log
```

Cada corrida deja en `data/live/predicciones/<día objetivo>` un `.csv` (celdas
ordenadas por riesgo, con `alerta = prob ≥ umbral`), un `.png` con el mapa y un
`.json` con qué datos se usaron, y suma la predicción al registro
`data/live/sombra/predicciones.parquet` y el vector completo de features (el
que vio el modelo, marcando las celdas-día con clima empalmado de Open-Meteo) a
`data/live/sombra/features.parquet`. Por defecto usa los datos **hasta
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

### Data drift

`src/drift.py` compara los últimos 14 días del modo sombra (`--dias` para
cambiarlo) con lo que vio el modelo al entrenar, **en las mismas fechas** de
cada año de train (2012–2021, ± 7 días): el clima y el fuego de Santa Cruz son
tan estacionales que comparar octubre con el año entero daría drift siempre.
Mide tres cosas:

- **Features**: PSI (bins en los deciles de train) y KS (solo el estadístico D:
  con miles de celdas-día autocorrelacionadas, cualquier diferencia sale
  "significativa") para las 32 features que dependen de los datos (ubicación y
  calendario quedan afuera). PSI < 0,1 estable, 0,1–0,25 moderado, > 0,25 alerta.
- **Predicción**: la distribución de `prob` contra la del modelo en valid y test
  en la misma ventana (sin los años que se están monitoreando).
- **Desempeño**: PR-AUC y Brier por semana, contra la persistencia, con las
  etiquetas que `evaluar_sombra.py` deja en `observado.parquet`.

Queda en `data/live/sombra/drift.{md,json,png}`, y `diario.sh` lo corre después
de evaluar. El reporte dice también qué parte de la ventana usó clima empalmado
de Open-Meteo (`dia_t_empalmado` y `dias_empalmados` en `features.parquet`). En
vivo va a ser casi todo, porque POWER llega con ≈3 días de atraso, así que el
drift del clima incluye el costo del empalme.

**Cómo leerlo**: en 14 días de un solo año, la variación normal entre años ya
pasa 0,25 en casi todo el clima. Por eso, para cada feature, el reporte trae el
**mayor PSI de un año de train contra los otros nueve** ("máx. train"); lo que
importa es superarlo. En la simulación histórica (datos del 17 al 30 de sep de
2025) hay 14 features en "alerta", pero solo dos superan a todos los años de
train: `lluvia_90d` (40 mm vs. 79 de la referencia) y `focos_anio_pasado` (×7:
la ventana del año anterior es septiembre de 2024, el récord). Aun así el modelo
le ganó a la persistencia todas las semanas (PR-AUC 0,60–0,87 vs. 0,43–0,81), y
la distribución de `prob` es estable contra valid (PSI 0,06).

```bash
uv run python src/drift.py --historico   # sobre la simulación de predict --historico
```

### Verificación

- `tests/test_consistencia.py`: para fechas del dataset, `predict.py
  --historico` reproduce **exactamente** (< 10⁻⁶) las features y probabilidades
  del entrenamiento, incluida una fecha cuya ventana cruza dos archivos anuales.
- `tests/test_fuentes_vivo.py`: tramos de la API de FIRMS y corte SP/NRT.
- `tests/test_features.py`: vecinas, días-desde, target, fuentes fijas, empalme,
  y para las grillas finas: el armado por bloques da el mismo panel que todo de
  una vez, los ejes de 0,1° coinciden con la asignación de focos y las
  fracciones de uso de suelo.
- `tests/test_drift.py`: PSI (≈ 0 con la misma distribución, > 0,25 corrida un
  desvío, features con muchos ceros), KS y ventanas que cruzan el fin de año.
  Y en `test_consistencia.py`, el camino en vivo con 3 días empalmados: quedan
  marcados y las features no cambian si Open-Meteo coincide con POWER.
- **Simulación del modo sombra** con datos históricos (agosto–septiembre 2025,
  61 días: `predict.py --fecha 2025-08-01 --hasta 2025-09-30 --historico` +
  `evaluar_sombra.py --historico`): PR-AUC 0,807 vs. 0,632 de la persistencia;
  las alertas aciertan el 63 % de las veces y cubren el 86 % de las celdas-día
  con fuego. Las etiquetas que reconstruye el evaluador coinciden 100 % con las
  del dataset. Ojo: esa simulación usa clima de POWER, no el empalme; el costo
  del empalme lo mide recién el modo sombra real.

```bash
uv run pytest                 # los que necesitan datos se saltean si no se corrio el pipeline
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

## Interfaz gráfica

```bash
uv run python src/app.py      # abrir http://127.0.0.1:8050
```

Una app local (Dash) para mirar las predicciones sin abrir CSVs:

- **Tamaño de zona**: 55 × 65 km (132 zonas), 27 × 27 km (569 zonas) o
  11 × 11 km (3.324 zonas), cada una con su propio modelo (las finas aparecen
  si se corrió `WF_RES=025` / `WF_RES=010`).
- **Mapa del día**: las zonas pintadas según el riesgo (borde oscuro = en
  alerta) y, en la simulación, los focos que el satélite detectó ese día. Las
  flechas cambian de día y un clic en una zona la selecciona.
- **Por qué**: para la zona elegida, los factores que más empujan su riesgo
  hacia arriba o hacia abajo (contribuciones SHAP del modelo, agrupadas y en
  lenguaje común: "días seguidos sin lluvia", "focos en zonas vecinas"…).
- **Zonas con más riesgo** del día.
- **Cómo le viene yendo**: zonas en alerta vs. zonas con fuego, día a día, y
  cuántas alertas acertaron (un clic en un día lo abre en el mapa); y, si ya
  corrió `src/drift.py`, cuántas variables cambiaron respecto del
  entrenamiento y el acierto semanal contra la persistencia.

Dos modos: **Simulación histórica** (un día que todavía no se simuló se calcula
con *Calcular este día*) y **En vivo** (por ahora solo con zonas de 55 × 65 km).
En vivo, la app muestra el **estado de los datos** (hasta dónde llega FIRMS con
la `MAP_KEY`, hasta dónde llega POWER y si pasa el control de calidad, y con
qué datos se hizo la última predicción). *Predecir hoy* corre `predict.py` y
muestra en pantalla el motivo si algo lo frena; mientras POWER publique la
lluvia escalada aparece además *Predecir corrigiendo la lluvia (÷ 24)*. El mapa
es propio, sin teselas de terceros: funciona sin claves ni servicios externos
(solo la tipografía viene de Google Fonts).

## Próximos pasos

- **Medir el empalme sin esperar**: con la API *historical forecast* de
  Open-Meteo (pronósticos archivados desde 2022) se puede re-simular 2025
  reemplazando los últimos días de POWER por Open-Meteo empalmado.
- **Riesgo para mañana** con el pronóstico de Open-Meteo (hoy predice el día
  siguiente a los datos observados) y horizontes de 3 y 7 días.
- **Más contexto**: NDVI/cobertura (MODIS MOD13Q1, como en el paper de Oulad
  Sayad et al.), uso de suelo que cambie por año (MapBiomas Bolivia, para la
  frontera agrícola y los chaqueos), distancia a caminos y poblados.
- **Clima de ~9 km para la grilla de 11 km sin cuota**: el bucket público de
  Open-Meteo en AWS (`s3://openmeteo`, `data/copernicus_era5_land/`) tiene
  ERA5-Land por año desde 1950 (temperatura, punto de rocío, humedad y
  temperatura del suelo) y ERA5 (0,25°) para lluvia y viento. Son archivos
  `.om` globales (~9,5 GB por variable y año) que se pueden leer por rangos
  con `omfiles`, bajando solo el pedazo de Santa Cruz.
- **Calibración y umbral** según el uso (alerta temprana vs. patrullaje).
