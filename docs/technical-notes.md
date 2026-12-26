# Technical notes

Detail that does not fit in the [README](../README.md). The
[Spanish documentation](README.es.md) goes further on every section.

## Dataset

- One row per cell and day: 132 cells × 5,113 days (2012–2025) = 674,916 rows.
- The base grid is the native grid of NASA POWER (MERRA-2, 0.5° × 0.625°), so each
  cell has its own weather value.
- Hotspots come from VIIRS on Suomi NPP. Only presumed vegetation fires (`type = 0`)
  are kept, low-confidence detections are dropped, and dates are converted to
  Bolivian time (UTC−4) before a day is assigned.
- 2024 was a record year, with about 880,000 VIIRS hotspots in Bolivia, 2.5 times
  the 2023 count. It is in the test set, so the model never saw a year like it.

## Metrics

Accuracy says little when one class is rare, so the main metric is PR-AUC. The
tables in [outputs/tables/](../outputs/tables/) also report ROC-AUC, Brier score and
recall in the 10% of cell-days with the highest risk. The alert threshold (0.35)
maximises F1 on the validation years.

| Test year | PR-AUC | ROC-AUC |
|---|---|---|
| 2024 (record) | 0.812 | 0.926 |
| 2025 (low) | 0.738 | 0.928 |

PR-AUC depends on how common fire is, so the two years are not directly comparable.

## The 2026 experiment

[src/recent_years.py](../src/recent_years.py) looks no further back than 2019 and never
uses 2026 to decide anything.

- **Tuning.** For each set of training years, the number of trees and the alert
  threshold are chosen by training without 2025 and validating on it. The model is then
  trained again with 2025 included. Every score is the average of 5 seeds' predictions,
  and the intervals come from a bootstrap over whole weeks.
- **2026 rows.** They are built with the same code as the main dataset. Hotspots are
  the standard version until 30 September and near real time for October.
- **Outages.** A day from June to November without a single hotspot in Bolivia counts
  as an outage. A second satellite (NOAA-20) saw more than 40 hotspots on 46 of the 66
  days this rule finds, and fewer than 10 on the other 20. Cell-days whose next day was
  not observed are dropped, and a cell counts as new only if all 7 previous days were
  observed. The main metrics in `metricas.md` do not apply this correction: with it, the
  2024–2025 PR-AUC goes from 0.784 to 0.798.
- **Vegetation.** Each MODIS composite is used 20 days after it starts, so the model
  never sees the future. "Normal" for the season is the 2019–2022 average.
  Planetary Computer has no composites from mid-July to mid-November 2025, so the
  vegetation features are missing from September to early December of that year. This
  may hide part of their value.
- **Roads and people.** GRIP4 road density and WorldPop 2012 population, both fixed in
  time.

## Finer grids

```bash
uv run snakemake -c1                # base grid, needed for the comparison
WF_RES=025 uv run snakemake -c1     # about 27 km, 569 cells
WF_RES=010 uv run snakemake -c1     # about 11 km, 3,324 cells, adds land use
```

A finer grid makes fire rarer and the task harder, so scores from different grids
cannot be compared directly. [src/comparar_resoluciones.py](../src/comparar_resoluciones.py)
asks every model the same question instead (PR-AUC, test 2024–2025):

| Question: fire tomorrow in… | 11 km model | 27 km model | Base model | Persistence |
|---|---|---|---|---|
| the 11 km cell | **0.562** | 0.348 | 0.241 | 0.375 |
| the 27 km cell | 0.625 | **0.667** | 0.496 | 0.508 |
| the 55 × 65 km cell | 0.759 | 0.766 | **0.784** | 0.649 |

Each model is best at its own scale. The finer models do add real spatial detail,
because spreading a coarse prediction over small cells does not even beat
persistence. Weather is interpolated from POWER in both finer grids, so the extra
detail comes from hotspots and, at 11 km, land use. How much land use contributes
was measured later, on 2026 (next section).

### A week ahead at 11 km

[src/fine_data.py](../src/fine_data.py) builds the table and
[src/week_ahead.py](../src/week_ahead.py) trains and scores.

- **Same rows for the three questions.** A cell-day is kept only if all 14 days that
  follow were observed. That removes 64 of the 291 days from 1 January to 18 October
  2026, mostly in July and August.
- **No answers from the next period.** The last 14 days of each training period are left out.
- **Tuning.** Trees and threshold come from training without 2025 and validating on it.
  Scores are the average of 3 seeds. Training uses every row with fire and a quarter of the
  others with weight 4, to fit in 8 GB. Validation and test use every row.
- **The 55 km comparison** is trained on the same days and questions, and each small cell
  takes the risk of the large cell that contains its centre.
- **Calibration.** Below 0.2 the 7-day probabilities match what happened. Above that they
  are too high: rows between 0.4 and 0.6 average 0.49 and burned 41% of the time. 2026 had
  less fire than the training years.
- **Vegetation** has the same gap in 2025 as in the base experiment, so its value may be
  underestimated.

## Live predictions

`src/predict.py` uses the latest data and the same feature code as training.
It needs a free [FIRMS key](https://firms.modaps.eosdis.nasa.gov/api/map_key/) in
`.env` (copy `.env.example`), and works on the base grid only.

```bash
uv run python src/predict.py          # data up to yesterday, risk for today
uv run python src/evaluar_sombra.py   # score past predictions against what FIRMS saw
uv run python src/drift.py            # compare recent data with the training data
scripts/diario.sh                     # all three, with a log
```

- **Filling the gap in the weather data.** POWER is about 3 days late, so the last
  days come from Open-Meteo, adjusted per cell to match POWER. The match is good for
  temperature and pressure (daily correlation 0.85–0.95), weaker for rain (0.47) and
  close to nothing for deep soil moisture.
- **Refusing bad data.** On 20 October 2026, POWER published the 2026 rain
  multiplied by 24. Nothing failed, but the model would have seen a soaked Santa
  Cruz. `predict.py` now compares each variable with its historical range and stops
  if it looks wrong.
- **Refusing a silent satellite.** Suomi NPP stopped sending data on 2 November 2026,
  and the FIRMS API kept answering "0 hotspots" without an error. Live mode now stops
  if the satellite has no data for more than 2 days. **It cannot predict today until it
  uses another satellite**, such as NOAA-20.
- **Drift against the same season.** Weather and fire are so seasonal that comparing
  October with a full year always shows drift. `drift.py` compares with the same
  dates of each training year.

In a replay of August–September 2025, the predictions scored a PR-AUC of 0.807,
against 0.632 for persistence. That replay used POWER weather throughout, so it does
not include the cost of filling the gap with Open-Meteo.

## Tests

- [test_consistencia.py](../tests/test_consistencia.py): the live path reproduces the
  training features and probabilities. Needs the data.
- [test_features.py](../tests/test_features.py): neighbours, target, fixed heat
  sources, weather adjustment, finer grids and land use.
- [test_new_fires.py](../tests/test_new_fires.py): the new-fire split, alert metrics
  and bootstrap.
- [test_fuel.py](../tests/test_fuel.py) and
  [test_satellite.py](../tests/test_satellite.py): fuel dryness codes, vegetation dates,
  outages and the new or continuing split.
- [test_drift.py](../tests/test_drift.py),
  [test_fuentes_vivo.py](../tests/test_fuentes_vivo.py) and
  [test_app.py](../tests/test_app.py): drift, live sources and the dashboard.

## Ideas for next steps

- Move live predictions to NOAA-20, checking first that it counts hotspots like Suomi NPP.
- Use a separate alert threshold for cells without recent hotspots.
- Add forecast weather to the 7-day question, which now uses only what is known today.
