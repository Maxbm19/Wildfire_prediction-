# Next-day fire prediction in Santa Cruz, Bolivia

[![tests](https://github.com/Maxbm19/wildfire-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/Maxbm19/wildfire-prediction/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Will a satellite see fire in this area tomorrow? This project answers that for
132 cells (about 55 × 65 km each) covering the department of Santa Cruz, using
open NASA data and an XGBoost model. It then asks a harder question:
**how much of that skill is anticipating new fires, and how much is noticing that
places already burning keep burning?**

[Documentación completa en español](docs/README.es.md)

> **This is a machine learning exercise, not a warning system.** Do not use it to
> make safety decisions. For fire monitoring in Bolivia, see
> [SATRIFO](https://incendios.fan-bo.org/Satrifo/mapa-interactivo/) (run by FAN) and
> the alerts of the Santa Cruz departmental government.

![Predicted risk for 11 September 2024 and the hotspots observed that day](outputs/figures/mapa_riesgo.png)

*Predicted risk for 11 September 2024, the day with the most hotspots in the test
period, using data up to the day before. Darker red is higher risk, a black border
is an alert, and the dots are the hotspots the satellite then detected.*

## Results on 2026

The model is trained on 2023–2025 and tested on January to October 2026, a year
that was not used for any decision. Fire was seen on 13% of those cell-days, so a
random model would score a PR-AUC of about 0.13.

| PR-AUC on 2026 | All | Fires that continue | New fires |
|---|---|---|---|
| **XGBoost, trained on 2023–2025** | **0.692** | **0.748** | 0.171 |
| XGBoost, trained on 2019–2025 | 0.690 | 0.745 | **0.182** |
| Usual rate for that cell and month | 0.534 | 0.604 | 0.097 |
| Hotspots in the cell in the last 7 days | 0.521 | 0.587 | 0.027 |

**Three recent years are enough overall.** The extra years only help with new
fires, and only a little: the difference is about 0.01 (95% interval 0.004 to
0.017). New fires are rare, so extra examples probably help.

### New fires and fires that continue

A fire is *continuing* if the same cell had a hotspot in the last 7 days, and *new*
if it had none.

![Chance of fire by days since the last hotspot, fires by month, and where new fires appear](outputs/figures/fire_types.png)

- **Most fire is fire that continues.** From 2023 to 2026, 91% of the cell-days with
  fire were continuing and 9% were new.
- **The chance drops fast.** If a cell burned today, the chance of fire tomorrow is
  67%. After one quiet day it is 28%, and after a month it is about 2%.
- **New fires happen all year.** About two cells a day have one in every month. The
  dry season is different because fires keep burning: from 5 continuing cells a day
  in April to 42 in September.
- **A new fire often stays.** In 62% of cases the cell has hotspots again within the
  next 7 days.

This is why an average score is misleading. With the same alert threshold, chosen on
2025:

| Cell in the last 7 days | Alerts that were right | Fires that got an alert |
|---|---|---|
| Had hotspots | 64% | 73% |
| Had none (new fires) | 33% | **2%** |

The model ranks new fires better than chance, but it almost never raises an alert
for one.

### Do fuel, roads and people help?

Not at this scale. Four groups of features were added to the 2023–2025 model: dryness
of the fuel (Canadian Fire Weather Index codes), satellite vegetation, land use, and
roads and population.

| Added to the model | All | Fires that continue | New fires |
|---|---|---|---|
| Nothing | 0.692 | 0.748 | 0.171 |
| Dryness of the fuel | 0.692 | 0.748 | 0.172 |
| Vegetation | 0.692 | 0.748 | 0.171 |
| Land use, roads, people | 0.692 | 0.748 | 0.176 |
| All of them | 0.693 | 0.748 | 0.175 |

Every 95% interval for the change includes zero. The likely reasons are that dryness
is computed from weather the model already has, and that land use, roads and
population do not change with time, while the model already knows which cell it is
looking at. A cell of 55 × 65 km also averages away detail, so they were tried again
on finer cells (next section).

Full tables: [years and features](outputs/tables/recent_years.md),
[new and continuing fires](outputs/tables/fire_types.md).

### A week ahead, on smaller cells

Large cells cannot say *where* a fire is, and one day is little notice. So the same
experiment (train on 2023–2025, test on 2026) was repeated on 3,324 cells of
11 × 11 km, with three questions: fire tomorrow, in the next 7 days, and in days 8 to
14. Here a fire is *new* only if neither the cell nor the 8 cells around it had a
hotspot in the last 7 days.

![Risk for 19 to 25 October 2026 on large and small cells, and the cells that burned](outputs/figures/g010/week_ahead_map.png)

*The week with the most cells on fire in the 2026 test. Each map gives the chance for
its own cell size, so large cells are naturally darker.*

![PR-AUC of the model and the simple rules for each question](outputs/figures/g010/week_ahead_scores.png)

- **Small cells locate fire much better.** For the next 7 days the 11 km model scores
  0.44, against 0.22 when each small cell takes the risk of its 55 km cell.
- **A week is the more useful question, but not an easier one to rank.** PR-AUC goes up
  partly because fire is more common in a week than in a day. A fairer measure is how
  many new fires fall in the 10% of cell-days with the highest risk: 69% for tomorrow,
  64% for the next 7 days and 66% for days 8 to 14. The usual rate for the cell and month
  gets 41%, 47% and 51%. So new fires can be ranked two weeks ahead about as well as
  one day ahead.
- **It can now raise some alerts for new fires.** For tomorrow it raises none. For the
  next 7 days it finds 8% of them and is right 32% of the time. For days 8 to 14 it is
  11% and 34%. It still misses about nine in ten.
- **Its advantage shrinks with time.** For days 8 to 14 in cells next to a recent
  fire, the usual rate for the month does as well as the model (0.33 and 0.32).
- **Fuel, land use, roads and people help little.** For the next 7 days there is a small
  gain next to recent fires (0.308 to 0.316) and no clear change overall.

[Full table](outputs/tables/g010/week_ahead.md).

### The main model, 2024–2025

The default pipeline needs no API key. It trains on 2012–2021, is tuned on 2022–2023
and is tested on 2024–2025, when 18% of cell-days had fire. It powers the dashboard
and the map above.

| Test 2024–2025 | PR-AUC | ROC-AUC |
|---|---|---|
| **XGBoost** | **0.784** | **0.929** |
| Persistence (hotspots in the cell in the last 7 days) | 0.649 | 0.877 |
| Climatology (historical rate for that cell and month) | 0.535 | 0.844 |

PR-AUC depends on how common fire is, so 0.784 here and 0.692 in 2026 are not
directly comparable. It shows the same pattern: 82% of continuing fires get an alert,
and 6% of new ones. A model trained only on new fires did no better
([table](outputs/tables/new_fires.md)).

## Run it

You need [uv](https://docs.astral.sh/uv/). On an Apple Silicon Mac, XGBoost also
needs `brew install libomp`.

```bash
git clone https://github.com/Maxbm19/wildfire-prediction.git
cd wildfire-prediction
uv sync
uv run snakemake -c1          # download the data, build the dataset, train, evaluate
uv run python src/app.py      # local dashboard at http://127.0.0.1:8050
uv run pytest                 # tests that need the data are skipped if it is missing
```

The 2026 results also need a free
[FIRMS key](https://firms.modaps.eosdis.nasa.gov/api/map_key/) in `.env` (copy
`.env.example`):

```bash
uv run snakemake -c1 season_2026
WF_RES=010 uv run snakemake -c1 week_ahead    # 11 km cells, after season_2026
```

The first run downloads about 320 MB of hotspots plus the weather data and takes
15–20 minutes. It runs on a laptop with 8 GB of RAM.

## How it works

```
NASA FIRMS (hotspots) ──┐
NASA POWER (weather) ───┼─► one row per cell and day ─► XGBoost ─► metrics, maps, dashboard
Department boundary ────┘
```

- **Target:** at least one VIIRS hotspot in the cell the next day.
- **Features:** 36, all known by the end of the current day. They cover weather,
  accumulated rain, days without rain, soil moisture, recent hotspots in the cell
  and its neighbours, season and location.
- **Split by time, never at random.** A random split would put neighbouring days
  of the same fire in both train and test.
- **Two simple baselines.** If the model cannot beat "it burned last week", it adds
  nothing.

| Where | What |
|---|---|
| [src/config.py](src/config.py) | Area, years, features and split |
| [src/build_dataset.py](src/build_dataset.py) | Builds the cell × day table |
| [src/train.py](src/train.py) | Model, baselines, metrics and figures |
| [src/recent_years.py](src/recent_years.py) | Train on recent years, test on 2026, with and without the extra features |
| [src/week_ahead.py](src/week_ahead.py) | The 11 km experiment: tomorrow, next 7 days and days 8 to 14 |
| [src/fire_types.py](src/fire_types.py) | How new and continuing fires behave |
| [src/fuel.py](src/fuel.py) | Fuel dryness, vegetation, land use, roads and population |
| [src/satellite.py](src/satellite.py) | Finds the days when the satellite was not working |
| [src/new_fires.py](src/new_fires.py) | The new-fire analysis of the main model |
| [src/app.py](src/app.py) | Dashboard, with the reasons behind each prediction |
| [docs/technical-notes.md](docs/technical-notes.md) | Finer grids, live predictions, data checks and drift |

Most code comments and the dashboard are in Spanish.

## Limitations

- **A hotspot is not always a wildfire.** It can be a planned agricultural burn
  (*chaqueo*), and clouds or thick smoke can hide a real fire.
- **The main model's cells are large.** They can rank regions, not locate a fire. The
  11 km cells are better at that, but their weather still comes from a 55 km grid.
- **The scores use observed weather**, not forecasts, so live performance should be
  somewhat lower.
- **"New" and "continuing" describe the cell, not the flames.** A new fire may have
  spread from the cell next door, and a continuing one may be a different fire in the
  same cell.
- **The satellite is not always working.** Days without data look like days without
  fire. The 2026 results and the new-fire analysis leave out the outages they can
  detect, but the 2024–2025 table above does not.
- **Suomi NPP, the satellite used here, stopped sending data on 2 November 2026.**
  The 2026 test ends there, and live predictions stop with an error until the project
  moves to another satellite.

## Related work

- [Orion-AI-Lab/wildfire_forecasting](https://github.com/Orion-AI-Lab/wildfire_forecasting):
  daily fire danger in Greece with random forests and deep learning, with a paper.
- [Orion-AI-Lab/mesogeos](https://github.com/Orion-AI-Lab/mesogeos): a 1 km daily
  dataset for the Mediterranean.
- [ECMWFCode4Earth/wildfire-forecasting](https://github.com/ECMWFCode4Earth/wildfire-forecasting):
  deep learning forecasts of a fire danger index.
- [Micuna](https://github.com/Maxbm19/micunaSowProject): the NASA Space Apps 2024
  project this one grew out of.

## Data and licence

The code is under the [MIT licence](LICENSE). The data is downloaded from its
sources and keeps their terms: [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov/),
[NASA POWER](https://power.larc.nasa.gov/),
[geoBoundaries](https://www.geoboundaries.org/),
[ESA WorldCover](https://esa-worldcover.org/) (CC BY 4.0) and
[Open-Meteo](https://open-meteo.com/) (live mode only, free for non-commercial use).
The 2026 experiment adds MODIS MOD13A1 vegetation from the
[Planetary Computer](https://planetarycomputer.microsoft.com/dataset/modis-13A1-061),
[GRIP4](https://www.globio.info/download-grip-dataset) roads and
[WorldPop](https://www.worldpop.org/) population (CC BY 4.0).

Found a mistake or have an idea? Open an issue. Pull requests are welcome.
