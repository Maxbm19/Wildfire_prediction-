# Next-day fire prediction in Santa Cruz, Bolivia

[![tests](https://github.com/Maxbm19/Wildfire_prediction-/actions/workflows/tests.yml/badge.svg)](https://github.com/Maxbm19/Wildfire_prediction-/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Will a satellite see fire in this area tomorrow? This project answers that for
132 cells (about 55 × 65 km each) covering the department of Santa Cruz, using
14 years of open NASA data and an XGBoost model. It then asks a harder question:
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

## Results

The model is trained on 2012–2021, tuned on 2022–2023 and tested on 2024–2025.
In the test years, 18.3% of cell-days have fire, so a random model would score a
PR-AUC of about 0.18.

| Test 2024–2025 | PR-AUC | ROC-AUC |
|---|---|---|
| **XGBoost** | **0.784** | **0.929** |
| Persistence (hotspots in the cell in the last 7 days) | 0.649 | 0.877 |
| Climatology (historical rate for that cell and month) | 0.535 | 0.844 |

At its alert threshold, 66% of alerts are right and 75% of the cell-days with fire
get an alert.

### New fires are much harder

Those averages hide a split. Here is the same model and threshold, separated by
whether the cell had any hotspot in the previous 7 days:

| Cell in the last 7 days | Cell-days | With fire | PR-AUC | Alerts that were right | Fire days that got an alert |
|---|---|---|---|---|---|
| Had hotspots | 38,344 | 41.3% | 0.825 | 66% | 82% |
| Had none (new fires) | 58,016 | 3.0% | 0.199 | 39% | **7%** |

![Alerts on ongoing and new fires, and PR-AUC on new fires for each model](outputs/figures/new_fires.png)

- **The headline score comes mostly from fire that continues.** Only 10% of the
  fire days in the test period are new, and the model gives an alert for 7% of them.
- **It still knows something about new fires.** Its PR-AUC there is 0.199, against
  0.110 for climatology and 0.030 for chance.
- **Training a model only on new fires did not help.** It scores 0.204, a
  difference of +0.006 with a 95% interval of −0.002 to +0.014.
- **The alert threshold matters more than the model.** With a threshold chosen
  for new fires, the original model catches 40% of them, but only 21% of
  those alerts are right.

Reproduce it with `uv run python src/new_fires.py`. The full table is in
[outputs/tables/new_fires.md](outputs/tables/new_fires.md).

## Run it

You need [uv](https://docs.astral.sh/uv/). On an Apple Silicon Mac, XGBoost also
needs `brew install libomp`.

```bash
git clone https://github.com/Maxbm19/Wildfire_prediction-.git
cd Wildfire_prediction-
uv sync
uv run snakemake -c1          # download the data, build the dataset, train, evaluate
uv run python src/app.py      # local dashboard at http://127.0.0.1:8050
uv run pytest                 # tests that need the data are skipped if it is missing
```

The first run downloads about 320 MB of hotspots plus the weather data and takes
15–20 minutes. It needs no API key and runs on a laptop with 8 GB of RAM.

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
| [src/new_fires.py](src/new_fires.py) | The new-fire analysis |
| [src/app.py](src/app.py) | Dashboard, with the reasons behind each prediction |
| [docs/technical-notes.md](docs/technical-notes.md) | Finer grids, live predictions, data checks and drift |

Most code comments and the dashboard are in Spanish.

## Limitations

- **A hotspot is not always a wildfire.** It can be a planned agricultural burn
  (*chaqueo*), and clouds or thick smoke can hide a real fire.
- **The cells are large.** They can rank regions, not locate a fire. Finer grids
  (27 and 11 km) are covered in the [technical notes](docs/technical-notes.md).
- **The scores use observed weather**, not forecasts, so live performance should be
  somewhat lower.
- **"New" means 7 days without a hotspot in that cell.** The fire may have spread
  from the cell next door.
- **Roads, settlements and vegetation condition are not included.** They may matter
  most for new fires, because people start many of them.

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
[ESA WorldCover](https://esa-worldcover.org/) (CC BY 4.0, 11 km grid only) and
[Open-Meteo](https://open-meteo.com/) (live mode only, free for non-commercial use).

Found a mistake or have an idea? Open an issue. Pull requests are welcome.
