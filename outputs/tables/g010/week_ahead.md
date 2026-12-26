Cells of 11 x 11 km. Trained on 2023-2025, tested on 2026-01-01 to 2026-10-18 (754,548 cell-days). PR-AUC, higher is better.

**Tomorrow**

| | all | continuing | nearby | new |
|---|---|---|---|---|
| share of cell-days with fire | 0.91% | 13.05% | 1.51% | 0.19% |
| model: + fuel, land use, roads, people | 0.304 | 0.471 | 0.079 | 0.024 |
| model: weather and past fires | 0.302 | 0.469 | 0.073 | 0.023 |
| model of the 55 x 65 km grid | 0.087 | 0.304 | 0.038 | 0.008 |
| rule: hotspots in the cell in the last 7 days | 0.164 | 0.292 | 0.015 | 0.002 |
| rule: hotspots in the cell and around it | 0.103 | 0.268 | 0.023 | 0.002 |
| rule: usual rate for the cell and month | 0.078 | 0.196 | 0.043 | 0.009 |
| change from the extra features, 95% interval | -0.002 to +0.006 | -0.003 to +0.008 | +0.001 to +0.012 | +0.000 to +0.005 |

**Next 7 days**

| | all | continuing | nearby | new |
|---|---|---|---|---|
| share of cell-days with fire | 4.07% | 38.23% | 9.44% | 1.36% |
| model: + fuel, land use, roads, people | 0.436 | 0.675 | 0.316 | 0.142 |
| model: weather and past fires | 0.434 | 0.675 | 0.308 | 0.141 |
| model of the 55 x 65 km grid | 0.215 | 0.556 | 0.172 | 0.050 |
| rule: hotspots in the cell in the last 7 days | 0.225 | 0.555 | 0.094 | 0.014 |
| rule: hotspots in the cell and around it | 0.219 | 0.573 | 0.133 | 0.014 |
| rule: usual rate for the cell and month | 0.291 | 0.545 | 0.281 | 0.090 |
| change from the extra features, 95% interval | -0.002 to +0.005 | -0.008 to +0.006 | +0.002 to +0.014 | -0.002 to +0.003 |

**Days 8 to 14**

| | all | continuing | nearby | new |
|---|---|---|---|---|
| share of cell-days with fire | 4.34% | 34.59% | 10.96% | 1.63% |
| model: + fuel, land use, roads, people | 0.379 | 0.562 | 0.323 | 0.180 |
| model: weather and past fires | 0.382 | 0.576 | 0.320 | 0.176 |
| model of the 55 x 65 km grid | 0.217 | 0.478 | 0.199 | 0.063 |
| rule: hotspots in the cell in the last 7 days | 0.180 | 0.493 | 0.110 | 0.016 |
| rule: hotspots in the cell and around it | 0.201 | 0.510 | 0.150 | 0.016 |
| rule: usual rate for the cell and month | 0.311 | 0.531 | 0.331 | 0.118 |
| change from the extra features, 95% interval | -0.007 to +0.006 | -0.029 to +0.011 | -0.001 to +0.007 | +0.002 to +0.007 |

Fires found in the 10% of cell-days with the highest risk, new fires only (unlike PR-AUC, this hardly depends on how common fire is):

| | tomorrow | next 7 days | days 8 to 14 |
|---|---|---|---|
| model: + fuel, land use, roads, people | 69% | 64% | 66% |
| model of the 55 x 65 km grid | 44% | 43% | 46% |
| rule: usual rate for the cell and month | 41% | 47% | 51% |

Alerts of the model with all features (threshold chosen on 2025):

| question | cell in the last 7 days | alerts | alerts that were right | fires that got an alert |
|---|---|---|---|---|
| tomorrow | all | 4,491 | 43% | 28% |
| tomorrow | continuing | 4,484 | 43% | 52% |
| tomorrow | nearby | 7 | 29% | 0% |
| tomorrow | new | 0 | 0% | 0% |
| next 7 days | all | 33,890 | 43% | 47% |
| next 7 days | continuing | 19,694 | 49% | 88% |
| next 7 days | nearby | 10,659 | 33% | 38% |
| next 7 days | new | 1,846 | 32% | 8% |
| days 8 to 14 | all | 41,960 | 38% | 49% |
| days 8 to 14 | continuing | 20,263 | 44% | 89% |
| days 8 to 14 | nearby | 15,338 | 33% | 47% |
| days 8 to 14 | new | 3,099 | 34% | 11% |

Next 7 days, one group of extra features at a time, change in PR-AUC (95% interval):

| added | all | continuing | nearby | new |
|---|---|---|---|---|
| dryness and vegetation | -0.002 to +0.002 | -0.003 to +0.004 | +0.000 to +0.006 | -0.003 to +0.000 |
| land use, roads, people | -0.000 to +0.004 | -0.004 to +0.007 | +0.000 to +0.008 | -0.001 to +0.004 |
