Test: 2026-01-01 to 2026-10-31. PR-AUC, higher is better.

| trained on | all | continuing | new |
|---|---|---|---|
| 2024-2025 | 0.689 | 0.746 | 0.164 |
| 2023-2025 | 0.692 | 0.748 | 0.171 |
| 2021-2025 | 0.688 | 0.743 | 0.181 |
| 2019-2025 | 0.690 | 0.745 | 0.182 |
| rule: hotspots in the last 7 days | 0.521 | 0.587 | 0.027 |
| rule: hotspots nearby in the last 7 days | 0.358 | 0.507 | 0.043 |
| rule: usual rate for the cell and month | 0.534 | 0.604 | 0.097 |

2023-2025 minus 2019-2025, 95% interval: all -0.003 to +0.007, continuing -0.003 to +0.009, new -0.017 to -0.004.

Extra features, trained on 2023-2025:

| features | all | continuing | new |
|---|---|---|---|
| weather and past fires | 0.692 | 0.748 | 0.171 |
| + dryness of the fuel | 0.692 | 0.748 | 0.172 |
| + vegetation | 0.692 | 0.748 | 0.171 |
| + land use, roads, people | 0.692 | 0.748 | 0.176 |
| + all of them | 0.693 | 0.748 | 0.175 |

Change against the first row, 95% interval:

| features | all | continuing | new |
|---|---|---|---|
| + dryness of the fuel | -0.001 to +0.001 | -0.001 to +0.001 | -0.003 to +0.003 |
| + vegetation | -0.001 to +0.003 | -0.001 to +0.003 | -0.005 to +0.004 |
| + land use, roads, people | -0.001 to +0.002 | -0.001 to +0.001 | -0.000 to +0.012 |
| + all of them | -0.001 to +0.004 | -0.001 to +0.003 | -0.002 to +0.012 |

Alerts of the 2023-2025 model with all features (threshold chosen on 2025: 0.37):

| cell in the last 7 days | cell-days | with fire | alerts that were right | fires detected |
|---|---|---|---|---|
| all | 38,544 | 13.3% | 64% | 63% |
| had hotspots | 12,552 | 35.0% | 64% | 73% |
| had none | 23,705 | 2.7% | 33% | 2% |
