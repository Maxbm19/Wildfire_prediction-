Main model, test 2024-2025, at the alert threshold chosen on valid:

| cell in the last 7 days | cell-days | with fire | PR-AUC | alerts that were right | fires detected |
|---|---|---|---|---|---|
| all | 96,360 | 18.3% | 0.784 | 66% | 75% |
| had hotspots | 38,344 | 41.3% | 0.825 | 66% | 82% |
| no hotspots (new fires) | 58,016 | 3.0% | 0.199 | 39% | 7% |

New fires only, each model with its own threshold chosen on the new-fire rows of valid:

| score | PR-AUC | ROC-AUC | fires in the top 10% | alerts that were right | fires detected |
|---|---|---|---|---|---|
| specialist model | 0.204 | 0.862 | 54% | 21% | 38% |
| main model | 0.199 | 0.861 | 55% | 21% | 40% |
| neighbours, last 7 days | 0.052 | 0.693 | 18% | 6% | 34% |
| climatology (cell and month) | 0.110 | 0.805 | 39% | 11% | 44% |

Specialist minus main model, PR-AUC: +0.006 (95% interval -0.002 to +0.014, bootstrap over weeks).
