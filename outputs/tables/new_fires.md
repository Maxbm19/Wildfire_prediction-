Main model, test 2024-2025, at the alert threshold chosen on valid:

| cell in the last 7 days | cell-days | with fire | PR-AUC | alerts that were right | fires detected |
|---|---|---|---|---|---|
| all | 93,852 | 18.8% | 0.798 | 68% | 75% |
| had hotspots | 37,229 | 42.6% | 0.839 | 68% | 82% |
| no hotspots (new fires) | 53,563 | 2.8% | 0.183 | 38% | 6% |

New fires only, each model with its own threshold chosen on the new-fire rows of valid:

| score | PR-AUC | ROC-AUC | fires in the top 10% | alerts that were right | fires detected |
|---|---|---|---|---|---|
| specialist model | 0.182 | 0.857 | 54% | 20% | 39% |
| main model | 0.183 | 0.857 | 54% | 20% | 38% |
| neighbours, last 7 days | 0.051 | 0.702 | 19% | 6% | 34% |
| climatology (cell and month) | 0.102 | 0.797 | 38% | 10% | 42% |

Specialist minus main model, PR-AUC: -0.001 (95% interval -0.010 to +0.006, bootstrap over weeks).
