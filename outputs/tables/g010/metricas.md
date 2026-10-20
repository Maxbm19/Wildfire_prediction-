| conjunto | modelo | PR-AUC | ROC-AUC | recall@top10% (máx) | Brier | tasa base |
|---|---|---|---|---|---|---|
| valid 2022-23 | xgboost | 0.461 | 0.945 | 0.791 (1.000) | 0.0183 | 2.6% |
| valid 2022-23 | persistencia 7d | 0.283 | 0.828 | 0.710 (1.000) | — | 2.6% |
| valid 2022-23 | climatologia celda-mes | 0.145 | 0.842 | 0.484 (1.000) | 0.0238 | 2.6% |
| test 2024-25 | xgboost | 0.562 | 0.953 | 0.828 (1.000) | 0.0148 | 2.4% |
| test 2024-25 | persistencia 7d | 0.375 | 0.846 | 0.737 (1.000) | — | 2.4% |
| test 2024-25 | climatologia celda-mes | 0.098 | 0.775 | 0.414 (1.000) | 0.0226 | 2.4% |
| test 2024 | xgboost | 0.628 | 0.953 | 0.814 (1.000) | 0.0190 | 3.4% |
| test 2024 | persistencia 7d | 0.434 | 0.862 | 0.767 (1.000) | — | 3.4% |
| test 2024 | climatologia celda-mes | 0.108 | 0.744 | 0.361 (1.000) | 0.0318 | 3.4% |
| test 2025 | xgboost | 0.379 | 0.948 | 0.830 (1.000) | 0.0106 | 1.4% |
| test 2025 | persistencia 7d | 0.206 | 0.801 | 0.643 (1.000) | — | 1.4% |
| test 2025 | climatologia celda-mes | 0.098 | 0.853 | 0.543 (1.000) | 0.0133 | 1.4% |

Punto de operación en test (umbral que maximiza F1 en valid): umbral 0.2281, precision 0.5134, recall 0.553
