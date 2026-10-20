| conjunto | modelo | PR-AUC | ROC-AUC | recall@top10% (máx) | Brier | tasa base |
|---|---|---|---|---|---|---|
| valid 2022-23 | xgboost | 0.663 | 0.935 | 0.625 (1.000) | 0.0509 | 9.6% |
| valid 2022-23 | persistencia 7d | 0.494 | 0.869 | 0.538 (1.000) | — | 9.6% |
| valid 2022-23 | climatologia celda-mes | 0.385 | 0.858 | 0.416 (1.000) | 0.0714 | 9.6% |
| test 2024-25 | xgboost | 0.667 | 0.936 | 0.671 (1.000) | 0.0433 | 8.1% |
| test 2024-25 | persistencia 7d | 0.508 | 0.867 | 0.592 (1.000) | — | 8.1% |
| test 2024-25 | climatologia celda-mes | 0.305 | 0.823 | 0.388 (1.000) | 0.0652 | 8.1% |
| test 2024 | xgboost | 0.714 | 0.933 | 0.625 (0.942) | 0.0518 | 10.6% |
| test 2024 | persistencia 7d | 0.563 | 0.870 | 0.549 (0.942) | — | 10.6% |
| test 2024 | climatologia celda-mes | 0.323 | 0.802 | 0.322 (0.942) | 0.0846 | 10.6% |
| test 2025 | xgboost | 0.565 | 0.934 | 0.712 (1.000) | 0.0347 | 5.6% |
| test 2025 | persistencia 7d | 0.384 | 0.853 | 0.633 (1.000) | — | 5.6% |
| test 2025 | climatologia celda-mes | 0.307 | 0.869 | 0.510 (1.000) | 0.0456 | 5.6% |

Punto de operación en test (umbral que maximiza F1 en valid): umbral 0.3103, precision 0.5894, recall 0.6278
