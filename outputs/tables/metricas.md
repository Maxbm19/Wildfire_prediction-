| conjunto | modelo | PR-AUC | ROC-AUC | recall@top10% (máx) | Brier | tasa base |
|---|---|---|---|---|---|---|
| valid 2022-23 | xgboost | 0.811 | 0.933 | 0.413 (0.462) | 0.0814 | 21.6% |
| valid 2022-23 | persistencia 7d | 0.677 | 0.885 | 0.358 (0.462) | — | 21.6% |
| valid 2022-23 | climatologia celda-mes | 0.614 | 0.865 | 0.316 (0.462) | 0.1207 | 21.6% |
| test 2024-25 | xgboost | 0.784 | 0.929 | 0.471 (0.548) | 0.0756 | 18.3% |
| test 2024-25 | persistencia 7d | 0.649 | 0.877 | 0.404 (0.548) | — | 18.3% |
| test 2024-25 | climatologia celda-mes | 0.535 | 0.844 | 0.331 (0.548) | 0.1131 | 18.3% |
| test 2024 | xgboost | 0.812 | 0.926 | 0.410 (0.448) | 0.0854 | 22.3% |
| test 2024 | persistencia 7d | 0.687 | 0.874 | 0.354 (0.448) | — | 22.3% |
| test 2024 | climatologia celda-mes | 0.555 | 0.829 | 0.279 (0.448) | 0.1371 | 22.3% |
| test 2025 | xgboost | 0.738 | 0.928 | 0.538 (0.706) | 0.0657 | 14.2% |
| test 2025 | persistencia 7d | 0.579 | 0.874 | 0.467 (0.706) | — | 14.2% |
| test 2025 | climatologia celda-mes | 0.536 | 0.875 | 0.415 (0.706) | 0.0890 | 14.2% |

Punto de operación en test (umbral que maximiza F1 en valid): umbral 0.3459, precision 0.6598, recall 0.7455
