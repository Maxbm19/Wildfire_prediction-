| pregunta | modelo | PR-AUC | ROC-AUC | recall@top10% (máx) | Brier |
|---|---|---|---|---|---|
| foco en el cuadro de ~27 km | modelo fino | 0.667 | 0.936 | 0.671 (1.000) | 0.0433 |
| foco en el cuadro de ~27 km | modelo base repartido | 0.496 | 0.905 | 0.564 (1.000) | 0.0989 |
| foco en el cuadro de ~27 km | persistencia 7d (cuadro) | 0.508 | 0.867 | 0.592 (1.000) | — |
| foco en la celda de 55 × 65 km | modelo base | 0.784 | 0.929 | 0.471 (0.548) | 0.0756 |
| foco en la celda de 55 × 65 km | modelo fino juntado | 0.766 | 0.923 | 0.460 (0.548) | 0.0807 |

Modelo base repartido: cada cuadro fino recibe el riesgo de la celda de 55 × 65 km que contiene su centro. Modelo fino juntado: 1 − ∏(1 − p) de los cuadros finos de cada celda (asigna cada cuadro por su centro; en los bordes de celda es aproximado).
