| pregunta | modelo | PR-AUC | ROC-AUC | recall@top10% (máx) | Brier |
|---|---|---|---|---|---|
| foco en el cuadro de ~11 km | modelo fino | 0.562 | 0.953 | 0.828 (1.000) | 0.0148 |
| foco en el cuadro de ~11 km | modelo 27 km repartido | 0.348 | 0.929 | 0.745 (1.000) | 0.0388 |
| foco en el cuadro de ~11 km | modelo base repartido | 0.241 | 0.909 | 0.671 (1.000) | 0.1222 |
| foco en el cuadro de ~11 km | persistencia 7d (cuadro) | 0.375 | 0.846 | 0.737 (1.000) | — |
| foco en el cuadro de ~27 km | modelo 27 km | 0.667 | 0.936 | 0.671 (1.000) | 0.0433 |
| foco en el cuadro de ~27 km | modelo fino juntado | 0.625 | 0.926 | 0.640 (1.000) | 0.0473 |
| foco en la celda de 55 × 65 km | modelo base | 0.784 | 0.929 | 0.471 (0.548) | 0.0756 |
| foco en la celda de 55 × 65 km | modelo 27 km juntado | 0.766 | 0.923 | 0.460 (0.548) | 0.0807 |
| foco en la celda de 55 × 65 km | modelo fino juntado | 0.759 | 0.921 | 0.457 (0.548) | 0.0844 |

Modelo grueso repartido: cada cuadro fino recibe el riesgo de la celda de 55 × 65 km o ~27 km que contiene su centro. Modelo fino juntado: 1 − ∏(1 − p) de los cuadros finos de cada celda (asigna cada cuadro por su centro; en los bordes de celda es aproximado).
