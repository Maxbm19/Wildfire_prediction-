| days since the last hotspot in the cell | chance of fire tomorrow | cell-days |
|---|---|---|
| today | 66.5% | 32,159 |
| 1 | 28.2% | 10,660 |
| 2 | 22.4% | 7,655 |
| 3 | 18.7% | 5,949 |
| 4-6 | 15.3% | 12,693 |
| 7-14 | 8.8% | 16,515 |
| 15-30 | 4.5% | 16,038 |
| 31-90 | 1.8% | 25,641 |
| over 90 | 0.6% | 45,728 |

Of the cell-days with fire, 91% continue and 9% are new. After a new fire, the cell has hotspots again within 7 days 62% of the time.

What moves the prediction (standard deviation of SHAP, log-odds, 2026):

| | continuing | new |
|---|---|---|
| Past fires in the cell | 1.30 | 1.00 |
| Weather | 0.55 | 0.44 |
| Place: land use, roads, people, position | 0.21 | 0.39 |
| Fires nearby | 0.26 | 0.23 |
| Time of year | 0.15 | 0.11 |
| Dryness of the fuel | 0.06 | 0.09 |
| Vegetation (satellite) | 0.03 | 0.03 |
