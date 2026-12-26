"""
Tests for fuel.py. They need no data.

    uv run pytest tests/test_fuel.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fuel import Cells, add_anomaly, as_of, moisture_codes  # noqa: E402


def test_moisture_codes_match_the_published_example():
    # First days of the sample in Van Wagner & Pickett (1985): April, Canada
    temp, rh, wind, rain = np.array([[17, 42, 25, 0], [20, 21, 25, 2.4], [8.5, 40, 17, 0],
                                     [6.5, 25, 6, 0], [13, 34, 24, 0]], float).T[:, :, None]
    codes = moisture_codes(temp, rh, wind, rain, [4] * 5,
                           dmc_len=[6.5, 7.5, 9, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8, 7, 6],
                           dc_len=[-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5, 2.4, 0.4, -1.6, -1.6])[:, :, 0]
    expected = [[87.7, 86.2, 87.0, 88.8, 89.1], [8.5, 10.4, 11.8, 13.2, 15.4], [19.0, 23.6, 26.1, 28.2, 31.5]]
    np.testing.assert_allclose(codes, expected, atol=0.06)


def test_rain_wets_the_fuel():
    dry, wet = (moisture_codes(np.full((3, 1), 35.0), np.full((3, 1), 25.0), np.full((3, 1), 10.0),
                               np.array([[0], [r], [0]], float), [8] * 3)[:, -1, 0] for r in (0, 40))
    assert (wet < dry).all()


def test_a_composite_is_not_used_before_it_is_available():
    veg = pd.DataFrame({"start": pd.to_datetime(["2024-01-01", "2024-01-17"]), "cell_id": 7, "veg_ndvi": [0.2, 0.8]})
    keys = pd.DataFrame({"fecha": pd.to_datetime(["2024-01-20", "2024-01-21", "2024-02-05", "2024-02-06"]), "cell_id": 7})
    got = as_of(keys, veg)["veg_ndvi"].tolist()
    assert np.isnan(got[0]) and got[1:] == [0.2, 0.2, 0.8]


def test_normal_vegetation_ignores_the_test_years():
    veg = pd.DataFrame({"start": pd.to_datetime(["2019-01-01", "2020-01-01", "2024-01-01"]), "cell_id": 1,
                        "veg_ndvi": [0.4, 0.6, 0.1], "veg_nbr": [0.0, 0.0, 0.0]})
    assert np.isclose(add_anomaly(veg)["veg_ndvi_anom"].iloc[2], -0.4)


def test_pixels_go_to_the_cell_that_contains_them():
    c = Cells(pd.DataFrame({"cell_id": [3, 4], "lat": [-17.0, -17.0], "lon": [-62.5, -61.875]}))
    ids = c.ids(np.array([-17.2, -16.8, -17.0, -15.0]), np.array([-62.6, -61.9, -50.0, -62.5]))
    assert ids.tolist() == [3, 4, -1, -1]
