"""
Tests sinteticos de las piezas delicadas de build_dataset.py y del
empalme Open-Meteo -> POWER. No necesitan datos.

    uv run pytest tests/test_features.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C  # noqa: E402
from build_dataset import dias_desde, en_fuente_fija, suma_vecinos, target  # noqa: E402
from fuentes_vivo import empalmar  # noqa: E402

IDX = pd.date_range("2024-01-01", periods=4)


def grilla(valor_en=None):
    w = pd.DataFrame(0.0, index=IDX, columns=range(9))   # 3x3, ids fila a fila
    for (d, c, v) in valor_en or []:
        w.loc[IDX[d], c] = v
    return w


def test_vecinas_no_cuenta_la_propia_celda():
    v = suma_vecinos(grilla([(0, 4, 2)]), 3, 3)
    assert v.loc[IDX[0], 4] == 0
    assert all(v.loc[IDX[0], c] == 2 for c in [0, 1, 2, 3, 5, 6, 7, 8])


def test_vecinas_en_esquina():
    v = suma_vecinos(grilla([(1, 0, 1)]), 3, 3).loc[IDX[1]]
    assert set(v[v > 0].index) == {1, 3, 4}


def test_dias_desde_con_tope():
    d = dias_desde(grilla([(0, 4, 2)]) > 0, tope=365)
    assert list(d[4]) == [0, 1, 2, 3]
    assert list(d[0]) == [365] * 4


def test_target_mira_solo_el_futuro():
    w = grilla([(0, 4, 2), (2, 4, 1)])
    y1 = target(w, 1)
    assert y1.loc[IDX[0], 4] == 0 and y1.loc[IDX[1], 4] == 1
    assert np.isnan(y1.loc[IDX[3], 4])
    y2 = target(w, 2)
    assert y2.loc[IDX[0], 4] == 1 and np.isnan(y2.loc[IDX[2], 4])


def test_asignacion_a_celda_merra2():
    cel = lambda lon: np.round(lon / 0.625) * 0.625     # grilla base, sin importar WF_RES
    assert cel(-64.68) == -64.375 and cel(-64.70) == -65.0 and cel(-57.45) == -57.5


def test_fuente_fija_enmascara_solo_cerca():
    fijas = pd.DataFrame({"latitude": [-17.0], "longitude": [-63.0]})
    f = pd.DataFrame({"latitude": [-17.0, -17.004, -17.05], "longitude": [-63.0, -63.003, -63.0]})
    assert list(en_fuente_fija(f, fijas)) == [True, True, False]


def test_empalme_recupera_escala_y_llena_solo_huecos():
    rng = np.random.default_rng(0)
    fechas = pd.date_range("2026-01-01", periods=90)
    x = pd.DataFrame(rng.uniform(0.1, 0.4, (90, 2)), index=fechas, columns=[0, 1])
    y = 0.05 + 2.0 * x                       # POWER = otra escala del mismo dato
    y.iloc[-3:] = np.nan                     # los 3 dias que POWER no publico
    out, llenado, diag = empalmar(y, x, "GWETTOP")
    esperado = (0.05 + 2.0 * x.iloc[-3:]).clip(0, 1)
    np.testing.assert_allclose(out.iloc[-3:], esperado, atol=1e-9)
    assert llenado.iloc[-3:].all().all() and not llenado.iloc[:-3].any().any()
    assert diag["dias_llenados"] == 3 and diag["r2_mediana"] > 0.999


def test_empalme_lluvia_sin_intercepto():
    fechas = pd.date_range("2026-01-01", periods=60)
    x = pd.DataFrame({0: np.r_[np.zeros(30), np.full(30, 2.0)]}, index=fechas)
    y = 1.5 * x
    y.iloc[-1] = np.nan
    x.iloc[-1] = 0.0                         # dia seco en Open-Meteo
    out, _, _ = empalmar(y, x, "PRECTOTCORR")
    assert out.iloc[-1, 0] == 0.0            # no inventa lluvia


def test_centro_grilla_fina():
    from build_dataset import centro
    # cuadros de 0,25 con bordes en multiplos de 0,25: centros en ...,375 / ...,125
    assert centro(-17.26, 0.25, 0.125) == -17.375
    assert centro(-17.24, 0.25, 0.125) == -17.125
    assert centro(-64.84, 0.25, 0.125) == -64.875
    assert centro(-64.70, 0.625) == -65.0      # la base sigue igual


def test_interpolacion_reproduce_un_campo_lineal():
    """Bilineal es exacta para un campo lineal en lat/lon; fuera del borde
    de POWER usa el valor del borde."""
    from build_dataset import _interpolar_power
    fechas = pd.date_range("2025-01-01", periods=2)
    plats, plons = np.array([-18.0, -17.5, -17.0]), np.array([-63.125, -62.5, -61.875])
    filas = [(la, lo, f, 10 + 2 * la - 3 * lo + k) for k, f in enumerate(fechas)
             for la in plats for lo in plons]
    df = pd.DataFrame(filas, columns=["LAT", "LON", "fecha", "T2M_MAX"])
    celdas = pd.DataFrame({"cell_id": [1, 2, 3], "lat": [-17.375, -17.875, -16.875],
                           "lon": [-62.875, -62.125, -61.0]})
    w = _interpolar_power(df, "T2M_MAX", celdas, fechas)
    esperado = 10 + 2 * celdas["lat"] - 3 * celdas["lon"]
    np.testing.assert_allclose(w.iloc[0, :2], esperado[:2], atol=1e-9)        # dentro
    np.testing.assert_allclose(w.iloc[1, :2], esperado[:2] + 1, atol=1e-9)    # otro dia
    borde = 10 + 2 * -17.0 - 3 * -61.875                                       # celda 3: fuera, acotada
    assert abs(w.iloc[0, 2] - borde) < 1e-9
