"""
Logica de la API de FIRMS sin red: como se parte el rango en tramos de
5 dias y en el borde entre SP (estandar) y NRT (casi tiempo real).

    uv run pytest tests/test_fuentes_vivo.py
"""
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C  # noqa: E402
import fuentes_vivo as V  # noqa: E402

CELDAS = pd.DataFrame({"lat": [-20.5, -13.5], "lon": [-65.0, -57.5]})


@pytest.fixture
def pedidos(monkeypatch):
    llamadas = []

    def tramo(key, fuente, inicio, dias, area, refrescar):
        llamadas.append((fuente, inicio, dias))
        return pd.DataFrame({c: [] for c in V.FIRMS_COLS})

    monkeypatch.setattr(V, "_tramo", tramo)
    return llamadas


def disp(sp_max, nrt_min):
    return {C.FIRMS_API_SP: (date(2012, 1, 20), sp_max), C.FIRMS_API_NRT: (nrt_min, date(2026, 10, 20))}


def test_parte_en_el_borde_sp_nrt(monkeypatch, pedidos):
    monkeypatch.setattr(V, "disponibilidad", lambda key: disp(date(2026, 7, 31), date(2026, 6, 1)))
    V.focos_api("k", date(2026, 7, 27), date(2026, 8, 7), CELDAS)
    assert pedidos == [
        (C.FIRMS_API_SP, date(2026, 7, 27), 5),    # 27-31 jul: termina justo en el borde
        (C.FIRMS_API_NRT, date(2026, 8, 1), 5),    # 1-5 ago
        (C.FIRMS_API_NRT, date(2026, 8, 6), 2),    # 6-7 ago
    ]


def test_corta_tramo_que_cruza_el_borde(monkeypatch, pedidos):
    monkeypatch.setattr(V, "disponibilidad", lambda key: disp(date(2026, 7, 29), date(2026, 6, 1)))
    V.focos_api("k", date(2026, 7, 27), date(2026, 8, 2), CELDAS)
    assert pedidos == [
        (C.FIRMS_API_SP, date(2026, 7, 27), 3),    # 27-29 jul (SP hasta el 29)
        (C.FIRMS_API_NRT, date(2026, 7, 30), 4),   # 30 jul - 2 ago
    ]


def test_avisa_si_hay_hueco_entre_sp_y_nrt(monkeypatch, pedidos):
    monkeypatch.setattr(V, "disponibilidad", lambda key: disp(date(2026, 5, 31), date(2026, 7, 1)))
    with pytest.raises(RuntimeError, match="hueco"):
        V.focos_api("k", date(2026, 5, 30), date(2026, 7, 5), CELDAS)


def test_area_cubre_toda_la_grilla():
    w, s, e, n = map(float, V.area_grilla(CELDAS).split(","))
    medio_lat, medio_lon = C.GRID_DLAT / 2, C.GRID_DLON / 2    # base: (-65.3125, -20.75, -57.1875, -13.25)
    assert (w, s, e, n) == (-65.0 - medio_lon, -20.5 - medio_lat, -57.5 + medio_lon, -13.5 + medio_lat)


def test_tramo_vacio_no_rompe_los_tipos(monkeypatch):
    """Un tramo sin focos (CSV con solo encabezado) no debe dejar lat/lon
    como texto al concatenar con los demas."""
    import io
    vacio = pd.read_csv(io.StringIO(",".join(V.FIRMS_COLS) + "\n"), dtype={"acq_time": str, "confidence": str})
    lleno = pd.DataFrame({"latitude": [-17.5], "longitude": [-62.5], "acq_date": ["2026-08-01"],
                          "acq_time": ["1712"], "confidence": ["n"], "frp": [3.2], "daynight": ["D"]})
    tramos = iter([vacio, lleno])
    monkeypatch.setattr(V, "disponibilidad", lambda key: disp(date(2026, 6, 30), date(2026, 7, 1)))
    monkeypatch.setattr(V, "_tramo", lambda *a, **k: next(tramos))
    f = V.focos_api("k", date(2026, 7, 27), date(2026, 8, 5), CELDAS)
    assert f["latitude"].dtype == "float64" and f["longitude"].dtype == "float64" and len(f) == 1


def test_se_niega_si_el_satelite_dejo_de_transmitir(monkeypatch, pedidos):
    """La API responde "0 focos" aunque el satelite este apagado: hay que
    fallar en vez de predecir como si no hubiera fuego."""
    monkeypatch.setattr(V, "disponibilidad", lambda key: disp(date(2026, 7, 31), date(2026, 6, 1)))   # NRT hasta 20-oct
    V.focos_api("k", date(2026, 10, 18), date(2026, 10, 22), CELDAS)      # atraso normal
    with pytest.raises(RuntimeError, match="no tiene datos desde 2026-10-20"):
        V.focos_api("k", date(2026, 10, 18), date(2026, 10, 23), CELDAS)
