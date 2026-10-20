"""
Tests sinteticos de las metricas de drift (src/drift.py). No necesitan datos.

    uv run pytest tests/test_drift.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from drift import UMBRAL_ALERTA, UMBRAL_MODERADO, estado, ks, misma_ventana, psi  # noqa: E402

RNG = np.random.default_rng(0)


def test_psi_misma_distribucion_casi_cero():
    ref, x = RNG.normal(0, 1, 50_000), RNG.normal(0, 1, 2_000)
    assert psi(ref, x) < 0.02
    assert estado(psi(ref, x)) == "estable"


def test_psi_distribucion_desplazada_alerta():
    ref, x = RNG.normal(0, 1, 50_000), RNG.normal(1, 1, 2_000)   # media corrida 1 desvio
    assert psi(ref, x) > UMBRAL_ALERTA
    assert estado(psi(ref, x)) == "alerta"


def test_psi_crece_con_el_desplazamiento():
    ref = RNG.normal(0, 1, 50_000)
    v = [psi(ref, RNG.normal(d, 1, 2_000)) for d in (0.0, 0.3, 0.6, 1.0)]
    assert v == sorted(v) and UMBRAL_MODERADO <= v[2]


def test_psi_feature_con_muchos_ceros():
    # como focos_hoy: casi todo 0, los deciles se repiten
    ref, x = RNG.poisson(0.3, 50_000), RNG.poisson(0.3, 2_000)
    assert psi(ref, x) < 0.02
    assert psi(ref, RNG.poisson(3.0, 2_000)) > UMBRAL_ALERTA
    assert psi(np.zeros(1_000), np.zeros(100)) == 0.0          # referencia constante
    assert np.isnan(psi(ref, [np.nan, np.nan]))


def test_ks():
    ref = RNG.normal(0, 1, 5_000)
    assert ks(ref, ref) == 0.0
    assert ks(ref, ref + 100) == 1.0


def test_misma_ventana_cruza_fin_de_anio():
    fechas = pd.Series(pd.date_range("2019-12-01", "2021-01-31"))
    anio = misma_ventana(fechas, pd.Timestamp("2026-12-30"), pd.Timestamp("2027-01-02"), [2019, 2020], margen=1)
    dentro = fechas[anio.notna()].dt.strftime("%Y-%m-%d").tolist()
    assert dentro == ["2019-12-29", "2019-12-30", "2019-12-31", "2020-01-01", "2020-01-02", "2020-01-03",
                      "2020-12-29", "2020-12-30", "2020-12-31"]   # 2021 no esta en los anios pedidos
    assert set(anio[fechas.dt.year == 2020].dropna()) == {2019, 2020}
