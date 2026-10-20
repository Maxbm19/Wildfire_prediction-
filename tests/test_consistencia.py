"""
Prediccion en vivo == entrenamiento.

predict.py arma las features de un solo dia con una ventana de 400 dias;
build_dataset.py las arma para toda la serie. Si las dos rutas no dan
exactamente lo mismo, el modelo veria en vivo algo distinto de lo que
aprendio. Este test corre predict en modo --historico (solo archivos)
para fechas del dataset y compara features y probabilidades.

Necesita el pipeline corrido (`uv run snakemake -c1`).

    uv run pytest tests/test_consistencia.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C  # noqa: E402
import predict  # noqa: E402

# temporada alta, enero (ventana cruza dos archivos anuales) y un anio de train
FECHAS = ["2025-09-10", "2025-01-15", "2019-08-20"]

pytestmark = pytest.mark.skipif(not C.DATASET.exists() or not C.MODEL_PATH.exists(),
                                reason="falta correr el pipeline")


@pytest.fixture(scope="module")
def dataset():
    # solo las fechas que se prueban: con WF_RES=010 el dataset tiene ~17 millones de filas
    return pd.read_parquet(C.DATASET, filters=[("fecha", "in", [pd.Timestamp(f) for f in FECHAS])])


@pytest.mark.parametrize("fecha", FECHAS)
def test_features_y_prob_iguales(dataset, fecha):
    t = pd.Timestamp(fecha)
    vivo, _ = predict.armar_features(t.date(), historico=True)
    ref = dataset[dataset["fecha"] == t]

    bst, _, _ = predict.cargar_modelo()
    feats = bst.feature_names
    a = vivo.set_index("cell_id").sort_index()
    b = ref.set_index("cell_id").sort_index()
    assert list(a.index) == list(b.index)
    pd.testing.assert_frame_equal(a[feats].astype("float64"), b[feats].astype("float64"),
                                  check_exact=False, rtol=1e-6, atol=1e-6)

    p_vivo = bst.predict(xgb.DMatrix(a[feats]))
    p_ref = bst.predict(xgb.DMatrix(b[feats]))
    np.testing.assert_allclose(p_vivo, p_ref, rtol=0, atol=1e-6)


@pytest.mark.skipif(not C.GRID_NATIVA, reason="el modo en vivo (y el empalme) solo corre en la grilla base")
def test_empalme_marca_celdas_dia_y_no_cambia_features(dataset, monkeypatch):
    """Camino en vivo con los ultimos 3 dias sin POWER y un Open-Meteo igual
    a POWER: el empalme los llena exacto, quedan marcados y las features son
    las del entrenamiento."""
    t = pd.Timestamp("2025-09-10")
    focos, power = predict.V.focos_ventana, predict.V.power_ventana
    pw = power(t.date() - pd.Timedelta(days=C.VENTANA_DIAS), t.date(), historico=True)
    huecos = pd.date_range(t - pd.Timedelta(days=2), t)

    def power_con_huecos(*_, **__):
        out = {p: df.copy() for p, df in pw.items()}
        for p, df in out.items():
            df.loc[df["fecha"].isin(huecos), p] = -999
        return out

    key = pd.read_parquet(C.CELLS).set_index(["lat", "lon"])["cell_id"]
    om = None
    for p, df in pw.items():
        w = df.join(key, on=["LAT", "LON"], how="inner")[["cell_id", "fecha", p]]
        om = w if om is None else om.merge(w, on=["cell_id", "fecha"])
    monkeypatch.setattr(predict.V, "map_key", lambda: None)
    monkeypatch.setattr(predict.V, "focos_ventana", lambda *a, **k: focos(*a[:4], historico=True))
    monkeypatch.setattr(predict.V, "power_ventana", power_con_huecos)
    monkeypatch.setattr(predict.V, "open_meteo", lambda celdas: om[om["cell_id"].isin(celdas["cell_id"])])

    vivo, info = predict.armar_features(t.date(), historico=False)
    assert info["clima_dia_t"] == "open-meteo (empalmado)"
    assert info["fechas_empalmadas"] == [str(d.date()) for d in huecos]
    assert vivo["dia_t_empalmado"].all() and (vivo["dias_empalmados"] == 3).all()

    feats = predict.cargar_modelo()[0].feature_names
    a = vivo.set_index("cell_id").sort_index()[feats].astype("float64")
    b = dataset[dataset["fecha"] == t].set_index("cell_id").sort_index()[feats].astype("float64")
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
