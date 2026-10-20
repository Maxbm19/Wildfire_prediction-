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
    return pd.read_parquet(C.DATASET)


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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
