"""
Prueba de humo de la interfaz (src/app.py): que arme el mapa, el detalle
de una zona y el modo sombra con las predicciones de la simulacion
historica, sin levantar el servidor.

    uv run pytest tests/test_app.py
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (C.LIVE_HIST / "predicciones.parquet").exists() or not C.MODEL_PATH.exists(),
    reason="falta el pipeline o una simulacion (predict.py --historico)")


@pytest.fixture(scope="module")
def app():
    import app as A
    return A


def test_mapa_detalle_y_sombra(app):
    dia = app.dias_disponibles("historico")[-1]
    pred = app.prediccion("historico", dia)
    _, umbral, _ = app.modelo()
    sel = int(pred.loc[pred["prob"].idxmax(), "cell_id"])

    fig = app.fig_mapa(pred, umbral, sel, app.focos_dia("historico", dia))
    heat = [t for t in fig.data if t.type == "heatmap"][0]
    assert heat.z.shape == (len(app.LATS), len(app.LONS))

    v = app.vector("historico", dia, sel)
    assert v is not None
    f = app.factores(v)
    assert len(f) and f["efecto"].abs().is_monotonic_decreasing
    assert len(app.lista_factores(f)) == 8          # ejes + 7 factores

    figura, estilo, texto = app._sombra("historico")
    assert estilo.get("display") != "none" and len(figura.data) == 2


def test_textos(app):
    assert app.pct(0.004) == "< 1 %" and app.pct(0.987) == "99 %"
    assert app.fecha_txt("2025-09-11") == "11 sep 2025"
    assert app.num(12854) == "12 854" and app.num(5.62, 1) == "5,6"
