"""
Prueba de humo de la interfaz (src/app.py): que arme el mapa, el detalle
de una zona y el modo sombra con las predicciones de la simulacion
historica, para cada tamano de zona que tenga modelo y simulacion, sin
levantar el servidor.

    uv run pytest tests/test_app.py
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (C.rutas("base")["LIVE_HIST"] / "predicciones.parquet").exists()
    or not C.rutas("base")["MODEL_PATH"].exists(),
    reason="falta el pipeline o una simulacion (predict.py --historico)")


@pytest.fixture(scope="module")
def app():
    import app as A
    return A


def _grillas_con_simulacion(A):
    return [g for g in A.GRILLAS.values() if (g.registro_dir("historico") / "predicciones.parquet").exists()]


def test_mapa_detalle_y_sombra(app):
    grillas = _grillas_con_simulacion(app)
    assert grillas
    for g in grillas:
        dia = app.dias_disponibles(g, "historico")[-1]
        pred = app.prediccion(g, "historico", dia)
        _, umbral, _ = g.modelo()
        sel = int(pred.loc[pred["prob"].idxmax(), "cell_id"])

        fig = app.fig_mapa(g, pred, umbral, sel, app.focos_dia(g, "historico", dia))
        heat = [t for t in fig.data if t.type == "heatmap"][0]
        assert heat.z.shape == (len(g.lats), len(g.lons))

        v = app.vector(g, "historico", dia, sel)
        assert v is not None
        f = app.factores(g, v)
        assert len(f) and f["efecto"].abs().is_monotonic_decreasing
        assert len(app.lista_factores(f)) == 8          # ejes + 7 factores

        figura, estilo, texto = app._sombra(g, "historico")
        assert estilo.get("display") != "none" and len(figura.data) == 2


def test_cada_grilla_usa_sus_rutas(app):
    for res, g in app.GRILLAS.items():
        assert g.registro_dir("historico") == C.rutas(res)["LIVE_HIST"]
        assert g.predicciones_dir("vivo") == C.rutas(res)["DATA_LIVE"] / "predicciones"
        assert len(g.scz) == int(app.pd.read_parquet(C.rutas(res)["CELLS"])["en_scz"].sum())


def test_textos(app):
    assert app.pct(0.004) == "< 1 %" and app.pct(0.987) == "99 %"
    assert app.fecha_txt("2025-09-11") == "11 sep 2025"
    assert app.num(12854) == "12 854" and app.num(5.62, 1) == "5,6"
