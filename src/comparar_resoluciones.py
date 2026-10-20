"""
comparar_resoluciones.py
=====================================================================
Los cuadros chicos, ¿agregan detalle o solo reparten el mismo riesgo?
Las metricas de cada grilla no se comparan directo (en un cuadro de 27 km
el fuego es mas raro que en uno de 55 x 65 km), asi que se comparan los
dos modelos sobre la MISMA pregunta, en el test (2024-2025):

  1. En la grilla fina (foco manana en el cuadro de ~27 km):
       - modelo fino
       - modelo base "repartido": cada cuadro fino recibe el riesgo de la
         celda grande que contiene su centro
       - persistencia 7 dias del cuadro fino
  2. En la grilla base (foco manana en la celda de 55 x 65 km):
       - modelo base
       - modelo fino "juntado": 1 - prod(1 - p) de los cuadros finos de la celda

Necesita los dos pipelines corridos (sin WF_RES y con WF_RES=025).

    WF_RES=025 uv run python src/comparar_resoluciones.py
"""
import json

import numpy as np
import pandas as pd
import xgboost as xgb

import config as C
from build_dataset import centro
from train import NO_FEATURES, metricas


def predecir(rutas):
    df = pd.read_parquet(rutas["DATASET"])
    df = df[df["fecha"].dt.year.isin(C.TEST_YEARS)].copy()
    bst = xgb.Booster()
    bst.load_model(rutas["MODEL_PATH"])
    df["p"] = bst.predict(xgb.DMatrix(df[bst.feature_names]))
    return df


def tabla(res):
    filas = ["| pregunta | modelo | PR-AUC | ROC-AUC | recall@top10% (máx) | Brier |", "|---|---|---|---|---|---|"]
    for pregunta, modelos in res.items():
        for nombre, m in modelos.items():
            brier = f"{m['brier']:.4f}" if "brier" in m else "—"
            filas.append(f"| {pregunta} | {nombre} | {m['pr_auc']:.3f} | {m['roc_auc']:.3f} | "
                         f"{m['recall_top10']:.3f} ({m['recall_top10_max']:.3f}) | {brier} |")
    return "\n".join(filas)


def main():
    if C.GRID_NATIVA:
        raise SystemExit("Corre con la grilla fina: WF_RES=025 uv run python src/comparar_resoluciones.py")
    rb, rf = C.rutas("base"), C.rutas(C.RES)
    base, fina = predecir(rb), predecir(rf)

    # celda grande que contiene el centro de cada cuadro fino
    cb = pd.read_parquet(rb["CELLS"])[["cell_id", "lat", "lon"]]
    base_dlat, base_dlon = C.RESOLUCIONES["base"]["dlat"], C.RESOLUCIONES["base"]["dlon"]
    cf = pd.read_parquet(rf["CELLS"])[["cell_id", "lat", "lon"]]
    cf["lat_b"], cf["lon_b"] = centro(cf["lat"], base_dlat), centro(cf["lon"], base_dlon)
    mapa = cf.merge(cb.rename(columns={"cell_id": "cell_b", "lat": "lat_b", "lon": "lon_b"}),
                    on=["lat_b", "lon_b"], how="left")[["cell_id", "cell_b"]]
    fina = fina.merge(mapa, on="cell_id", how="left")

    # 1. pregunta fina
    rep = fina.merge(base[["fecha", "cell_id", "p"]].rename(columns={"cell_id": "cell_b", "p": "p_base"}),
                     on=["fecha", "cell_b"], how="left")
    sin_padre = float(rep["p_base"].isna().mean())
    rep["p_base"] = rep["p_base"].fillna(0)
    res = {f"foco en el cuadro de ~27 km": {
        "modelo fino": metricas(rep["y"], rep["p"]),
        "modelo base repartido": metricas(rep["y"], rep["p_base"]),
        "persistencia 7d (cuadro)": metricas(rep["y"], rep["focos_7d"].fillna(0), prob=False),
    }}

    # 2. pregunta gruesa
    junta = (fina.groupby(["fecha", "cell_b"])["p"].apply(lambda p: 1 - np.prod(1 - p.to_numpy()))
                 .rename("p_fino").reset_index().rename(columns={"cell_b": "cell_id"}))
    g = base.merge(junta, on=["fecha", "cell_id"], how="left")
    cubiertas = float(g["p_fino"].notna().mean())
    g["p_fino"] = g["p_fino"].fillna(0)
    res["foco en la celda de 55 × 65 km"] = {
        "modelo base": metricas(g["y"], g["p"]),
        "modelo fino juntado": metricas(g["y"], g["p_fino"]),
    }

    salida = {"test": C.TEST_YEARS, "resolucion_fina": C.RES, "metricas": res,
              "cuadros_finos_sin_celda_base": round(sin_padre, 4),
              "celdas_base_con_cuadros_finos": round(cubiertas, 4)}
    (rf["OUT_TAB"] / "comparacion_resoluciones.json").write_text(json.dumps(salida, indent=2, ensure_ascii=False))
    texto = (tabla(res) + "\n\nModelo base repartido: cada cuadro fino recibe el riesgo de la celda de "
             "55 × 65 km que contiene su centro. Modelo fino juntado: 1 − ∏(1 − p) de los cuadros finos "
             "de cada celda (asigna cada cuadro por su centro; en los bordes de celda es aproximado).\n")
    (rf["OUT_TAB"] / "comparacion_resoluciones.md").write_text(texto)
    print(texto)
    print(f"cuadros finos sin celda base: {sin_padre:.2%}; celdas base con cuadros finos: {cubiertas:.2%}")


if __name__ == "__main__":
    main()
