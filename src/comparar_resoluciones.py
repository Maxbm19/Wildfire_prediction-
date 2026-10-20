"""
comparar_resoluciones.py
=====================================================================
Los cuadros chicos, ¿agregan detalle o solo reparten el mismo riesgo?
Las metricas de cada grilla no se comparan directo (en un cuadro chico el
fuego es mas raro que en uno de 55 x 65 km), asi que se comparan los
modelos sobre la MISMA pregunta, en el test (2024-2025). Con la grilla
fina de WF_RES y cada grilla mas gruesa que ya tenga modelo:

  1. En la grilla fina (foco manana en su cuadro):
       - modelo fino
       - cada modelo grueso "repartido": cada cuadro fino recibe el riesgo
         de la celda gruesa que contiene su centro
       - persistencia 7 dias del cuadro fino
  2. En cada grilla gruesa (foco manana en su celda):
       - su modelo
       - los modelos mas finos "juntados": 1 - prod(1 - p) de los cuadros
         finos de la celda

Necesita los pipelines de las grillas mas gruesas ya corridos (sin WF_RES
y, para la de 0.1 grados, tambien con WF_RES=025).

    WF_RES=025 uv run python src/comparar_resoluciones.py
    WF_RES=010 uv run python src/comparar_resoluciones.py
"""
import json

import numpy as np
import pandas as pd
import xgboost as xgb

import config as C
from build_dataset import centro
from train import metricas

# nombre de cada grilla en las etiquetas (la de WF_RES es el "modelo fino")
NOMBRE = {"base": "base", "025": "27 km", "010": "11 km"}
PREGUNTA = {"base": "foco en la celda de 55 × 65 km", "025": "foco en el cuadro de ~27 km",
            "010": "foco en el cuadro de ~11 km"}


def predecir(rutas):
    rango = [("fecha", ">=", pd.Timestamp(f"{min(C.TEST_YEARS)}-01-01")),
             ("fecha", "<", pd.Timestamp(f"{max(C.TEST_YEARS) + 1}-01-01"))]
    df = pd.read_parquet(rutas["DATASET"], filters=rango)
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


def padre(res_fina, res_gruesa):
    """cell_id fino -> cell_id de la celda gruesa que contiene su centro."""
    g = C.RESOLUCIONES[res_gruesa]
    cg = pd.read_parquet(C.rutas(res_gruesa)["CELLS"])[["cell_id", "lat", "lon"]]
    cf = pd.read_parquet(C.rutas(res_fina)["CELLS"])[["cell_id", "lat", "lon"]]
    cf["lat_g"] = centro(cf["lat"], g["dlat"], g["origen_lat"])
    cf["lon_g"] = centro(cf["lon"], g["dlon"], g["origen_lon"])
    return cf.merge(cg.rename(columns={"cell_id": "cell_g", "lat": "lat_g", "lon": "lon_g"}),
                    on=["lat_g", "lon_g"], how="left").set_index("cell_id")["cell_g"]


def juntar(fina, mapa):
    """Riesgo de al menos un foco en la celda gruesa: 1 - prod(1 - p)."""
    d = fina[["fecha", "cell_id", "p"]].assign(cell_g=fina["cell_id"].map(mapa))
    return (d.groupby(["fecha", "cell_g"])["p"].apply(lambda p: 1 - np.prod(1 - p.to_numpy()))
             .rename("p_fino").reset_index().rename(columns={"cell_g": "cell_id"}))


def main():
    if C.GRID_NATIVA:
        raise SystemExit("Corre con una grilla fina: WF_RES=025 (o 010) uv run python src/comparar_resoluciones.py")
    # grillas mas gruesas que la de WF_RES con modelo entrenado, de la mas gruesa a la mas fina
    gruesas = [r for r, g in sorted(C.RESOLUCIONES.items(), key=lambda kv: -kv[1]["dlat"])
               if g["dlat"] > C.GRID_DLAT and C.rutas(r)["MODEL_PATH"].exists()]
    if "base" not in gruesas:
        raise SystemExit("Falta el modelo base: corre antes `uv run snakemake -c1` sin WF_RES.")
    pred = {r: predecir(C.rutas(r)) for r in gruesas + [C.RES]}
    fina = pred[C.RES]
    etiqueta = lambda r: "modelo fino" if r == C.RES else f"modelo {NOMBRE[r]}"

    # 1. pregunta fina: el modelo fino contra los gruesos repartidos
    res, sin_padre = {}, {}
    rep = fina[["fecha", "cell_id", "y", "p", "focos_7d"]].copy()
    modelos = {etiqueta(C.RES): metricas(rep["y"], rep["p"])}
    for r in reversed(gruesas):
        cg = fina["cell_id"].map(padre(C.RES, r)).rename("cell_g")
        pg = pred[r][["fecha", "cell_id", "p"]].rename(columns={"cell_id": "cell_g", "p": "p_g"})
        p_g = pd.concat([rep[["fecha"]], cg], axis=1).merge(pg, on=["fecha", "cell_g"], how="left")["p_g"]
        sin_padre[r] = float(p_g.isna().mean())
        modelos[f"{etiqueta(r)} repartido"] = metricas(rep["y"], p_g.fillna(0).to_numpy())
    modelos["persistencia 7d (cuadro)"] = metricas(rep["y"], rep["focos_7d"].fillna(0), prob=False)
    res[PREGUNTA[C.RES]] = modelos

    # 2. cada pregunta gruesa: su modelo contra los mas finos juntados
    cubiertas = {}
    for i, r in enumerate(reversed(gruesas)):
        g = pred[r]
        modelos = {etiqueta(r): metricas(g["y"], g["p"])}
        for f in list(reversed(gruesas))[:i][::-1] + [C.RES]:
            j = g.merge(juntar(pred[f], padre(f, r)), on=["fecha", "cell_id"], how="left")
            cubiertas[f"{f}->{r}"] = float(j["p_fino"].notna().mean())
            modelos[f"{etiqueta(f)} juntado"] = metricas(j["y"], j["p_fino"].fillna(0))
        res[PREGUNTA[r]] = modelos

    salida = {"test": C.TEST_YEARS, "resolucion_fina": C.RES, "metricas": res}
    if gruesas == ["base"]:   # mismas claves que antes de sumar la grilla de 0.1 grados
        salida["cuadros_finos_sin_celda_base"] = round(sin_padre["base"], 4)
        salida["celdas_base_con_cuadros_finos"] = round(cubiertas[f"{C.RES}->base"], 4)
    else:
        salida["cuadros_finos_sin_celda_gruesa"] = {r: round(v, 4) for r, v in sin_padre.items()}
        salida["celdas_gruesas_con_cuadros_finos"] = {k: round(v, 4) for k, v in cubiertas.items()}
    (C.OUT_TAB / "comparacion_resoluciones.json").write_text(json.dumps(salida, indent=2, ensure_ascii=False))
    gruesa_txt = " o ".join(("55 × 65 km" if r == "base" else f"~{NOMBRE[r]}") for r in gruesas)
    texto = (tabla(res) + f"\n\nModelo grueso repartido: cada cuadro fino recibe el riesgo de la celda de "
             f"{gruesa_txt} que contiene su centro. Modelo fino juntado: 1 − ∏(1 − p) de los cuadros finos "
             "de cada celda (asigna cada cuadro por su centro; en los bordes de celda es aproximado).\n")
    if gruesas == ["base"]:
        texto = texto.replace("Modelo grueso repartido", "Modelo base repartido")
    (C.OUT_TAB / "comparacion_resoluciones.md").write_text(texto)
    print(texto)
    print("cuadros finos sin celda gruesa:", {r: f"{v:.2%}" for r, v in sin_padre.items()},
          "| celdas gruesas con cuadros finos:", {k: f"{v:.2%}" for k, v in cubiertas.items()})


if __name__ == "__main__":
    main()
