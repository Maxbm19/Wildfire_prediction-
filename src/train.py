"""
train.py
=====================================================================
Entrena el modelo base (XGBoost, como Micuna) y lo compara contra dos
baselines simples. Split temporal, nunca aleatorio:
    train 2012-2021 | valid 2022-2023 (early stopping y umbral)
    test  2024-2025 (2024 fue record: ~880 mil focos VIIRS en Bolivia,
                     2,5 veces 2023; 2025 fue un anio bajo)

Casi ninguna celda-dia tiene foco, asi que la accuracy no dice nada.
Metricas:
  - PR-AUC (average precision): la principal
  - ROC-AUC y Brier (calibracion de la probabilidad)
  - recall@top10%: fraccion de las celdas-dia con foco que caen en el
    10% de celdas-dia de mayor riesgo (piensa en priorizar patrullaje)

Baselines:
  - persistencia: riesgo = focos de la celda en los ultimos 7 dias
  - climatologia: tasa historica de foco de la celda en ese mes (train)

Salidas: models/xgb_fuego.json, outputs/tables/metricas.{json,md},
outputs/figures/{curva_pr,importancia_shap,mapa_riesgo}.png

Con datasets grandes (la grilla de 0.1 grados: ~17 millones de filas) el
train no entra en memoria como DataFrame: train y valid van a QuantileDMatrix
leyendo el parquet anio por anio, y valid/test se predicen tambien por anio.
Ademas el train usa todos los positivos y una fraccion FRAC_NEGATIVOS de los
negativos, con peso 1/FRAC_NEGATIVOS (la perdida es la misma en esperanza y
la probabilidad sigue calibrada); valid y test van completos. Las grillas
chicas siguen el camino de siempre.

    uv run python src/train.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import xgboost as xgb
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_curve, roc_auc_score)

import config as C
from build_dataset import poligono_scz
from mapas import dibujar_riesgo

NO_FEATURES = {"fecha", "cell_id", "y", "focos_futuro"}
# mas filas que esto -> el dataset se lee por anios (QuantileDMatrix)
FILAS_EN_MEMORIA = 5_000_000
FRAC_NEGATIVOS = 0.25   # en ese camino, negativos del train que se usan (con peso 1/frac)
# columnas que se guardan de valid/test en ese camino (metricas, baselines, mapa)
LIGERAS = ["fecha", "cell_id", "mes", "y", "focos_7d", "focos_futuro", "lat", "lon"]

PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "eta": 0.05,
    "max_depth": 6,
    "min_child_weight": 10,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "seed": 42,
    # sin scale_pos_weight (Micuna usaba 6): asi la salida sigue siendo una
    # probabilidad calibrada; PR-AUC no cambia con reponderar.
}


def leer(anios, columnas=None):
    """Filas del dataset de esos anios (contiguos), sin cargar el resto."""
    rango = [("fecha", ">=", pd.Timestamp(f"{min(anios)}-01-01")),
             ("fecha", "<", pd.Timestamp(f"{max(anios) + 1}-01-01"))]
    return pd.read_parquet(C.DATASET, columns=columnas, filters=rango)


class PorAnios(xgb.DataIter):
    """Entrega el dataset de a un anio, para armar un QuantileDMatrix sin
    tener todo el train en memoria. Con frac_negativos < 1 submuestrea los
    negativos (semilla fija por anio: XGBoost recorre el iterador mas de una
    vez y cada pasada tiene que ver las mismas filas)."""

    def __init__(self, anios, feats, frac_negativos=1.0):
        self.anios, self.feats, self.frac, self.k = list(anios), feats, frac_negativos, 0
        super().__init__()

    def next(self, entrada):
        if self.k == len(self.anios):
            return False
        anio = self.anios[self.k]
        d = leer([anio], self.feats + ["y"])
        peso = None
        if self.frac < 1:
            sorteo = np.random.default_rng(PARAMS["seed"] + anio).random(len(d))
            d = d[(d["y"] == 1).to_numpy() | (sorteo < self.frac)]
            peso = np.where(d["y"] == 1, 1.0, 1.0 / self.frac)
        entrada(data=d[self.feats], label=d["y"], weight=peso)
        self.k += 1
        return True

    def reset(self):
        self.k = 0


def predecir_por_anios(bst, anios, feats, muestra=0):
    """Prediccion anio por anio: columnas LIGERAS, la probabilidad y (si
    muestra > 0) una muestra de las features para SHAP."""
    partes, ps, xs = [], [], []
    for y in anios:
        d = leer([y], list(dict.fromkeys(LIGERAS + feats)))
        ps.append(bst.predict(xgb.DMatrix(d[feats])))
        if muestra:
            xs.append(d[feats].sample(min(len(d), -(-muestra // len(anios))), random_state=42))
        partes.append(d[LIGERAS])
        del d
    return pd.concat(partes, ignore_index=True), np.concatenate(ps), (pd.concat(xs) if xs else None)


def metricas(y, s, prob=True):
    y, s = np.asarray(y), np.nan_to_num(np.asarray(s, dtype="float64"))
    k = int(np.ceil(0.10 * len(s)))
    top = np.argsort(-s, kind="stable")[:k]
    m = {
        "pr_auc": average_precision_score(y, s),
        "roc_auc": roc_auc_score(y, s),
        "recall_top10": y[top].sum() / max(y.sum(), 1),
        # techo: si hay mas positivos que el 10% de filas, ni un modelo
        # perfecto puede meterlos todos en el top 10%
        "recall_top10_max": min(1.0, k / max(y.sum(), 1)),
        "tasa_base": y.mean(),
    }
    if prob:
        m["brier"] = brier_score_loss(y, np.clip(s, 0, 1))
    return {k: round(float(v), 4) for k, v in m.items()}


def umbral_f1(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0)[:-1]
    i = int(np.argmax(f1))
    return float(thr[i])


def precision_recall_en(y, p, thr):
    pred = p >= thr
    tp = int((pred & (y == 1)).sum())
    return {"umbral": round(float(thr), 4),
            "precision": round(float(tp / max(int(pred.sum()), 1)), 4),
            "recall": round(float(tp / max(int(y.sum()), 1)), 4)}


def tabla_md(res):
    filas = ["| conjunto | modelo | PR-AUC | ROC-AUC | recall@top10% (máx) | Brier | tasa base |",
             "|---|---|---|---|---|---|---|"]
    for conj, modelos in res.items():
        for nombre, m in modelos.items():
            brier = f"{m['brier']:.4f}" if "brier" in m else "—"
            filas.append(f"| {conj} | {nombre} | {m['pr_auc']:.3f} | {m['roc_auc']:.3f} | "
                         f"{m['recall_top10']:.3f} ({m['recall_top10_max']:.3f}) | {brier} | {m['tasa_base']:.1%} |")
    return "\n".join(filas)


def grafico_pr(y, scores, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    for nombre, s in scores.items():
        prec, rec, _ = precision_recall_curve(y, np.nan_to_num(s))
        ax.plot(rec, prec, label=f"{nombre} (AP={average_precision_score(y, np.nan_to_num(s)):.3f})")
    ax.axhline(y.mean(), color="gray", ls="--", lw=1, label=f"azar (tasa base {y.mean():.1%})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Curva PR en test (2024-2025)", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def grafico_shap(bst, X, path, n=50_000, top=20):
    Xs = X.sample(min(n, len(X)), random_state=42)
    contrib = bst.predict(xgb.DMatrix(Xs), pred_contribs=True)[:, :-1]  # ultima col = sesgo
    imp = pd.Series(np.abs(contrib).mean(axis=0), index=X.columns).sort_values().tail(top)
    fig, ax = plt.subplots(figsize=(7, 6))
    imp.plot.barh(ax=ax, color="#c0392b")
    ax.set(xlabel="media |SHAP| (log-odds)", title="Importancia de features (test)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return imp.sort_values(ascending=False).astype(float).round(4).to_dict()


def grafico_mapa(test, p, fecha, path, umbral):
    """Riesgo predicho para `fecha` + 1 dia vs focos observados ese dia."""
    dia = test.assign(prob=p).loc[lambda d: d["fecha"] == fecha]
    focos = pd.read_parquet(C.FIRES_GRID, columns=["latitude", "longitude", "fecha", "en_scz"])
    obs = focos[focos["en_scz"] & (focos["fecha"] == fecha + pd.Timedelta(days=C.HORIZON_DIAS))]
    dia_obj = (fecha + pd.Timedelta(days=C.HORIZON_DIAS)).date()
    dibujar_riesgo(dia, poligono_scz(), path, obs=obs, umbral=umbral,
                   titulo=f"Riesgo predicho para {dia_obj} (con datos hasta {fecha.date()})")


def main():
    grande = pq.ParquetFile(C.DATASET).metadata.num_rows > FILAS_EN_MEMORIA
    if not grande:
        df = pd.read_parquet(C.DATASET)
        feats = [c for c in df.columns if c not in NO_FEATURES]
        anio = df["fecha"].dt.year
        train, valid, test = (df[anio.isin(ys)] for ys in (C.TRAIN_YEARS, C.VALID_YEARS, C.TEST_YEARS))
        dtr = xgb.DMatrix(train[feats], label=train["y"])
        dva = xgb.DMatrix(valid[feats], label=valid["y"])
    else:
        feats = [c for c in pq.read_schema(C.DATASET).names if c not in NO_FEATURES]
        train = leer(C.TRAIN_YEARS, ["cell_id", "mes", "y"])   # para la climatologia
        dtr = xgb.QuantileDMatrix(PorAnios(C.TRAIN_YEARS, feats, FRAC_NEGATIVOS))
        dva = xgb.QuantileDMatrix(PorAnios(C.VALID_YEARS, feats), ref=dtr)
    print(f"train {dtr.num_row():,} | valid {dva.num_row():,} filas; {len(feats)} features")

    # --- XGBoost ---
    entrenado = xgb.train(PARAMS, dtr, num_boost_round=3000, evals=[(dva, "valid")],
                          early_stopping_rounds=100, verbose_eval=200)
    mejor = entrenado.best_iteration
    # se guarda recortado a la mejor iteracion: asi predict.py usa todos los
    # arboles del archivo sin depender de iteration_range
    bst = entrenado[: mejor + 1]
    bst.save_model(C.MODEL_PATH)
    del dtr, dva, entrenado
    if grande:
        valid, p_va, _ = predecir_por_anios(bst, C.VALID_YEARS, feats)
        test, p_te, x_shap = predecir_por_anios(bst, C.TEST_YEARS, feats, muestra=50_000)
    else:
        pred = lambda d: bst.predict(xgb.DMatrix(d[feats]))
        p_va, p_te = pred(valid), pred(test)
        x_shap = test[feats]

    # --- baselines ---
    clim = train.groupby(["cell_id", "mes"])["y"].mean().rename("clim")
    clim_de = lambda d: d.join(clim, on=["cell_id", "mes"])["clim"].fillna(train["y"].mean()).to_numpy()
    persist = lambda d: d["focos_7d"].fillna(0).to_numpy()

    res = {}
    for nombre_conj, d, p in (("valid 2022-23", valid, p_va), ("test 2024-25", test, p_te)):
        res[nombre_conj] = {
            "xgboost": metricas(d["y"], p),
            "persistencia 7d": metricas(d["y"], persist(d), prob=False),
            "climatologia celda-mes": metricas(d["y"], clim_de(d)),
        }
    for y_ in C.TEST_YEARS:
        m = (test["fecha"].dt.year == y_).to_numpy()
        res[f"test {y_}"] = {
            "xgboost": metricas(test["y"][m], p_te[m]),
            "persistencia 7d": metricas(test["y"][m], persist(test)[m], prob=False),
            "climatologia celda-mes": metricas(test["y"][m], clim_de(test)[m]),
        }

    thr = umbral_f1(valid["y"].to_numpy(), p_va)
    op = precision_recall_en(test["y"].to_numpy(), p_te, thr)

    # --- figuras ---
    grafico_pr(test["y"].to_numpy(), {"xgboost": p_te, "persistencia 7d": persist(test),
                                      "climatologia celda-mes": clim_de(test)}, C.OUT_FIG / "curva_pr.png")
    importancia = grafico_shap(bst, x_shap, C.OUT_FIG / "importancia_shap.png")
    pico = test.groupby("fecha")["focos_futuro"].sum().idxmax()
    grafico_mapa(test, p_te, pico, C.OUT_FIG / "mapa_riesgo.png", umbral=thr)

    salida = {
        "horizonte_dias": C.HORIZON_DIAS,
        "fuente_focos": C.FIRMS_SOURCE,
        "split": {"train": C.TRAIN_YEARS, "valid": C.VALID_YEARS, "test": C.TEST_YEARS},
        "mejor_iteracion": int(mejor),
        "umbral_alerta": round(float(thr), 4),   # lo usa predict.py
        "metricas": res,
        "punto_operacion_test (umbral F1 elegido en valid)": op,
        "importancia_shap_top20": importancia,
        "features": feats,
        "fecha_mapa": str(pico.date()),
    }
    C.METRICS_JSON.write_text(json.dumps(salida, indent=2, ensure_ascii=False))
    (C.OUT_TAB / "metricas.md").write_text(
        tabla_md(res) + f"\n\nPunto de operación en test (umbral que maximiza F1 en valid): "
        f"umbral {op['umbral']}, precision {op['precision']}, recall {op['recall']}\n")
    print(tabla_md(res))
    print("punto de operacion en test:", op)


if __name__ == "__main__":
    main()
