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

    uv run python src/train.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from matplotlib.patches import Rectangle
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_curve, roc_auc_score)

import config as C
from build_dataset import poligono_scz

NO_FEATURES = {"fecha", "cell_id", "y", "focos_futuro"}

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


def grafico_mapa(test, p, fecha, path):
    """Riesgo predicho para `fecha` + 1 dia vs focos observados ese dia."""
    dia = test.assign(p=p).loc[lambda d: d["fecha"] == fecha]
    focos = pd.read_parquet(C.FIRES_SCZ, columns=["latitude", "longitude", "fecha"])
    obs = focos[focos["fecha"] == fecha + pd.Timedelta(days=C.HORIZON_DIAS)]
    poly = poligono_scz()

    fig, ax = plt.subplots(figsize=(7, 7))
    cmap, vmax = plt.get_cmap("YlOrRd"), max(dia["p"].max(), 1e-6)
    for r in dia.itertuples():
        ax.add_patch(Rectangle((r.lon - C.GRID_DLON / 2, r.lat - C.GRID_DLAT / 2), C.GRID_DLON, C.GRID_DLAT,
                               facecolor=cmap(r.p / vmax), edgecolor="white", lw=0.3))
    for g in getattr(poly, "geoms", [poly]):
        ax.plot(*g.exterior.xy, color="black", lw=1)
    ax.scatter(obs["longitude"], obs["latitude"], s=2, c="#2c3e50", alpha=0.5, label=f"focos observados ({len(obs):,})")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax))
    fig.colorbar(sm, ax=ax, shrink=0.7, label="probabilidad de foco")
    dia_obj = (fecha + pd.Timedelta(days=C.HORIZON_DIAS)).date()
    ax.set(title=f"Riesgo predicho para {dia_obj} (con datos hasta {fecha.date()})",
           xlabel="lon", ylabel="lat", aspect="equal")
    ax.autoscale_view()
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    df = pd.read_parquet(C.DATASET)
    feats = [c for c in df.columns if c not in NO_FEATURES]
    anio = df["fecha"].dt.year
    train, valid, test = (df[anio.isin(ys)] for ys in (C.TRAIN_YEARS, C.VALID_YEARS, C.TEST_YEARS))
    print(f"train {len(train):,} | valid {len(valid):,} | test {len(test):,} filas; {len(feats)} features")

    # --- XGBoost ---
    dtr = xgb.DMatrix(train[feats], label=train["y"])
    dva = xgb.DMatrix(valid[feats], label=valid["y"])
    bst = xgb.train(PARAMS, dtr, num_boost_round=3000, evals=[(dva, "valid")],
                    early_stopping_rounds=100, verbose_eval=200)
    bst.save_model(C.MODEL_PATH)
    pred = lambda d: bst.predict(xgb.DMatrix(d[feats]), iteration_range=(0, bst.best_iteration + 1))
    p_va, p_te = pred(valid), pred(test)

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
    importancia = grafico_shap(bst, test[feats], C.OUT_FIG / "importancia_shap.png")
    pico = test.groupby("fecha")["focos_futuro"].sum().idxmax()
    grafico_mapa(test, p_te, pico, C.OUT_FIG / "mapa_riesgo.png")

    salida = {
        "horizonte_dias": C.HORIZON_DIAS,
        "fuente_focos": C.FIRMS_SOURCE,
        "split": {"train": C.TRAIN_YEARS, "valid": C.VALID_YEARS, "test": C.TEST_YEARS},
        "mejor_iteracion": int(bst.best_iteration),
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
