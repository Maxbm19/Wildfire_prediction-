"""
new_fires.py
=====================================================================
How much of the model's skill is anticipating NEW fires, and how much is
noticing that places already burning keep burning?

The test set (2024-2025) is split by what the cell looked like on day t:
  - ongoing: at least one hotspot in the cell in the last 7 days
  - new:     no hotspot in the cell in the last 7 days
Days when the satellite was blind are removed, and a cell that was quiet only
because some of the 7 days were not observed is in neither part (satellite.py).
and the saved model (train.py) is scored on each part.

Then one experiment: a "specialist" with the same parameters, features and
temporal split, but trained and early-stopped only on the "new" rows. On
those rows it is compared with the saved model and with two baselines that
still carry information when the cell itself has been quiet:
  - neighbours: hotspots in the 8 surrounding cells in the last 7 days
  - climatology: historical rate of the cell in that month, computed on the
    "new" rows of train

Alert thresholds are chosen on valid (2022-2023), never on test. The
confidence interval of the difference in PR-AUC comes from a bootstrap over
whole weeks, because neighbouring days are not independent.

Output: outputs/tables/new_fires.{json,md}, outputs/figures/new_fires.png

    uv run python src/new_fires.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score

import config as C
import satellite as S
from train import NO_FEATURES, PARAMS, metricas, umbral_f1

N_BOOT = 300


def at_threshold(y, p, thr):
    y, alert = np.asarray(y) == 1, np.asarray(p) >= thr
    hits = int((alert & y).sum())
    return {"threshold": round(float(thr), 4), "alerts": int(alert.sum()),
            "precision": round(hits / alert.sum(), 4) if alert.any() else None,
            "recall": round(hits / max(int(y.sum()), 1), 4)}


def bootstrap_diff(dates, y, a, b, n=N_BOOT, seed=42):
    """95% interval of PR-AUC(a) - PR-AUC(b), resampling whole weeks."""
    y, a, b = (np.asarray(v) for v in (y, a, b))
    week = pd.factorize(pd.Series(pd.DatetimeIndex(dates)).dt.to_period("W"))[0]
    rows = [np.flatnonzero(week == k) for k in range(week.max() + 1)]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = np.concatenate([rows[k] for k in rng.integers(0, len(rows), len(rows))])
        diffs.append(average_precision_score(y[idx], a[idx]) - average_precision_score(y[idx], b[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def figure(parts, scores, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    names = ["cell had hotspots\nin the last 7 days", "cell had none\n(new fires)"]
    values = [parts["ongoing"]["alerts"]["recall"], parts["new"]["alerts"]["recall"]]
    bars = left.bar(names, values, color=["#7f8c8d", "#c0392b"], width=0.55)
    left.bar_label(bars, [f"{v:.0%}" for v in values], padding=3)
    left.set(ylim=(0, 1), ylabel="cell-days with fire that got an alert", title="Main model at its alert threshold")
    order = sorted(scores, key=lambda k: scores[k]["pr_auc"])
    bars = right.barh(order, [scores[k]["pr_auc"] for k in order],
                      color=["#c0392b" if "model" in k else "#bdc3c7" for k in order])
    right.bar_label(bars, fmt="%.3f", padding=3)
    base = scores[order[0]]["tasa_base"]
    right.axvline(base, color="black", ls="--", lw=1, label=f"chance ({base:.3f})")
    right.set(xlabel="PR-AUC", title="New fires only", xlim=(0, max(s["pr_auc"] for s in scores.values()) * 1.25))
    right.legend(loc="lower right", frameon=False)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Santa Cruz, test 2024-2025")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown(out):
    lines = ["Main model, test 2024-2025, at the alert threshold chosen on valid:", "",
             "| cell in the last 7 days | cell-days | with fire | PR-AUC | alerts that were right | fires detected |",
             "|---|---|---|---|---|---|"]
    for name, label in (("all", "all"), ("ongoing", "had hotspots"), ("new", "no hotspots (new fires)")):
        r, al = out["main_model_by_situation"][name], out["main_model_by_situation"][name]["alerts"]
        lines.append(f"| {label} | {r['rows']:,} | {r['tasa_base']:.1%} | {r['pr_auc']:.3f} | "
                     f"{al['precision']:.0%} | {al['recall']:.0%} |")
    lines += ["", "New fires only, each model with its own threshold chosen on the new-fire rows of valid:", "",
              "| score | PR-AUC | ROC-AUC | fires in the top 10% | alerts that were right | fires detected |",
              "|---|---|---|---|---|---|"]
    for name, r in out["new_fires"].items():
        al = r["alerts"]
        lines.append(f"| {name} | {r['pr_auc']:.3f} | {r['roc_auc']:.3f} | {r['recall_top10']:.0%} | "
                     f"{al['precision']:.0%} | {al['recall']:.0%} |")
    lo, hi = out["specialist_minus_main_pr_auc_95ci"]
    lines += ["", f"Specialist minus main model, PR-AUC: {out['specialist_minus_main_pr_auc']:+.3f} "
                  f"(95% interval {lo:+.3f} to {hi:+.3f}, bootstrap over weeks)."]
    return "\n".join(lines) + "\n"


def main():
    df = pd.read_parquet(C.DATASET)
    lost = S.outages(S.daily_counts())
    df = df[S.target_seen(df, lost)].reset_index(drop=True)
    kind = S.situation(df, lost)
    year = df["fecha"].dt.year
    main_model = xgb.Booster()
    main_model.load_model(C.MODEL_PATH)
    main_thr = json.loads(C.METRICS_JSON.read_text())["umbral_alerta"]
    feats = [c for c in df.columns if c not in NO_FEATURES]

    test = df[year.isin(C.TEST_YEARS)]
    p_test = main_model.predict(xgb.DMatrix(test[main_model.feature_names]))
    kind_test = kind[year.isin(C.TEST_YEARS)]
    new = kind_test == "new"
    situations = {"all": np.ones(len(test), bool), "ongoing": kind_test == "continuing", "new": new}
    parts = {k: {"rows": int(m.sum()), **metricas(test["y"][m], p_test[m]),
                 "alerts": at_threshold(test["y"][m], p_test[m], main_thr)} for k, m in situations.items()}

    # --- specialist: same recipe, only rows with a quiet cell ---
    tr, va = (df[year.isin(ys) & (kind == "new")] for ys in (C.TRAIN_YEARS, C.VALID_YEARS))
    te, p_main = test[new], p_test[new]
    del df
    print(f"new-fire rows: train {len(tr):,} | valid {len(va):,} | test {len(te):,}")
    fitted = xgb.train(PARAMS, xgb.DMatrix(tr[feats], label=tr["y"]), num_boost_round=3000,
                       evals=[(xgb.DMatrix(va[feats], label=va["y"]), "valid")],
                       early_stopping_rounds=100, verbose_eval=False)
    specialist = fitted[: fitted.best_iteration + 1]

    rate = tr.groupby(["cell_id", "mes"])["y"].mean().rename("rate")
    clim = lambda d: d.join(rate, on=["cell_id", "mes"])["rate"].fillna(tr["y"].mean()).to_numpy()
    score = {
        "specialist model": lambda d: specialist.predict(xgb.DMatrix(d[feats])),
        "main model": lambda d: main_model.predict(xgb.DMatrix(d[main_model.feature_names])),
        "neighbours, last 7 days": lambda d: d["focos_vecinos_7d"].fillna(0).to_numpy(),
        "climatology (cell and month)": clim,
    }
    results = {}
    for name, f in score.items():
        s = f(te)
        results[name] = {**metricas(te["y"], s, prob="neighbours" not in name),
                         "alerts": at_threshold(te["y"], s, umbral_f1(va["y"].to_numpy(), f(va)))}

    p_spec = score["specialist model"](te)
    out = {
        "resolution_km": C.GRID_KM,
        "horizon_days": C.HORIZON_DIAS,
        "definition_new": "no hotspots in the cell in the last 7 days, all of them observed",
        "main_model_by_situation": parts,
        "share_of_test_fires_that_are_new": round(float(te["y"].sum() / test["y"].sum()), 4),
        "specialist_best_iteration": int(fitted.best_iteration),
        "new_fires": results,
        "specialist_minus_main_pr_auc": round(results["specialist model"]["pr_auc"]
                                              - results["main model"]["pr_auc"], 4),
        "specialist_minus_main_pr_auc_95ci": bootstrap_diff(te["fecha"], te["y"], p_spec, p_main),
    }
    (C.OUT_TAB / "new_fires.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    text = markdown(out)
    (C.OUT_TAB / "new_fires.md").write_text(text)
    figure(parts, results, C.OUT_FIG / "new_fires.png")
    print(text)


if __name__ == "__main__":
    main()
