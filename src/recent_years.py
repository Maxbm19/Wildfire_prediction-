"""
recent_years.py
=====================================================================
Train on recent years, test on 2026.

Two questions, answered on the same 2026 rows:
  1. Is it better to learn from 2023-2025 only, or from 2019-2025?
  2. Do fuel, land use, roads and people (fuel.py) help, and where: in fires
     that continue or in new ones?

2026 is never used to decide anything. For each training window, the number
of trees and the alert threshold are chosen by training without 2025 and
validating on it; then the model is trained again with 2025 included. Every
model is the average of N_SEEDS seeds. Intervals come from a bootstrap over
whole weeks. Days when the satellite was blind are removed (satellite.py).

Output: outputs/tables/recent_years.{json,md}, outputs/figures/recent_years.png,
data/processed/predictions_2026.parquet, models/recent/

    uv run python src/recent_years.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

import config as C
import satellite as S
from fuel import CONTEXT
from new_fires import at_threshold, bootstrap_diff
from train import NO_FEATURES, PARAMS, metricas, umbral_f1

VALID = 2025
WINDOWS = [2024, 2023, 2021, C.HISTORY_FROM]      # first training year; all end in 2025
CHOSEN = C.RECENT_YEARS[0]
GROUPS = {"weather and past fires": (), "+ dryness of the fuel": ("dry_",), "+ vegetation": ("veg_",),
          "+ land use, roads, people": ("uso_", "hum_"), "+ all of them": ("dry_", "veg_", "uso_", "hum_")}
BASE, ALL = list(GROUPS)[0], list(GROUPS)[-1]
N_SEEDS = 5
PRED_2026 = C.DATA_PROC / "predictions_2026.parquet"
RECENT_MODELS = C.MODELS / "recent"


def load():
    df = pd.concat([pd.read_parquet(C.DATASET), pd.read_parquet(C.DATASET_2026)], ignore_index=True)
    df = df[df["fecha"].dt.year >= C.HISTORY_FROM]
    base = [c for c in df.columns if c not in NO_FEATURES]
    ctx = pd.read_parquet(CONTEXT)
    df = df.merge(ctx, on=["fecha", "cell_id"], how="left", validate="1:1")
    lost = S.outages(S.daily_counts())
    df["situation"] = S.situation(df, lost)
    return df[S.target_seen(df, lost)].reset_index(drop=True), base, [c for c in ctx if c not in ("fecha", "cell_id")]


def fit(df, feats, first):
    """(models trained on first..2025, tree counts, alert threshold chosen on 2025)."""
    year = df["fecha"].dt.year
    a, v, full = df[(year >= first) & (year < VALID)], df[year == VALID], df[(year >= first) & (year <= VALID)]
    da, dv, df_ = (xgb.DMatrix(d[feats], label=d["y"]) for d in (a, v, full))
    models, trees, p_valid = [], [], 0
    for seed in range(N_SEEDS):
        params = {**PARAMS, "seed": seed}
        m = xgb.train(params, da, 3000, evals=[(dv, "v")], early_stopping_rounds=100, verbose_eval=False)
        n = m.best_iteration + 1
        p_valid = p_valid + m.predict(dv, iteration_range=(0, n)) / N_SEEDS
        models.append(xgb.train(params, df_, n))
        trees.append(n)
    return models, trees, umbral_f1(v["y"].to_numpy(), p_valid)


def score(test, p, thr=None):
    out = {}
    for name in ("all", "continuing", "new"):
        m = np.ones(len(test), bool) if name == "all" else (test["situation"] == name).to_numpy()
        y = test["y"].to_numpy()[m]
        out[name] = {"rows": int(m.sum()), "fires": int(y.sum()), **metricas(y, p[m], prob=thr is not None)}
        if thr is not None:
            out[name]["alerts"] = at_threshold(y, p[m], thr)
    return out


def difference(test, a, b):
    out = {}
    for name in ("all", "continuing", "new"):
        m = np.ones(len(test), bool) if name == "all" else (test["situation"] == name).to_numpy()
        out[name] = bootstrap_diff(test["fecha"][m], test["y"][m], a[m], b[m])
    return out


def figure(out, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, part in zip(axes, ("all", "continuing", "new")):
        names = [w["label"] for w in out["windows"].values()]
        v = [w["test"][part]["pr_auc"] for w in out["windows"].values()]
        color = ["#c0392b" if int(k) == CHOSEN else "#bdc3c7" for k in out["windows"]]
        ax.bar_label(ax.bar(names, v, color=color), fmt="%.3f", padding=2)
        ax.set(title={"all": "All cell-days", "continuing": "Fires that continue", "new": "New fires"}[part],
               ylim=(0, max(v) * 1.2), ylabel="PR-AUC on 2026" if part == "all" else "")
        ax.tick_params(axis="x", rotation=30)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("How many years to train on? Same test: January to October 2026")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def markdown(out):
    ci = lambda d, k: f"{d[k][0]:+.3f} to {d[k][1]:+.3f}"
    head = ["| {} | all | continuing | new |", "|---|---|---|---|"]
    row = lambda name, t: f"| {name} | " + " | ".join(f"{t[k]['pr_auc']:.3f}" for k in ("all", "continuing", "new")) + " |"
    L = [f"Test: {out['test']['from']} to {out['test']['to']}. PR-AUC, higher is better.", "",
         head[0].format("trained on"), head[1]]
    L += [row(w["label"], w["test"]) for w in out["windows"].values()]
    L += [row(n, t) for n, t in out["baselines"].items()]
    d = out["recent_minus_longest_95ci"]
    L += ["", f"2023-2025 minus {C.HISTORY_FROM}-2025, 95% interval: all {ci(d, 'all')}, continuing {ci(d, 'continuing')}, new {ci(d, 'new')}.",
          "", "Extra features, trained on 2023-2025:", "", head[0].format("features"), head[1]]
    L += [row(n, g["test"]) for n, g in out["features"].items()]
    L += ["", "Change against the first row, 95% interval:", "", head[0].format("features"), head[1]]
    L += [f"| {n} | " + " | ".join(ci(g["minus_base_95ci"], k) for k in ("all", "continuing", "new")) + " |"
          for n, g in out["features"].items() if n != BASE]
    L += ["", f"Alerts of the 2023-2025 model with all features (threshold chosen on 2025: {out['features'][ALL]['threshold']:.2f}):", "",
          "| cell in the last 7 days | cell-days | with fire | alerts that were right | fires detected |", "|---|---|---|---|---|"]
    for k, name in (("all", "all"), ("continuing", "had hotspots"), ("new", "had none")):
        t = out["features"][ALL]["test"][k]
        L.append(f"| {name} | {t['rows']:,} | {t['tasa_base']:.1%} | {(t['alerts']['precision'] or 0):.0%} | {t['alerts']['recall']:.0%} |")
    return "\n".join(L) + "\n"


def main():
    df, base, extra = load()
    test = df[df["fecha"].dt.year == 2026].reset_index(drop=True)
    recent = df[df["fecha"].dt.year.isin(C.RECENT_YEARS)]
    pred, dtest = {}, {}

    def run(feats, first):
        models, trees, thr = fit(df, feats, first)
        p = np.mean([m.predict(xgb.DMatrix(test[feats])) for m in models], axis=0)
        return models, trees, thr, p

    windows = {}
    for first in WINDOWS:
        models, trees, thr, p = run(base, first)
        pred[first] = p
        windows[str(first)] = {"label": f"{first}-{VALID}", "trees": trees, "threshold": thr, "test": score(test, p, thr)}
        print(first, trees, {k: v["pr_auc"] for k, v in windows[str(first)]["test"].items()}, flush=True)

    groups = {}
    for name, prefixes in GROUPS.items():
        feats = base + [c for c in extra if c.startswith(prefixes)] if prefixes else base
        if name == BASE:
            groups[name] = {k: windows[str(CHOSEN)][k] for k in ("trees", "threshold", "test")}
            continue
        models, trees, thr, p = run(feats, CHOSEN)
        groups[name] = {"trees": trees, "threshold": thr, "test": score(test, p, thr),
                        "minus_base_95ci": difference(test, p, pred[CHOSEN])}
        print(name, trees, {k: v["pr_auc"] for k, v in groups[name]["test"].items()}, groups[name]["minus_base_95ci"], flush=True)
        if name == ALL:
            RECENT_MODELS.mkdir(exist_ok=True)
            for i, m in enumerate(models):
                m.save_model(RECENT_MODELS / f"seed{i}.json")
            test.assign(prob=p, alert=p >= thr)[["fecha", "cell_id", "lat", "lon", "situation", "y", "prob", "alert"]] \
                .to_parquet(PRED_2026, index=False)

    clim = recent.groupby(["cell_id", "mes"])["y"].mean().rename("rate")
    baselines = {"rule: hotspots in the last 7 days": test["focos_7d"].to_numpy(),
                 "rule: hotspots nearby in the last 7 days": test["focos_vecinos_7d"].to_numpy(),
                 "rule: usual rate for the cell and month": test.join(clim, on=["cell_id", "mes"])["rate"].to_numpy()}
    out = {"test": {"from": str(test["fecha"].min().date()), "to": str(test["fecha"].max().date()), "rows": len(test),
                    "situations": test["situation"].value_counts().to_dict()},
           "windows": windows,
           "recent_minus_longest_95ci": difference(test, pred[CHOSEN], pred[C.HISTORY_FROM]),
           "baselines": {n: score(test, p) for n, p in baselines.items()}, "features": groups}
    (C.OUT_TAB / "recent_years.json").write_text(json.dumps(out, indent=2))
    (C.OUT_TAB / "recent_years.md").write_text(markdown(out))
    figure(out, C.OUT_FIG / "recent_years.png")
    print(markdown(out))


if __name__ == "__main__":
    main()
