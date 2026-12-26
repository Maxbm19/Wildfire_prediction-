"""
week_ahead.py
=====================================================================
11 x 11 km cells, trained on 2023-2025 and tested on 2026. Three questions
with the same information (what is known at the end of day t):

  tomorrow      fire on day t+1
  next 7 days   fire on any of the days t+1 to t+7
  days 8 to 14  fire on any of the 7 days after those

The first two differ in how wide the question is, the last two only in how
far ahead they look. Fire is more common in a week than in a day, and PR-AUC
goes up with that alone, so every score is shown next to simple rules that
answer the same question on the same rows. The model of the 55 x 65 km grid is
one of them: each small cell takes the risk of the large one it is in.

As in recent_years.py, 2026 decides nothing: trees and alert threshold are
chosen by training without 2025 and validating on it, and then the model is
trained again with 2025. The last 14 days of each training period are left
out, because their answers are in the next period.

To fit in 8 GB, training uses every row with fire at any of the three leads and
a quarter of the others with weight 4. Validation and test use every row.

Output: outputs/{tables,figures}/g010/week_ahead.*, data/processed/g010/predictions_2026.parquet

    WF_RES=010 uv run python src/week_ahead.py       # after fine_data.py
"""
import json
import time

import numpy as np
import pandas as pd
import xgboost as xgb

import config as C
from build_dataset import centro, conteos_anchos
from fine_data import BASE, LAST_LEAD, PARTS, TARGETS, future_fire
from new_fires import at_threshold
from train import NO_FEATURES, PARAMS, metricas, umbral_f1

LEADS = {"y_day1": "tomorrow", "y_week1": "next 7 days", "y_week2": "days 8 to 14"}
VALID, TEST = 2025, 2026
SITUATIONS = ("all", "continuing", "nearby", "new")
EXTRA = {"dryness and vegetation": ("dry_", "veg_"), "land use, roads, people": ("uso_", "hum_")}
MODEL, MODEL_ALL = "model: weather and past fires", "model: + fuel, land use, roads, people"
COARSE = "model of the 55 x 65 km grid"
KEEP_QUIET = 0.25
N_SEEDS = 3
FIT = {**PARAMS, "eta": 0.1, "max_bin": 128}
PRED = C.DATA_PROC / "predictions_2026.parquet"
NOT_FEATURES = NO_FEATURES | set(TARGETS) | {"situation"}


def load():
    """(training rows with their weight, validation rows, test rows)."""
    out = {"train": [], "valid": [], "test": []}
    for k, path in enumerate(sorted(PARTS.glob("*.parquet"))):
        d = pd.read_parquet(path)
        year = d["fecha"].dt.year
        d = d[(year == TEST) | (d["fecha"] + pd.Timedelta(days=LAST_LEAD)).dt.year.eq(year)]
        year = d["fecha"].dt.year
        out["valid"].append(d[year == VALID])
        out["test"].append(d[year == TEST])
        past = d[year < TEST]
        fire = past[list(TARGETS)].max(axis=1) > 0
        kept = past[fire | (np.random.default_rng(k).random(len(past)) < KEEP_QUIET)]
        out["train"].append(kept.assign(weight=np.where(fire[kept.index], 1, 1 / KEEP_QUIET).astype("float32")))
    return [pd.concat(v, ignore_index=True) for v in out.values()]


def fit_predict(train, valid, test, feats, target):
    """(prediction for the test rows, number of trees, alert threshold)."""
    w = train["weight"] if "weight" in train else pd.Series(1.0, train.index)
    early = (train["fecha"].dt.year < VALID).to_numpy()
    d_early = xgb.QuantileDMatrix(train.loc[early, feats], train.loc[early, target], weight=w[early], max_bin=FIT["max_bin"])
    d_valid = xgb.QuantileDMatrix(valid[feats], valid[target], ref=d_early, max_bin=FIT["max_bin"])
    m = xgb.train(FIT, d_early, 2000, evals=[(d_valid, "v")], early_stopping_rounds=40, verbose_eval=False)
    trees = m.best_iteration + 1
    thr = umbral_f1(valid[target].to_numpy(), m.predict(d_valid, iteration_range=(0, trees)))
    del d_early, d_valid
    d_full, d_test = xgb.QuantileDMatrix(train[feats], train[target], weight=w, max_bin=FIT["max_bin"]), xgb.DMatrix(test[feats])
    p = np.mean([xgb.train({**FIT, "seed": s}, d_full, trees).predict(d_test) for s in range(N_SEEDS)], axis=0)
    return p, trees, float(thr)


def coarse_predictions(dates, test):
    """The same experiment on the 55 x 65 km grid, handed down to the small cells."""
    cells = pd.read_parquet(BASE["CELLS"])
    df = pd.concat([pd.read_parquet(BASE["DATASET"], filters=[("fecha", ">=", dates.min())]),
                    pd.read_parquet(BASE["DATA_PROC"] / "dataset_2026.parquet")], ignore_index=True)
    df = df[df["fecha"].isin(dates)]
    f = pd.concat([pd.read_parquet(p, columns=["fecha", "cell_id", "en_scz"])
                   for p in (BASE["FIRES_GRID"], BASE["DATA_PROC"] / "focos_2026.parquet")])
    own = conteos_anchos(f[f["en_scz"]], cells, pd.date_range(dates.min(), f["fecha"].max()))
    for name, (a, b) in TARGETS.items():
        df = df.merge(future_fire(own, a, b).stack().rename(name).rename_axis(["fecha", "cell_id"]).reset_index(),
                      on=["fecha", "cell_id"], how="left")
    year = df["fecha"].dt.year
    past = df[(year < TEST) & (df["fecha"] + pd.Timedelta(days=LAST_LEAD)).dt.year.eq(year)]
    now = df[year == TEST].reset_index(drop=True)
    feats = [c for c in df if c not in NOT_FEATURES]
    big = pd.DataFrame({"fecha": test["fecha"], "lat": centro(test["lat"], C.POWER_DLAT), "lon": centro(test["lon"], C.POWER_DLON)})
    out = {}
    for name in TARGETS:
        p, *_ = fit_predict(past, past[past["fecha"].dt.year == VALID], now, feats, name)
        p = big.merge(now[["fecha", "lat", "lon"]].assign(p=p), on=["fecha", "lat", "lon"], how="left")["p"]
        out[name] = p.fillna(p.min()).to_numpy()       # small cells whose centre is just outside every large one
        print("  coarse", name, "without a large cell:", f"{p.isna().mean():.2%}", flush=True)
    return out


def average_precision(y, order, w):
    y, w = y[order], w[order]
    hits = np.cumsum(y * w)
    return float((hits / np.maximum(np.cumsum(w), 1e-9) * y * w).sum() / max(hits[-1], 1))


def interval(dates, y, a, b, n=200, seed=42):
    """95% interval of PR-AUC(a) - PR-AUC(b), resampling whole weeks. The same
    as new_fires.bootstrap_diff, but it sorts only once."""
    week = pd.factorize(pd.Series(pd.DatetimeIndex(dates)).dt.to_period("W"))[0]
    oa, ob, k = np.argsort(-a, kind="stable"), np.argsort(-b, kind="stable"), week.max() + 1
    rng, diffs = np.random.default_rng(seed), []
    for _ in range(n):
        w = np.bincount(rng.integers(0, k, k), minlength=k)[week].astype(float)
        diffs.append(average_precision(y, oa, w) - average_precision(y, ob, w))
    return [round(float(v), 4) for v in np.percentile(diffs, [2.5, 97.5])]


def rows_of(test, situation):
    return np.ones(len(test), bool) if situation == "all" else (test["situation"] == situation).to_numpy()


def score(test, target, p, thr=None):
    out = {}
    for name in SITUATIONS:
        m = rows_of(test, name)
        y = test[target].to_numpy()[m].astype(int)
        out[name] = {"rows": int(m.sum()), "fires": int(y.sum()), **metricas(y, p[m], prob=thr is not None)}
        if thr is not None:
            out[name]["alerts"] = at_threshold(y, p[m], thr)
    return out


def rules(train, test, target):
    w = train["weight"]
    rate = ((train[target] * w).groupby([train["cell_id"], train["mes"]]).sum()
            / w.groupby([train["cell_id"], train["mes"]]).sum()).rename("rate")
    return {"rule: hotspots in the cell in the last 7 days": test["focos_7d"].to_numpy(),
            "rule: hotspots in the cell and around it": (test["focos_7d"] + test["focos_vecinos_7d"]).to_numpy(),
            "rule: usual rate for the cell and month": test.join(rate, on=["cell_id", "mes"])["rate"].fillna(0).to_numpy()}


def markdown(out):
    L = [f"Cells of 11 x 11 km. Trained on 2023-2025, tested on {out['test']['from']} to {out['test']['to']} "
         f"({out['test']['rows']:,} cell-days). PR-AUC, higher is better.", ""]
    for t, lead in LEADS.items():
        r = out["leads"][t]
        L += [f"**{lead[0].upper() + lead[1:]}**", "", "| | " + " | ".join(SITUATIONS) + " |", "|---|---|---|---|---|"]
        first = next(iter(r["scores"].values()))
        L.append("| share of cell-days with fire | " + " | ".join(f"{first[s]['tasa_base']:.2%}" for s in SITUATIONS) + " |")
        L += [f"| {n} | " + " | ".join(f"{v[s]['pr_auc']:.3f}" for s in SITUATIONS) + " |" for n, v in r["scores"].items()]
        L.append("| change from the extra features, 95% interval | "
                 + " | ".join("{:+.3f} to {:+.3f}".format(*r["extra_minus_base_95ci"][s]) for s in SITUATIONS) + " |")
        L.append("")
    names = [MODEL_ALL, COARSE, "rule: usual rate for the cell and month"]
    L += ["Fires found in the 10% of cell-days with the highest risk, new fires only (unlike PR-AUC, this "
          "hardly depends on how common fire is):", "", "| | " + " | ".join(LEADS.values()) + " |", "|---|---|---|---|"]
    L += [f"| {n} | " + " | ".join(f"{out['leads'][t]['scores'][n]['new']['recall_top10']:.0%}" for t in LEADS) + " |" for n in names]
    L += ["", "Alerts of the model with all features (threshold chosen on 2025):", "",
          "| question | cell in the last 7 days | alerts | alerts that were right | fires that got an alert |", "|---|---|---|---|---|"]
    for t, lead in LEADS.items():
        for s in SITUATIONS:
            a = out["leads"][t]["scores"][MODEL_ALL][s]["alerts"]
            L.append(f"| {lead} | {s} | {a['alerts']:,} | {(a['precision'] or 0):.0%} | {a['recall']:.0%} |")
    L += ["", "Next 7 days, one group of extra features at a time, change in PR-AUC (95% interval):", "",
          "| added | " + " | ".join(SITUATIONS) + " |", "|---|---|---|---|---|"]
    L += [f"| {n} | " + " | ".join("{:+.3f} to {:+.3f}".format(*g[s]) for s in SITUATIONS) + " |"
          for n, g in out["groups_week1_95ci"].items()]
    return "\n".join(L) + "\n"


def main():
    start = time.time()
    say = lambda *a: print(f"[{time.time() - start:4.0f} s]", *a, flush=True)
    train, valid, test = load()
    every = [c for c in valid if c not in NOT_FEATURES]
    base = [c for c in every if not c.startswith(sum(EXTRA.values(), ()))]
    say(f"train {len(train):,}, valid {len(valid):,}, test {len(test):,}; {len(base)} + {len(every) - len(base)} features")
    dates = pd.DatetimeIndex(pd.concat([train["fecha"], valid["fecha"], test["fecha"]]).unique())
    coarse = coarse_predictions(dates, test)
    say("55 km grid done")

    out = {"test": {"from": str(test["fecha"].min().date()), "to": str(test["fecha"].max().date()), "rows": len(test),
                    "days": int(test["fecha"].nunique()), "situations": test["situation"].value_counts().to_dict()}, "leads": {}}
    keep = test[["fecha", "cell_id", "lat", "lon", "situation", *TARGETS]].copy()
    versus = lambda t, a, b: {s: interval(test["fecha"][m], test[t].to_numpy()[m], a[m], b[m])
                              for s in SITUATIONS for m in [rows_of(test, s)]}
    for t in TARGETS:
        p, trees, thr = fit_predict(train, valid, test, base, t)
        q, trees_all, thr_all = fit_predict(train, valid, test, every, t)
        scores = {MODEL_ALL: score(test, t, q, thr_all), MODEL: score(test, t, p, thr), COARSE: score(test, t, coarse[t])}
        scores |= {n: score(test, t, r) for n, r in rules(train, test, t).items()}
        out["leads"][t] = {"trees": [trees, trees_all], "threshold": thr_all, "scores": scores, "extra_minus_base_95ci": versus(t, q, p)}
        keep[f"p_{t[2:]}"], keep[f"coarse_{t[2:]}"], keep[f"alert_{t[2:]}"] = q, coarse[t], q >= thr_all
        say(t, trees, trees_all, {n: {s: v[s]["pr_auc"] for s in SITUATIONS} for n, v in scores.items()}, out["leads"][t]["extra_minus_base_95ci"])
        if t == "y_week1":
            out["groups_week1_95ci"] = {}
            for name, prefixes in EXTRA.items():
                g, *_ = fit_predict(train, valid, test, base + [c for c in every if c.startswith(prefixes)], t)
                out["groups_week1_95ci"][name] = versus(t, g, p)
                say(name, out["groups_week1_95ci"][name])
        keep.to_parquet(PRED, index=False)
    (C.OUT_TAB / "week_ahead.json").write_text(json.dumps(out, indent=2))
    (C.OUT_TAB / "week_ahead.md").write_text(markdown(out))
    print(markdown(out))


if __name__ == "__main__":
    main()
