"""
fire_types.py
=====================================================================
New fires and fires that continue: how each one behaves, 2023-2026.

  - chance of fire tomorrow by days since the last hotspot in the cell
  - months in which each type happens
  - where new fires appear
  - what the model looks at in each case (SHAP, on 2026)

"Continuing" means that the same cell (55 x 65 km) had a hotspot in the last
7 days. It can be another fire in the same cell, not the same flames.

Run recent_years.py first.
Output: outputs/tables/fire_types.{json,md}, outputs/figures/fire_types.png,
outputs/figures/fire_drivers.png

    uv run python src/fire_types.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from matplotlib.patches import Rectangle

import config as C
from build_dataset import poligono_scz
from recent_years import RECENT_MODELS, load

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
EDGES = [-1, 0, 1, 2, 3, 6, 14, 30, 90, 10_000]
LABELS = ["today", "1", "2", "3", "4-6", "7-14", "15-30", "31-90", "over 90"]
FAMILIES = {   # first match wins
    "Fires nearby": ("focos_vecinos",), "Past fires in the cell": ("focos_", "dias_desde_foco"),
    "Dryness of the fuel": ("dry_",), "Vegetation (satellite)": ("veg_",),
    "Place: land use, roads, people, position": ("uso_", "hum_", "lat", "lon", "frac_area"),
    "Time of year": ("doy_", "mes"), "Weather": ("",)}


def family(col):
    return next(f for f, prefixes in FAMILIES.items() if col.startswith(prefixes))


def drivers(rows, models):
    """How much each family separates one cell-day from another, per situation:
    the standard deviation of its summed SHAP values (log-odds)."""
    feats = models[0].feature_names
    shap = np.mean([m.predict(xgb.DMatrix(rows[feats]), pred_contribs=True)[:, :-1] for m in models], axis=0)
    by = pd.DataFrame(shap, columns=[family(c) for c in feats]).T.groupby(level=0).sum().T
    return by.groupby(rows["situation"].to_numpy()).std().loc[["continuing", "new"]].T


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    ax.title.set_color(INK)


def figure_types(chance, months, cells, path):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.15, 1.15, 1]})
    quiet = [i > 4 for i in range(len(LABELS))]
    bars = a.bar(LABELS, chance["rate"], width=0.7, color=[ORANGE if q else BLUE for q in quiet])
    a.bar_label(bars, [f"{v:.0%}" for v in chance["rate"]], padding=2, color=INK, fontsize=9)
    a.set(title="Chance of fire tomorrow", xlabel="days since the last hotspot in the cell", yticks=[])
    a.spines["left"].set_visible(False)
    a.tick_params(axis="x", labelsize=8)
    names = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
    b.bar(range(12), months["continuing"], width=0.7, color=BLUE, edgecolor="white", lw=1)
    b.bar(range(12), months["new"], bottom=months["continuing"], width=0.7, color=ORANGE, edgecolor="white", lw=1)
    b.set_xticks(range(12), names)
    b.set(title="Cells with fire on an average day, by month", ylabel=f"cells (of {len(cells)})")
    handles = [Rectangle((0, 0), 1, 1, color=BLUE), Rectangle((0, 0), 1, 1, color=ORANGE)]
    b.legend(handles, ["continuing", "new"], frameon=False, loc="upper left")
    cmap, top = plt.get_cmap("Oranges"), cells["new_per_year"].max()
    for r in cells.itertuples():
        c.add_patch(Rectangle((r.lon - C.GRID_DLON / 2, r.lat - C.GRID_DLAT / 2), C.GRID_DLON, C.GRID_DLAT,
                              facecolor=cmap(r.new_per_year / top), edgecolor="white", lw=0.4))
    poly = poligono_scz()
    for g in getattr(poly, "geoms", [poly]):
        c.plot(*g.exterior.xy, color=INK, lw=0.8)
    c.set(title="New fires per year in each cell", aspect="equal", xticks=[], yticks=[])
    c.autoscale_view()
    fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, top)), ax=c, shrink=0.75).outline.set_visible(False)
    for ax in (a, b, c):
        clean(ax)
    c.spines[:].set_visible(False)
    fig.suptitle("Santa Cruz, January 2023 to October 2026", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_drivers(d, path):
    d = d.sort_values("new")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    pos = np.arange(len(d))
    ax.barh(pos + 0.19, d["new"], height=0.34, color=ORANGE, label="new")
    ax.barh(pos - 0.19, d["continuing"], height=0.34, color=BLUE, label="continuing")
    ax.set_yticks(pos, d.index)
    ax.set(xlabel="how much it moves the prediction (standard deviation of SHAP, log-odds)",
           title="What separates one cell-day from another in the model, 2026")
    ax.legend(frameon=False, loc="lower right")
    clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    df, _, _ = load()
    df = df[df["fecha"].dt.year >= C.RECENT_YEARS[0]].reset_index(drop=True)
    known = df[df["situation"] != "unknown"]

    # tomorrow's month: the month of the fire, not of the day before
    target_day = known["fecha"] + pd.Timedelta(days=C.HORIZON_DIAS)
    group = pd.cut(known["dias_desde_foco"], EDGES, labels=LABELS)
    chance = known.groupby(group, observed=False)["y"].agg(rate="mean", rows="size")
    fires = known.assign(month=target_day.dt.month)
    days = fires.groupby("month")["fecha"].nunique()
    months = (fires[fires["y"] == 1].groupby(["month", "situation"]).size().unstack(fill_value=0)
              .div(days, axis=0).reindex(range(1, 13), fill_value=0))
    years = known["fecha"].nunique() / 365.25
    new = known[(known["situation"] == "new") & (known["y"] == 1)]
    cells = known.groupby("cell_id")[["lat", "lon"]].first()
    cells["new_per_year"] = new.groupby("cell_id").size().reindex(cells.index, fill_value=0) / years

    # after a new fire (day t+1), does the cell burn again in the 7 days that follow?
    y = df.pivot(index="fecha", columns="cell_id", values="y").reindex(pd.date_range(df["fecha"].min(), df["fecha"].max()))
    again = pd.concat([y.shift(-k) for k in range(1, 8)]).groupby(level=0).agg(lambda s: s.max(skipna=False))
    again = again.stack().rename("again")
    follow = new.join(again, on=["fecha", "cell_id"])["again"].dropna()

    models = []
    for p in sorted(RECENT_MODELS.glob("seed*.json")):
        models.append(xgb.Booster(model_file=str(p)))
    drive = drivers(known[known["fecha"].dt.year == 2026].reset_index(drop=True), models)

    share = known.loc[known["y"] == 1, "situation"].value_counts(normalize=True)
    out = {"period": [str(known["fecha"].min().date()), str(known["fecha"].max().date())],
           "share_of_fire_days": share.round(4).to_dict(),
           "chance_by_days_since_last_hotspot": {k: {"rate": round(float(r.rate), 4), "rows": int(r.rows)} for k, r in chance.iterrows()},
           "cells_with_fire_per_day_by_month": months.round(2).to_dict("index"),
           "new_fires_that_burn_again_within_7_days": round(float(follow.mean()), 4), "new_fires_followed": len(follow),
           "drivers_shap_std": drive.round(4).to_dict("index")}
    (C.OUT_TAB / "fire_types.json").write_text(json.dumps(out, indent=2))
    L = ["| days since the last hotspot in the cell | chance of fire tomorrow | cell-days |", "|---|---|---|"]
    L += [f"| {k} | {r.rate:.1%} | {int(r.rows):,} |" for k, r in chance.iterrows()]
    L += ["", f"Of the cell-days with fire, {share['continuing']:.0%} continue and {share['new']:.0%} are new. "
              f"After a new fire, the cell has hotspots again within 7 days {follow.mean():.0%} of the time.", "",
          "What moves the prediction (standard deviation of SHAP, log-odds, 2026):", "", "| | continuing | new |", "|---|---|---|"]
    L += [f"| {k} | {r['continuing']:.2f} | {r['new']:.2f} |" for k, r in drive.sort_values("new", ascending=False).iterrows()]
    (C.OUT_TAB / "fire_types.md").write_text("\n".join(L) + "\n")
    figure_types(chance, months, cells, C.OUT_FIG / "fire_types.png")
    figure_drivers(drive, C.OUT_FIG / "fire_drivers.png")
    print("\n".join(L))


if __name__ == "__main__":
    main()
