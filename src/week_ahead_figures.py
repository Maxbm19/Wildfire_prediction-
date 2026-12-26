"""
week_ahead_figures.py
=====================================================================
Figures of the week-ahead experiment (run week_ahead.py first):

  week_ahead_map.png     one week of 2026: risk on 55 km and 11 km cells, and
                         the cells that burned
  week_ahead_scores.png  PR-AUC of the model and of the rules, by lead

The week of the map is chosen by rule, not by eye: the test day followed by
the most cells with fire.

    WF_RES=010 uv run python src/week_ahead_figures.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle

import config as C
from build_dataset import centro, poligono_scz
from week_ahead import COARSE, LEADS, MODEL_ALL, PRED

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
TYPES = {"continuing": "#257de0", "nearby": "#4a3aa7", "new": "#f47230", "unknown": "#9a9a9a"}
MEANING = {"continuing": "the cell had fire in the last 7 days", "nearby": "only a cell next to it had",
           "new": "no fire in the cell or around it", "unknown": "the satellite missed some days"}
RISK = "Reds"
SERIES = {MODEL_ALL: ("model, 11 km", "#c0392b"), COARSE: ("model, 55 km", "#7f8c8d"),
          "rule: hotspots in the cell in the last 7 days": ("rule: hotspots in the cell in the last 7 days", "#b5b5b5"),
          "rule: usual rate for the cell and month": ("rule: usual rate for the month", "#d5d5d5")}


def squares(ax, lat, lon, dlat, dlon, color):
    ax.add_collection(PatchCollection([Rectangle((x - dlon / 2, y - dlat / 2), dlon, dlat) for x, y in zip(lon, lat)],
                                      facecolor=color, edgecolor="none", antialiased=False))


def outline(ax, poly, title):
    for g in getattr(poly, "geoms", [poly]):
        ax.plot(*g.exterior.xy, color=INK, lw=0.9)
    lon0, lat0, lon1, lat1 = poly.bounds
    ax.set(aspect=1 / np.cos(np.radians(17)), xlim=(lon0 - 0.35, lon1 + 0.35), ylim=(lat0 - 0.3, lat1 + 0.3), xticks=[], yticks=[])
    ax.set_title(title, color=INK, fontsize=12, loc="left")
    ax.spines[:].set_visible(False)


def risk_map(pred, path):
    poly = poligono_scz()
    burned = pred.groupby("fecha")["y_week1"].sum()
    day = burned.idxmax()
    d = pred[pred["fecha"] == day]
    big = d.assign(blat=centro(d["lat"], C.POWER_DLAT), blon=centro(d["lon"], C.POWER_DLON)).groupby(["blat", "blon"])["coarse_week1"].first().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.6), layout="compressed")
    cmap, norm = plt.get_cmap(RISK), plt.Normalize(0, 1)
    squares(axes[0], big["blat"], big["blon"], C.POWER_DLAT, C.POWER_DLON, cmap(norm(big["coarse_week1"])))
    squares(axes[1], d["lat"], d["lon"], C.GRID_DLAT, C.GRID_DLON, cmap(norm(d["p_week1"])))
    outline(axes[0], poly, "Risk, cells of 55 × 65 km")
    outline(axes[1], poly, "Risk, cells of 11 × 11 km")
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), ax=axes[:2], orientation="horizontal", shrink=0.45, pad=0.02, aspect=35)
    bar.set_label("chance of at least one hotspot in the cell in the next 7 days", color=MUTED)
    bar.outline.set_visible(False)
    fire = d[d["y_week1"] == 1]
    squares(axes[2], fire["lat"], fire["lon"], C.GRID_DLAT, C.GRID_DLON, [TYPES[s] for s in fire["situation"]])
    outline(axes[2], poly, f"What happened: {len(fire)} of {len(d):,} cells had fire")
    n = fire["situation"].value_counts()
    axes[2].legend([Rectangle((0, 0), 1, 1, color=TYPES[s]) for s in TYPES if s in n],
                   [f"{s} ({n[s]}): {MEANING[s]}" for s in TYPES if s in n],
                   loc="upper center", bbox_to_anchor=(0.5, 0.0), frameon=False, fontsize=10)
    a, b = day + pd.Timedelta(days=1), day + pd.Timedelta(days=7)
    fig.suptitle(f"Santa Cruz, {a:%-d %B} to {b:%-d %B %Y}, predicted with data up to {day:%-d %B}", color=INK, fontsize=15, y=1.06)
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return day


def scores(res, path):
    parts = {"all": "All cell-days", "new": "New fires (nothing burning in or around the cell)"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for ax, (part, title) in zip(axes, parts.items()):
        for i, t in enumerate(LEADS):
            s = res["leads"][t]["scores"]
            for k, (name, (_, color)) in enumerate(SERIES.items()):
                v = s[name][part]["pr_auc"]
                ax.bar(i + (k - 1.5) * 0.2, v, width=0.18, color=color)
                ax.annotate(f"{v:.2f}", (i + (k - 1.5) * 0.2, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, color=INK)
            base = s[MODEL_ALL][part]["tasa_base"]
            ax.plot([i - 0.42, i + 0.42], [base] * 2, color=INK, lw=1.2, ls=(0, (3, 2)))
        ax.set_xticks(range(3), LEADS.values(), fontsize=11)
        ax.set_title(title, color=INK, loc="left")
        ax.set_yticks([])
        ax.margins(y=0.12)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, colors=INK)
    axes[0].set_ylabel("PR-AUC on 2026", color=MUTED)
    handles = [Rectangle((0, 0), 1, 1, color=c) for _, c in SERIES.values()] + [plt.Line2D([], [], color=INK, lw=1.2, ls=(0, (3, 2)))]
    fig.legend(handles, [n for n, _ in SERIES.values()] + ["chance"], loc="outside lower center", ncols=5, frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    pred = pd.read_parquet(PRED)
    print("map of", risk_map(pred, C.OUT_FIG / "week_ahead_map.png").date())
    scores(json.loads((C.OUT_TAB / "week_ahead.json").read_text()), C.OUT_FIG / "week_ahead_scores.png")


if __name__ == "__main__":
    main()
