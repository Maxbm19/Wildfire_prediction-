"""
mapas.py
=====================================================================
Mapa de riesgo por celda sobre el limite de Santa Cruz. Lo usan
train.py (mapa del dia pico del test) y predict.py (mapa diario).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import config as C


def dibujar_riesgo(celdas, poly, path, titulo, obs=None, umbral=None, vmax=1.0):
    """celdas: DataFrame con lat, lon, prob. obs: focos observados
    (latitude, longitude) para superponer. umbral: borde negro en las
    celdas en alerta. Escala fija 0-1 para comparar dias entre si."""
    fig, ax = plt.subplots(figsize=(7, 7))
    cmap = plt.get_cmap("YlOrRd")
    for r in celdas.itertuples():
        alerta = umbral is not None and r.prob >= umbral
        ax.add_patch(Rectangle((r.lon - C.GRID_DLON / 2, r.lat - C.GRID_DLAT / 2), C.GRID_DLON, C.GRID_DLAT,
                               facecolor=cmap(min(r.prob / vmax, 1.0)),
                               edgecolor="black" if alerta else "white", lw=1.0 if alerta else 0.3,
                               zorder=2 if alerta else 1))
    for g in getattr(poly, "geoms", [poly]):
        ax.plot(*g.exterior.xy, color="black", lw=1, zorder=3)
    if obs is not None and len(obs):
        ax.scatter(obs["longitude"], obs["latitude"], s=2, c="#2c3e50", alpha=0.5, zorder=4,
                   label=f"focos observados ({len(obs):,})")
        ax.legend(loc="lower left")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax))
    etiqueta = "probabilidad de foco" + (f" (borde negro: alerta >= {umbral:.2f})" if umbral is not None else "")
    fig.colorbar(sm, ax=ax, shrink=0.7, label=etiqueta)
    ax.set(title=titulo, xlabel="lon", ylabel="lat", aspect="equal")
    ax.autoscale_view()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
