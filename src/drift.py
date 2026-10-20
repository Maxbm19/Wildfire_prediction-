"""
drift.py
=====================================================================
Data drift del modo sombra: compara lo que el modelo ve en vivo con lo
que vio al entrenar, en el MISMO tramo del anio (el clima y el fuego de
Santa Cruz son muy estacionales: octubre contra todo el anio daria
drift siempre).

Para los ultimos N dias del registro (data/live/sombra/features.parquet,
que escribe predict.py):
  - features: PSI (bins = deciles de train 2012-2021 en las mismas fechas
    +- MARGEN_DIAS de cada anio) y KS (estadistico D). Como contexto, el
    mayor PSI de un anio de train contra los otros nueve en esa ventana:
    cuanto drift trae la variacion normal entre anios.
  - prediccion: distribucion de prob vs. la del modelo en valid (2022-23)
    y test (2024-25) en la misma ventana (sin los anios que se monitorean).
  - desempeno: PR-AUC y Brier por semana, cuando evaluar_sombra.py ya
    tiene etiquetas (observado.parquet).

PSI < 0,1 estable | 0,1-0,25 moderado | > 0,25 alerta.
KS va sin p-valor: con miles de celdas-dia autocorrelacionadas cualquier
diferencia minima sale "significativa".

    uv run python src/drift.py                 # ultimos 14 dias del modo sombra
    uv run python src/drift.py --dias 30
    uv run python src/drift.py --historico     # sobre las simulaciones de predict --historico

Salidas: data/live/sombra/drift.{md,json,png} (o data/live/historico/).
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

import config as C
from predict import cargar_modelo
from train import metricas

UMBRAL_MODERADO, UMBRAL_ALERTA = 0.1, 0.25
MARGEN_DIAS = 7
# ubicacion y calendario: su distribucion la fijan la grilla y la fecha, no los datos
SIN_DRIFT = {"lat", "lon", "frac_area", "doy_sin", "doy_cos", "mes"}
COLOR = {"estable": "#7f8c8d", "moderado": "#e67e22", "alerta": "#c0392b"}


# --- estadisticos -------------------------------------------------------
def _limpio(v):
    v = np.asarray(v, dtype="float64")
    return v[np.isfinite(v)]


def psi(ref, x, n_bins=10):
    """Population Stability Index de x contra ref, con bins en los deciles
    de ref (los cortes repetidos se juntan: features con muchos ceros). Un
    bin vacio cuenta como 1e-4 para que el log no explote."""
    ref, x = _limpio(ref), _limpio(x)
    if not len(ref) or not len(x):
        return float("nan")
    cortes = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)[1:-1]))
    bordes = np.r_[-np.inf, cortes, np.inf]
    a = np.maximum(np.histogram(ref, bordes)[0] / len(ref), 1e-4)
    b = np.maximum(np.histogram(x, bordes)[0] / len(x), 1e-4)
    return float(((b - a) * np.log(b / a)).sum())


def ks(ref, x):
    """Estadistico D de Kolmogorov-Smirnov: maxima distancia entre las CDF."""
    ref, x = np.sort(_limpio(ref)), np.sort(_limpio(x))
    if not len(ref) or not len(x):
        return float("nan")
    z = np.r_[ref, x]
    return float(np.abs(np.searchsorted(ref, z, "right") / len(ref)
                        - np.searchsorted(x, z, "right") / len(x)).max())


def estado(v):
    if np.isnan(v):
        return "—"
    return "alerta" if v > UMBRAL_ALERTA else "moderado" if v >= UMBRAL_MODERADO else "estable"


# --- ventanas -----------------------------------------------------------
def _mover(t, anio):
    """La misma fecha en otro anio (29-feb -> 28-feb)."""
    try:
        return t.replace(year=anio)
    except ValueError:
        return t.replace(year=anio, day=28)


def misma_ventana(fechas: pd.Series, desde, hasta, anios, margen=MARGEN_DIAS) -> pd.Series:
    """Para cada fecha, el anio cuya copia de [desde - margen, hasta + margen]
    la contiene (NaN si ninguna). Sirve aunque la ventana cruce el fin de anio."""
    anio = pd.Series(np.nan, index=fechas.index)
    for y in anios:
        a = _mover(desde, y) - pd.Timedelta(days=margen)
        b = _mover(hasta, y + hasta.year - desde.year) + pd.Timedelta(days=margen)
        anio[fechas.between(a, b) & fechas.dt.year.isin(anios)] = y
    return anio


def _rango(anios):
    return f"{anios[0]}" + (f"-{anios[-1]}" if len(anios) > 1 else "")


# --- drift --------------------------------------------------------------
def drift_features(ds, ventana, feats, desde, hasta, margen):
    temporada = misma_ventana(ds["fecha"], desde, hasta, C.TRAIN_YEARS, margen)
    exacta = misma_ventana(ds["fecha"], desde, hasta, C.TRAIN_YEARS, 0)
    ref = ds[temporada.notna()]
    # variacion normal: cada anio de train (fechas exactas) contra los otros nueve
    pares = [(ref[temporada[ref.index] != y], ds[exacta == y]) for y in C.TRAIN_YEARS if (exacta == y).any()]
    filas = []
    for f in feats:
        entre = [psi(resto[f], uno[f]) for resto, uno in pares]
        v = psi(ref[f], ventana[f])
        filas.append({"feature": f, "psi": round(v, 4), "estado": estado(v),
                      "psi_max_train": round(float(np.nanmax(entre)), 4) if entre else None,
                      "ks": round(ks(ref[f], ventana[f]), 4),
                      "media_ref": round(float(ref[f].mean()), 4),
                      "media_ventana": round(float(ventana[f].mean()), 4)})
    filas.sort(key=lambda r: -np.nan_to_num(r["psi"], nan=-1))
    return filas, len(ref)


def drift_prediccion(ds, prob, bst, umbral, desde, hasta, margen, anios_vivos):
    """prob de la ventana vs. el modelo en valid y test (misma ventana del anio)."""
    out = []
    for nombre, anios in (("valid", C.VALID_YEARS), ("test", C.TEST_YEARS)):
        anios = [y for y in anios if y not in anios_vivos]   # no compararse consigo mismo
        if not anios:
            continue
        sel = ds[misma_ventana(ds["fecha"], desde, hasta, anios, margen).notna()]
        p = bst.predict(xgb.DMatrix(sel[bst.feature_names]))
        v = psi(p, prob)
        fila = {"referencia": f"{nombre} {_rango(anios)}", "n": len(sel), "psi": round(v, 4),
                "estado": estado(v), "ks": round(ks(p, prob), 4),
                "prob_media_ref": round(float(p.mean()), 4), "prob_media_ventana": round(float(prob.mean()), 4),
                "alertas_ref": round(float((p >= umbral).mean()), 4),
                "alertas_ventana": round(float((prob >= umbral).mean()), 4),
                "_prob": p}
        if 0 < sel["y"].sum() < len(sel):
            m = metricas(sel["y"], p)
            fila.update(pr_auc_ref=m["pr_auc"], brier_ref=m["brier"], tasa_base_ref=m["tasa_base"])
        out.append(fila)
    return out


def desempeno_semanal(reg, obs):
    """PR-AUC y Brier por bloques de 7 dias objetivo, contando hacia atras
    desde el ultimo dia evaluado (asi la semana mas reciente esta completa)."""
    d = reg.merge(obs[["fecha_objetivo", "cell_id", "y"]], on=["fecha_objetivo", "cell_id"])
    if d.empty:
        return []
    fin = d["fecha_objetivo"].max()
    d["bloque"] = (fin - d["fecha_objetivo"]).dt.days // 7
    filas = []
    for _, g in sorted(d.groupby("bloque"), key=lambda kv: -kv[0]):
        fila = {"desde": str(g["fecha_objetivo"].min().date()), "hasta": str(g["fecha_objetivo"].max().date()),
                "dias": int(g["fecha_objetivo"].nunique()), "celdas_con_foco": int(g["y"].sum()),
                "tasa_base": round(float(g["y"].mean()), 4)}
        if 0 < g["y"].sum() < len(g):
            m = metricas(g["y"], g["prob"])
            fila.update(pr_auc=m["pr_auc"], brier=m["brier"],
                        pr_auc_persistencia=metricas(g["y"], g["focos_7d"].fillna(0), prob=False)["pr_auc"])
        filas.append(fila)
    return filas


# --- salidas ------------------------------------------------------------
def grafico(feats, pred, prob_ventana, semanas, titulo, path):
    fig = plt.figure(figsize=(12, max(6, 0.22 * len(feats) + 1.5)))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1])
    ax = fig.add_subplot(gs[:, 0])
    nombres = [r["feature"] for r in feats][::-1]
    valores = [np.nan_to_num(r["psi"]) for r in feats][::-1]
    ax.barh(nombres, valores, color=[COLOR.get(r["estado"], "#bdc3c7") for r in feats][::-1])
    tope = [r["psi_max_train"] for r in feats][::-1]
    ax.scatter([np.nan if t is None else t for t in tope], nombres, marker="|", s=120, color="black",
               label="máx. entre años de train", zorder=3)
    for u in (UMBRAL_MODERADO, UMBRAL_ALERTA):
        ax.axvline(u, color="gray", ls="--", lw=1)
    ax.set(xlabel="PSI vs. train (misma ventana del año)", title="Drift por feature")
    ax.tick_params(axis="y", labelsize=8)
    ax.legend(loc="lower right", fontsize=8)

    ax = fig.add_subplot(gs[0, 1])
    bins = np.linspace(0, 1, 26)
    for r in pred:
        ax.hist(r["_prob"], bins=bins, density=True, histtype="step", lw=1.5, label=r["referencia"])
    ax.hist(prob_ventana, bins=bins, density=True, histtype="stepfilled", alpha=0.35,
            color="#c0392b", label="ventana")
    ax.set(xlabel="probabilidad predicha", ylabel="densidad", title="Drift de la predicción")
    ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[1, 1])
    con = [s for s in semanas if "pr_auc" in s]
    if con:
        x = pd.to_datetime([s["hasta"] for s in con])
        ax.plot(x, [s["pr_auc"] for s in con], "o-", color="#c0392b", label="PR-AUC modelo")
        ax.plot(x, [s["pr_auc_persistencia"] for s in con], "o--", color="#7f8c8d", label="PR-AUC persistencia")
        ax.plot(x, [s["brier"] for s in con], "s-", color="#2980b9", label="Brier")
        for r in pred:
            if "pr_auc_ref" in r:
                ax.axhline(r["pr_auc_ref"], color="#c0392b", lw=0.8, ls=":")
        ax.set(ylim=(0, 1), title="Desempeño por semana (···: PR-AUC de referencia)")
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "sin etiquetas todavía\n(corre evaluar_sombra.py)", ha="center", va="center")
        ax.set_axis_off()
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def tabla_md(filas, columnas):
    fmt = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else (
        f"{v:.3f}" if isinstance(v, float) else str(v))
    out = ["| " + " | ".join(columnas.values()) + " |", "|" + "---|" * len(columnas)]
    out += ["| " + " | ".join(fmt(r.get(k)) for k in columnas) + " |" for r in filas]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--historico", action="store_true")
    ap.add_argument("--dias", type=int, default=14, help="dias recientes del registro a comparar (por defecto 14)")
    ap.add_argument("--margen", type=int, default=MARGEN_DIAS,
                    help=f"dias de margen alrededor de la ventana en la referencia (por defecto {MARGEN_DIAS})")
    a = ap.parse_args()

    base = C.LIVE_HIST if a.historico else C.LIVE_SOMBRA
    path_reg = base / "predicciones.parquet"
    if not path_reg.exists():
        raise SystemExit(f"no hay registro en {path_reg.relative_to(C.ROOT)}: corre primero predict.py")
    reg = pd.read_parquet(path_reg)
    bst, umbral, version = cargar_modelo()
    feats = [f for f in bst.feature_names if f not in SIN_DRIFT]
    notas = []

    path_vec = base / "features.parquet"
    vec = pd.read_parquet(path_vec) if path_vec.exists() else reg
    faltan = [f for f in feats if f not in vec.columns]
    if faltan:
        feats = [f for f in feats if f in vec.columns]
        notas.append(f"El registro no tiene el vector completo ({len(faltan)} features sin guardar): se miden "
                     f"las {len(feats)} que hay. Volvé a correr predict.py para los días que quieras medir.")

    hasta = reg["fecha_datos"].max()
    desde = max(hasta - pd.Timedelta(days=a.dias - 1), reg["fecha_datos"].min())
    en = lambda d: d[d["fecha_datos"].between(desde, hasta)]
    ventana, reg_v = en(vec), en(reg)
    if set(reg_v["modelo"]) != {version}:
        notas.append(f"La ventana tiene predicciones de otros modelos ({sorted(set(reg_v['modelo']))}); "
                     f"la referencia usa el actual ({version}).")

    ds = pd.read_parquet(C.DATASET, columns=["fecha", "cell_id", "y"] + list(bst.feature_names))
    r_feats, n_ref = drift_features(ds, ventana, feats, desde, hasta, a.margen)
    anios_vivos = set(range(desde.year, hasta.year + 1))
    prob = reg_v["prob"].to_numpy()
    r_pred = drift_prediccion(ds, prob, bst, umbral, desde, hasta, a.margen, anios_vivos)

    path_obs = base / "observado.parquet"
    semanas = desempeno_semanal(reg, pd.read_parquet(path_obs)) if path_obs.exists() else []

    n_dias = ventana["fecha_datos"].nunique()
    res = {
        "ventana": {"desde": str(desde.date()), "hasta": str(hasta.date()), "dias": int(n_dias),
                    "celdas_dia": len(ventana)},
        "referencia": {"anios": C.TRAIN_YEARS, "margen_dias": a.margen, "filas": n_ref},
        "umbrales_psi": {"moderado": UMBRAL_MODERADO, "alerta": UMBRAL_ALERTA},
        "modelo": version,
        "features": r_feats,
        "prediccion": [{k: v for k, v in r.items() if not k.startswith("_")} for r in r_pred],
        "desempeno_semanal": semanas,
        "notas": notas,
    }
    if "dia_t_empalmado" in ventana.columns:
        res["ventana"]["celdas_dia_clima_empalmado"] = round(float(ventana["dia_t_empalmado"].mean()), 4)
        res["ventana"]["dias_empalmados_mediana"] = float(ventana["dias_empalmados"].median())
    res["ventana"]["clima_dia_t"] = reg_v.groupby("clima_dia_t")["fecha_datos"].nunique().to_dict()

    alertas = [r["feature"] for r in r_feats if r["estado"] == "alerta"]
    moderadas = [r["feature"] for r in r_feats if r["estado"] == "moderado"]
    fuera = [r["feature"] for r in r_feats if r["psi_max_train"] is not None and r["psi"] > r["psi_max_train"]]
    res["resumen"] = {"alerta": alertas, "moderado": moderadas, "sobre_max_train": fuera}
    (base / "drift.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str))

    titulo = f"Data drift{' (simulación histórica)' if a.historico else ''}: {desde.date()} a {hasta.date()}"
    grafico(r_feats, r_pred, prob, semanas, titulo, base / "drift.png")

    clima = ", ".join(f"{k} en {v} días" for k, v in res["ventana"]["clima_dia_t"].items())
    lineas = [f"# Data drift del modo sombra{' (simulación histórica)' if a.historico else ''}", "",
              f"Ventana: {n_dias} días con datos del {desde.date()} al {hasta.date()} ({len(ventana)} celdas-día). "
              f"Referencia: train {_rango(C.TRAIN_YEARS)}, mismas fechas ± {a.margen} días de cada año "
              f"({n_ref} celdas-día). Clima del día t: {clima}.", ""]
    if "celdas_dia_clima_empalmado" in res["ventana"]:
        lineas += [f"Celdas-día con clima del día t empalmado de Open-Meteo: "
                   f"{res['ventana']['celdas_dia_clima_empalmado']:.0%}; días empalmados en la ventana de "
                   f"clima de cada celda (mediana): {res['ventana']['dias_empalmados_mediana']:.0f}.", ""]
    lineas += [f"PSI < {UMBRAL_MODERADO} estable · {UMBRAL_MODERADO}–{UMBRAL_ALERTA} moderado · "
               f"> {UMBRAL_ALERTA} alerta. \"máx. train\": el mayor PSI de un año de train contra los otros "
               "nueve en la misma ventana (lo que da la variación normal entre años).", "",
               f"**Más que cualquier año de train ({len(fuera)})**: {', '.join(fuera) or 'ninguna'}. "
               f"Alerta ({len(alertas)}): {', '.join(alertas) or 'ninguna'}. "
               f"Moderado ({len(moderadas)}): {', '.join(moderadas) or 'ninguna'}.", ""]
    lineas += [f"> {n}" for n in notas] + ([""] if notas else [])
    lineas += ["## Features", "", tabla_md(r_feats, {
        "feature": "feature", "psi": "PSI", "estado": "estado", "psi_max_train": "máx. train",
        "ks": "KS (D)", "media_ref": "media ref", "media_ventana": "media ventana"}), ""]
    lineas += ["## Predicción", "", tabla_md(r_pred, {
        "referencia": "referencia", "psi": "PSI", "estado": "estado", "ks": "KS (D)",
        "prob_media_ref": "prob media ref", "prob_media_ventana": "prob media ventana",
        "alertas_ref": "alertas ref", "alertas_ventana": "alertas ventana",
        "pr_auc_ref": "PR-AUC ref", "brier_ref": "Brier ref"}), ""]
    lineas += ["## Desempeño por semana (día objetivo)", ""]
    lineas += [tabla_md(semanas, {"desde": "desde", "hasta": "hasta", "dias": "días",
                                  "celdas_con_foco": "celdas con foco", "tasa_base": "tasa base",
                                  "pr_auc": "PR-AUC", "brier": "Brier",
                                  "pr_auc_persistencia": "PR-AUC persistencia"})
               if semanas else "Sin etiquetas todavía: corre evaluar_sombra.py.", ""]
    lineas += ["![drift](drift.png)"]
    (base / "drift.md").write_text("\n".join(lineas) + "\n")

    print("\n".join(lineas[:lineas.index("## Features")]).rstrip())
    print(f"-> {(base / 'drift.md').relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
