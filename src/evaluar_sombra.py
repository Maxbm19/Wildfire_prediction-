"""
evaluar_sombra.py
=====================================================================
Modo sombra: compara lo que predijo predict.py con lo que FIRMS
detecto despues, antes de confiar en el modelo para decidir algo.

Para cada dia objetivo ya cerrado (FIRMS NRT tarda ~3 h; se evalua desde
el dia siguiente) cuenta los focos observados por celda y calcula las
mismas metricas que train.py, para el modelo y para la persistencia
(focos de la celda en los 7 dias previos), que es la vara a superar.

    uv run python src/evaluar_sombra.py
    uv run python src/evaluar_sombra.py --historico   # evalua las simulaciones de predict --historico

Salidas: data/live/sombra/evaluacion.{md,json} (o data/live/historico/), y
observado.parquet con los focos observados por celda y dia objetivo (lo
usa drift.py para seguir el desempeno semana a semana).
"""
import argparse
import json
from datetime import timedelta

import numpy as np
import pandas as pd

import config as C
import fuentes_vivo as V
from build_dataset import poligono_scz
from train import metricas


def observar(reg, historico):
    """Agrega al registro los focos observados en cada celda el dia objetivo."""
    celdas = pd.read_parquet(C.CELLS)
    desde, hasta = reg["fecha_objetivo"].min().date(), reg["fecha_objetivo"].max().date()
    key = None if historico else V.map_key()
    f = V.focos_ventana(desde, hasta, celdas, poligono_scz(), historico=historico, key=key)
    obs = f[f["en_scz"]].groupby(["fecha", "cell_id"]).size().rename("focos_observados")
    reg = reg.join(obs, on=["fecha_objetivo", "cell_id"])
    reg["focos_observados"] = reg["focos_observados"].fillna(0).astype(int)
    reg["y"] = (reg["focos_observados"] > 0).astype(int)
    return reg


def por_dia(reg):
    g = reg.groupby("fecha_objetivo")
    t = pd.DataFrame({
        "celdas_con_foco": g["y"].sum(),
        "alertas": g["alerta"].sum(),
        "aciertos": g.apply(lambda d: int((d["alerta"] & (d["y"] == 1)).sum()), include_groups=False),
        "focos_observados": g["focos_observados"].sum(),
        "prob_media": g["prob"].mean().astype("float64").round(3),
    })
    t["precision"] = (t["aciertos"] / t["alertas"].replace(0, np.nan)).round(3)
    t["recall"] = (t["aciertos"] / t["celdas_con_foco"].replace(0, np.nan)).round(3)
    return t


def tabla_md(df):
    fmt = lambda v: str(v.date()) if isinstance(v, pd.Timestamp) else ("—" if pd.isna(v) else str(v))
    filas = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    filas += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(filas)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--historico", action="store_true")
    a = ap.parse_args()

    base = C.LIVE_HIST if a.historico else C.LIVE_SOMBRA
    path = base / "predicciones.parquet"
    if not path.exists():
        raise SystemExit(f"no hay registro en {path.relative_to(C.ROOT)}: corre primero predict.py")
    reg = pd.read_parquet(path)

    limite = V.ARCHIVO_HASTA if a.historico else V.hoy_local() - timedelta(days=1)
    cerrado = reg[reg["fecha_objetivo"] <= pd.Timestamp(limite)].copy()
    pendientes = reg["fecha_objetivo"].nunique() - cerrado["fecha_objetivo"].nunique()
    if cerrado.empty:
        print(f"todavia no hay dias cerrados para evaluar ({pendientes} pendientes)")
        return

    cerrado = observar(cerrado, a.historico)
    cerrado[["fecha_objetivo", "cell_id", "focos_observados", "y"]].to_parquet(
        base / "observado.parquet", index=False)
    n_dias, n_pos = cerrado["fecha_objetivo"].nunique(), int(cerrado["y"].sum())
    res = {"dias_evaluados": n_dias, "dias_pendientes": int(pendientes),
           "celdas_dia": len(cerrado), "celdas_dia_con_foco": n_pos}
    if 0 < n_pos < len(cerrado):
        res["modelo"] = metricas(cerrado["y"], cerrado["prob"])
        res["persistencia 7d"] = metricas(cerrado["y"], cerrado["focos_7d"].fillna(0), prob=False)
        tp = int((cerrado["alerta"] & (cerrado["y"] == 1)).sum())
        res["alertas"] = {"umbral": float(cerrado["umbral"].iloc[-1]),
                          "precision": round(tp / max(int(cerrado["alerta"].sum()), 1), 4),
                          "recall": round(tp / n_pos, 4)}
    else:
        res["nota"] = "sin variacion en el target todavia (todo 0 o todo 1): no hay metricas"

    tabla = por_dia(cerrado)
    (base / "evaluacion.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    lineas = [f"# Modo sombra{' (simulacion historica)' if a.historico else ''}", "",
              f"{n_dias} dias evaluados ({cerrado['fecha_objetivo'].min().date()} a "
              f"{cerrado['fecha_objetivo'].max().date()}), {pendientes} pendientes.", ""]
    if "modelo" in res:
        lineas += ["| modelo | PR-AUC | ROC-AUC | recall@top10% (máx) | Brier |", "|---|---|---|---|---|"]
        for nombre in ("modelo", "persistencia 7d"):
            m = res[nombre]
            brier = f"{m['brier']:.4f}" if "brier" in m else "—"
            lineas.append(f"| {nombre} | {m['pr_auc']:.3f} | {m['roc_auc']:.3f} | "
                          f"{m['recall_top10']:.3f} ({m['recall_top10_max']:.3f}) | {brier} |")
        al = res["alertas"]
        lineas += ["", f"Alertas (umbral {al['umbral']}): precision {al['precision']}, recall {al['recall']}", ""]
    else:
        lineas += [res["nota"], ""]
    lineas += ["## Por dia", "", tabla_md(tabla.reset_index())]
    (base / "evaluacion.md").write_text("\n".join(lineas) + "\n")
    print("\n".join(lineas[:12]))
    print(f"-> {(base / 'evaluacion.md').relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
