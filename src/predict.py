"""
predict.py
=====================================================================
Riesgo de incendio por celda con datos en vivo, usando el modelo de
train.py y las MISMAS funciones de features que build_dataset.py
(la unica diferencia es de donde salen los datos: ver fuentes_vivo.py).

    uv run python src/predict.py                       # datos hasta ayer -> riesgo para hoy
    uv run python src/predict.py --fecha 2026-10-19    # datos hasta esa fecha -> riesgo del dia siguiente
    uv run python src/predict.py --fecha 2025-09-10 --historico   # solo archivos, sin APIs (verificacion)
    uv run python src/predict.py --fecha 2025-08-01 --hasta 2025-08-31 --historico   # simular un mes

Por defecto usa los datos hasta AYER: asi todo lo que entra es observado
(dia completo de focos y clima), igual que en el entrenamiento.

Cada corrida escribe data/live/predicciones/<dia objetivo>.{csv,png} y
agrega la prediccion al registro del modo sombra
(data/live/sombra/predicciones.parquet) que evalua evaluar_sombra.py,
y el vector completo de features a data/live/sombra/features.parquet
(lo usa drift.py), marcando las celdas-dia con clima empalmado de
Open-Meteo. Con --historico todo va a data/live/historico/ para no mezclarse.
"""
import argparse
import hashlib
import json
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import xgboost as xgb

import config as C
import fuentes_vivo as V
from build_dataset import a_filas, conteos_anchos, features, poligono_scz, power_ancho, suma_vecinos
from mapas import dibujar_riesgo


def cargar_modelo():
    if not C.MODEL_PATH.exists():
        raise SystemExit("No hay modelo entrenado: corre primero `uv run snakemake -c1`.")
    bst = xgb.Booster()
    bst.load_model(C.MODEL_PATH)
    umbral = json.loads(C.METRICS_JSON.read_text())["umbral_alerta"]
    version = hashlib.sha1(C.MODEL_PATH.read_bytes()).hexdigest()[:10]
    return bst, umbral, version


def armar_features(t: date, historico: bool, factor_lluvia=None):
    """Filas de features del dia t para las celdas de Santa Cruz, mas un
    resumen de que datos se usaron."""
    celdas = pd.read_parquet(C.CELLS)
    poly = poligono_scz()
    nlat, nlon = celdas["lat"].nunique(), celdas["lon"].nunique()
    scz = celdas.loc[celdas["en_scz"], "cell_id"].to_numpy()
    desde = t - timedelta(days=C.VENTANA_DIAS)
    fechas = pd.date_range(desde, t, freq="D")
    info = {"fecha_datos": str(t), "ventana_desde": str(desde)}

    # focos: archivo anual + API (SP/NRT)
    key = None if historico else V.map_key()
    f = V.focos_ventana(desde, t, celdas, poly, historico=historico, key=key)
    focos = conteos_anchos(f[f["en_scz"]], celdas, fechas)
    focos_bbox = conteos_anchos(f, celdas, fechas)
    ult = f.loc[f["fecha"] <= pd.Timestamp(t), "fecha"].max()
    info["focos_ultima_fecha"] = str(ult.date()) if pd.notna(ult) else None
    info["focos_por_fuente"] = f["fuente"].value_counts().to_dict()

    # clima: POWER + Open-Meteo empalmado en los dias que POWER no tiene
    pw = V.power_ventana(desde, t, historico=historico, factor_lluvia=factor_lluvia)
    problemas = V.validar_power(pw, celdas)
    if problemas:
        raise SystemExit(
            "POWER no paso el control de calidad (no se predice con datos dudosos):\n  - "
            + "\n  - ".join(problemas)
            + "\nSi la lluvia viene escalada por un factor conocido (el 20-oct-2026 vino x24), "
              "se puede corregir a mano con --factor-lluvia-power 24.")
    info["control_power"] = "ok"
    info["factor_lluvia_power"] = factor_lluvia
    clima = {p: power_ancho(pw[p], p, celdas, fechas) for p in C.POWER_PARAMS}
    validos = pd.concat([clima[p][scz].notna().all(axis=1) for p in C.POWER_PARAMS], axis=1).all(axis=1)
    info["power_hasta"] = str(validos[validos].index.max().date()) if validos.any() else None
    info["clima_dia_t"] = "power"
    info["empalme"] = {}
    # celdas-dia con algun parametro llenado con Open-Meteo (el resto es POWER)
    empalmado = pd.DataFrame(False, index=fechas, columns=celdas["cell_id"])
    if not historico and not validos.loc[pd.Timestamp(t)]:
        om = V.open_meteo(celdas[celdas["en_scz"]])
        for p in C.POWER_PARAMS:
            om_w = (om.pivot(index="fecha", columns="cell_id", values=p)
                      .reindex(index=fechas, columns=celdas["cell_id"]))
            clima[p], llenado, info["empalme"][p] = V.empalmar(clima[p], om_w, p)
            empalmado |= llenado
        info["clima_dia_t"] = "open-meteo (empalmado)"
    info["fechas_empalmadas"] = [str(d.date()) for d in empalmado.index[empalmado[scz].any(axis=1)]]

    faltan = {p: float(clima[p].loc[pd.Timestamp(t), scz].isna().mean()) for p in C.POWER_PARAMS}
    faltan = {p: v for p, v in faltan.items() if v > 0}
    if faltan:
        raise SystemExit(f"falta clima para el dia {t} en {faltan} (fraccion de celdas)")

    F = features(clima, focos, suma_vecinos(focos_bbox, nlat, nlon))
    filas = a_filas(F, [pd.Timestamp(t)], scz, celdas)
    filas["dia_t_empalmado"] = filas["cell_id"].map(empalmado.loc[pd.Timestamp(t)]).astype(bool)
    filas["dias_empalmados"] = filas["cell_id"].map(empalmado.sum()).astype("int16")
    return filas, info


def registrar(filas: pd.DataFrame, path):
    """Agrega al registro del modo sombra (una fila por dia objetivo y celda;
    si se re-corre el mismo dia, queda la ultima corrida)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        filas = pd.concat([pd.read_parquet(path), filas], ignore_index=True)
    filas = filas.drop_duplicates(subset=["fecha_objetivo", "cell_id"], keep="last")
    filas.sort_values(["fecha_objetivo", "cell_id"]).to_parquet(path, index=False)


def predecir(t: date, historico: bool, factor_lluvia=None):
    bst, umbral, version = cargar_modelo()
    filas, info = armar_features(t, historico, factor_lluvia)
    filas["prob"] = bst.predict(xgb.DMatrix(filas[bst.feature_names]))
    objetivo = t + timedelta(days=C.HORIZON_DIAS)

    salida = filas[["cell_id", "lat", "lon", "frac_area", "prob", "focos_hoy", "focos_7d",
                    "focos_vecinos_hoy", "dias_desde_foco", "lluvia_7d", "dias_sin_lluvia"]].copy()
    salida.insert(0, "fecha_objetivo", pd.Timestamp(objetivo))
    salida.insert(0, "fecha_datos", pd.Timestamp(t))
    salida["alerta"] = salida["prob"] >= umbral
    salida["umbral"] = umbral
    salida["modelo"] = version
    salida["clima_dia_t"] = info["clima_dia_t"]
    salida["generado_utc"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    base = C.LIVE_HIST if historico else C.DATA_LIVE
    carpeta = base / "predicciones"
    carpeta.mkdir(parents=True, exist_ok=True)
    salida.sort_values("prob", ascending=False).to_csv(carpeta / f"{objetivo}.csv", index=False)
    (carpeta / f"{objetivo}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str))
    dibujar_riesgo(salida, poligono_scz(), carpeta / f"{objetivo}.png", umbral=umbral,
                   titulo=f"Riesgo de foco para {objetivo} (datos hasta {t})")
    registro = C.LIVE_HIST if historico else C.LIVE_SOMBRA
    registrar(salida, registro / "predicciones.parquet")
    # vector completo que vio el modelo, para drift.py; dias_empalmados cuenta
    # los dias de la ventana de clima llenados con Open-Meteo en esa celda
    vector = filas[["cell_id"] + bst.feature_names + ["dia_t_empalmado", "dias_empalmados", "prob"]].copy()
    vector.insert(0, "fecha_objetivo", pd.Timestamp(objetivo))
    vector.insert(0, "fecha_datos", pd.Timestamp(t))
    vector["modelo"] = version
    registrar(vector, registro / "features.parquet")

    print(f"riesgo para {objetivo} (datos hasta {t}) | modelo {version} | umbral {umbral}")
    print(f"  focos hasta {info['focos_ultima_fecha']} {info['focos_por_fuente']}")
    print(f"  POWER hasta {info['power_hasta']}; clima del dia {t}: {info['clima_dia_t']}")
    for p, d in info["empalme"].items():
        print(f"    empalme {p:12s} dias={d['dias_llenados']} R2 mediana={d['r2_mediana']} "
              f"solape={d['solape_dias_mediana']}")
    print(f"  celdas en alerta: {int(salida['alerta'].sum())}/{len(salida)}; "
          f"prob media {salida['prob'].mean():.3f}")
    top = salida.sort_values("prob", ascending=False).head(8)
    print(top[["cell_id", "lat", "lon", "prob", "focos_hoy", "focos_7d"]].to_string(index=False))
    print(f"  -> {(carpeta / f'{objetivo}.csv').relative_to(C.ROOT)}")
    return salida


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fecha", type=date.fromisoformat,
                    help="ultimo dia con datos (YYYY-MM-DD); por defecto ayer (hora de Bolivia)")
    ap.add_argument("--hasta", type=date.fromisoformat,
                    help="con --fecha: predecir cada dia de --fecha a --hasta (relleno o simulacion)")
    ap.add_argument("--historico", action="store_true",
                    help="usar solo los archivos del pipeline (sin APIs), para verificar o simular")
    ap.add_argument("--factor-lluvia-power", type=float, default=None,
                    help="dividir la lluvia de POWER del anio en curso por este factor (correccion manual)")
    a = ap.parse_args()
    t = a.fecha or (V.hoy_local() - timedelta(days=1))
    for k in range(((a.hasta or t) - t).days + 1):
        predecir(t + timedelta(days=k), a.historico, a.factor_lluvia_power)


if __name__ == "__main__":
    main()
