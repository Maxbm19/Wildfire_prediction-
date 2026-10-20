"""
ablacion.py
=====================================================================
Dos controles para leer la comparacion entre grillas
(comparar_resoluciones.py):

  sin-uso-suelo  (WF_RES=010): el modelo de 11 km sin las features uso_*.
                 Separa lo que aporta el cuadro chico de lo que aporta el
                 uso de suelo de WorldCover.
  submuestreo    (WF_RES=025): el modelo de 27 km entrenado como el de
                 11 km (QuantileDMatrix por anios y solo FRAC_NEGATIVOS de
                 los negativos). Mide cuanto cuesta ese atajo de memoria.

Mismos parametros, split y early stopping que train.py. Se evalua en test
(2024-2025) contra el modelo guardado de la grilla, sobre la misma pregunta
(foco manana en el cuadro de la grilla). No pisa nada: escribe
outputs/tables/g{res}/ablacion_{control}.{md,json}.

    WF_RES=010 uv run python src/ablacion.py sin-uso-suelo
    WF_RES=025 uv run python src/ablacion.py submuestreo
"""
import json
import sys

import pyarrow.parquet as pq
import xgboost as xgb

import config as C
import train as T


def entrenar(feats, frac_negativos):
    dtr = xgb.QuantileDMatrix(T.PorAnios(C.TRAIN_YEARS, feats, frac_negativos))
    dva = xgb.QuantileDMatrix(T.PorAnios(C.VALID_YEARS, feats), ref=dtr)
    b = xgb.train(T.PARAMS, dtr, num_boost_round=3000, evals=[(dva, "valid")],
                  early_stopping_rounds=100, verbose_eval=200)
    return b[: b.best_iteration + 1], int(b.best_iteration)


def main(control):
    todas = [c for c in pq.read_schema(C.DATASET).names if c not in T.NO_FEATURES]
    if control == "sin-uso-suelo" and C.GRID_USO_SUELO:
        feats, nombre = [c for c in todas if not c.startswith("uso_")], "sin uso de suelo"
    elif control == "submuestreo" and not C.GRID_USO_SUELO:
        feats, nombre = todas, f"con {T.FRAC_NEGATIVOS:.0%} de los negativos"
    else:
        raise SystemExit(__doc__)
    bst, mejor = entrenar(feats, T.FRAC_NEGATIVOS)
    guardado = xgb.Booster()
    guardado.load_model(C.MODEL_PATH)
    test, p, _ = T.predecir_por_anios(bst, C.TEST_YEARS, feats)
    _, p_ref, _ = T.predecir_por_anios(guardado, C.TEST_YEARS, guardado.feature_names)

    res = {"modelo de train.py": T.metricas(test["y"], p_ref), f"modelo {nombre}": T.metricas(test["y"], p),
           "persistencia 7d": T.metricas(test["y"], test["focos_7d"].fillna(0), prob=False)}
    salida = {"resolucion": C.RES, "control": control, "test": C.TEST_YEARS, "frac_negativos": T.FRAC_NEGATIVOS,
              "mejor_iteracion": mejor, "features": feats, "metricas": res}
    base = C.OUT_TAB / f"ablacion_{control}"
    base.with_suffix(".json").write_text(json.dumps(salida, indent=2, ensure_ascii=False))
    texto = T.tabla_md({f"test 2024-25 (cuadro de {C.GRID_KM} km)": res}) + "\n"
    base.with_suffix(".md").write_text(texto)
    print(texto)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
