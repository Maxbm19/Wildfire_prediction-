"""
uso_suelo.py
=====================================================================
Uso de suelo por celda, a partir de ESA WorldCover 2021 (10 m): la
fraccion de cada celda cubierta por bosque, arbustal, pastizal, cultivo,
etc. Es una feature estatica con detalle real a cualquier escala (a
diferencia del clima de POWER, que en los cuadros chicos se interpola).

WorldCover viene en mosaicos de 3 x 3 grados (COG en el bucket publico
de AWS, sin key). De cada uno se baja solo la vista reducida x8 (~75 m):
para fracciones en cuadros de 11 km sobra y son ~MB en vez de ~GB.

Ojo: el mapa es de 2021, dentro del periodo de entrenamiento (2012-2021).
Para el test (2024-2025) es informacion pasada; en train el modelo ve un
mapa que ya refleja parte de los desmontes y quemas de esos anios.

    uv run python src/uso_suelo.py              # baja los mosaicos que cubren BBOX
    uv run python src/uso_suelo.py S18W063      # uno solo
"""
import sys

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine

import config as C

_GDAL = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
             GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="5")


def mosaicos():
    """Nombres de los mosaicos de 3 grados (esquina inferior izquierda) que cubren BBOX."""
    lat_min, lat_max, lon_min, lon_max = C.BBOX
    lats = range(int(np.floor(lat_min / 3)) * 3, int(np.ceil(lat_max / 3)) * 3, 3)
    lons = range(int(np.floor(lon_min / 3)) * 3, int(np.ceil(lon_max / 3)) * 3, 3)
    return [f"{'S' if la < 0 else 'N'}{abs(la):02d}{'W' if lo < 0 else 'E'}{abs(lo):03d}"
            for la in lats for lo in lons]


def ruta(tile):
    return C.WORLDCOVER_DIR / f"worldcover_2021_{tile}_x{C.WORLDCOVER_REDUCCION}.tif"


def bajar(tile):
    destino = ruta(tile)
    if destino.exists():
        print(f"ya existe {destino.name}")
        return destino
    destino.parent.mkdir(parents=True, exist_ok=True)
    k = C.WORLDCOVER_REDUCCION
    with rasterio.Env(**_GDAL), rasterio.open("/vsicurl/" + C.WORLDCOVER_URL.format(tile=tile)) as ds:
        # con out_shape = tamano/k GDAL lee la vista reducida (overview) del COG
        a = ds.read(1, out_shape=(ds.height // k, ds.width // k))
        perfil = dict(driver="GTiff", dtype="uint8", count=1, width=a.shape[1], height=a.shape[0],
                      crs=ds.crs, transform=ds.transform * Affine.scale(k), nodata=0,
                      compress="deflate", tiled=True)
    tmp = destino.with_suffix(".part.tif")
    with rasterio.open(tmp, "w", **perfil) as out:
        out.write(a, 1)
    tmp.replace(destino)
    print(f"ok {destino.name} {a.shape}")
    return destino


def fracciones(celdas, dlat, dlon):
    """Fraccion de cada celda cubierta por cada clase de WORLDCOVER_CLASES
    (sobre los pixeles con dato; NaN si la celda no tiene ninguno). Cada
    pixel va a la celda que contiene su centro."""
    lat0, lon0 = celdas["lat"].min(), celdas["lon"].min()
    ci = np.round((celdas["lat"].to_numpy() - lat0) / dlat).astype(int)
    cj = np.round((celdas["lon"].to_numpy() - lon0) / dlon).astype(int)
    grilla = np.full((ci.max() + 1, cj.max() + 1), -1)    # (fila, columna) -> cell_id
    grilla[ci, cj] = celdas["cell_id"].to_numpy()
    n_celdas = int(celdas["cell_id"].max()) + 1
    cuenta = np.zeros(n_celdas * 256, dtype=np.int64)
    for tile in mosaicos():
        with rasterio.open(ruta(tile)) as ds:
            a, t = ds.read(1), ds.transform
        plat = t.f + t.e * (np.arange(a.shape[0]) + 0.5)    # centros de pixel
        plon = t.c + t.a * (np.arange(a.shape[1]) + 0.5)
        i = np.round((plat - lat0) / dlat).astype(int)
        j = np.round((plon - lon0) / dlon).astype(int)
        fi, fj = (i >= 0) & (i < grilla.shape[0]), (j >= 0) & (j < grilla.shape[1])
        if not fi.any() or not fj.any():
            continue
        a = a[np.ix_(fi, fj)]
        cid = grilla[np.ix_(i[fi], j[fj])]
        ok = (a > 0) & (cid >= 0)
        cuenta += np.bincount(cid[ok] * 256 + a[ok], minlength=n_celdas * 256)
    cuenta = cuenta.reshape(n_celdas, 256)
    total = cuenta.sum(axis=1)
    out = pd.DataFrame({"cell_id": np.arange(n_celdas)})
    with np.errstate(invalid="ignore", divide="ignore"):
        for codigo, nombre in C.WORLDCOVER_CLASES.items():
            out[nombre] = np.where(total > 0, cuenta[:, codigo] / total, np.nan).astype("float32")
    return celdas[["cell_id"]].merge(out, on="cell_id", how="left")


def main(tiles):
    for tile in tiles:
        bajar(tile)


if __name__ == "__main__":
    main(sys.argv[1:] or mosaicos())
