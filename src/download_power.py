"""
download_power.py
=====================================================================
Baja el clima diario de NASA POWER para la grilla que cubre Santa Cruz
(endpoint regional, grilla nativa MERRA-2 de 0.5 x 0.625 grados).

Es la misma fuente que usaba Micuna (power_nasa(), community AG), pero
en vez de 3 puntos fijos trae toda la grilla. El API regional acepta
1 parametro y hasta 366 dias por request, por eso se baja un archivo
por parametro y anio.

    uv run python src/download_power.py                # todo
    uv run python src/download_power.py RH2M 2024      # un parametro/anio
"""
import sys
import time

import config as C
from descargas import descargar


def ruta(param: str, year: int):
    return C.POWER_DIR / f"{param}_{year}.csv"


def bajar(param: str, year: int, destino=None, hasta=None):
    """Baja un anio de `param`. `destino` y `hasta` (date) los usa el modo en
    vivo para el anio en curso, que se cachea aparte y se corta en hoy."""
    destino = destino or ruta(param, year)
    if destino.exists():
        print(f"ya existe {destino.name}")
        return destino
    lat_min, lat_max, lon_min, lon_max = C.BBOX
    fin = hasta.strftime("%Y%m%d") if hasta else f"{year}1231"
    params = {
        "latitude-min": lat_min, "latitude-max": lat_max,
        "longitude-min": lon_min, "longitude-max": lon_max,
        "parameters": param,
        "community": "AG",
        "start": f"{year}0101", "end": fin,
        "format": "CSV",
    }
    descargar(C.POWER_URL, destino, params=params)
    # POWER responde 200 con un JSON de error en algunos casos: validarlo
    head = destino.read_text(errors="ignore")[:2000]
    if "-BEGIN HEADER-" not in head:
        destino.unlink()
        raise RuntimeError(f"POWER devolvio un error para {param} {year}: {head[:300]}")
    print(f"ok {destino.name}")
    time.sleep(1)  # ser amables con el API (la doc advierte bloqueos)
    return destino


def main(pares):
    for param, year in pares:
        bajar(param, year)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        pares = [(sys.argv[1], int(sys.argv[2]))]
    else:
        pares = [(p, y) for p in C.POWER_PARAMS for y in C.YEARS]
    main(pares)
