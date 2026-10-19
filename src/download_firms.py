"""
download_firms.py
=====================================================================
Baja los focos de calor de NASA FIRMS: un CSV anual para toda Bolivia
(archivo publico por pais, sin MAP_KEY). Se guardan tal cual en
data/raw/firms/; el filtrado a Santa Cruz pasa en build_dataset.py.

    uv run python src/download_firms.py            # todos los anios de config.YEARS
    uv run python src/download_firms.py 2024 2025  # solo esos anios
"""
import sys

import config as C
from descargas import descargar


def ruta(year: int):
    return C.FIRMS_DIR / f"{C.FIRMS_SOURCE}_{year}_Bolivia.csv"


def main(years):
    for y in years:
        destino = ruta(y)
        if destino.exists():
            print(f"ya existe {destino.name}")
            continue
        url = C.FIRMS_URL.format(source=C.FIRMS_SOURCE, year=y)
        print(f"bajando {url}")
        descargar(url, destino)
        print(f"ok {destino.name} ({destino.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    years = [int(a) for a in sys.argv[1:]] or C.YEARS
    main(years)
