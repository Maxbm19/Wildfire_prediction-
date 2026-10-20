"""
download_boundary.py
=====================================================================
Baja los limites departamentales de Bolivia (geoBoundaries ADM1,
dominio publico). De ahi se usa el poligono de Santa Cruz para
filtrar focos y elegir las celdas de la grilla.

    uv run python src/download_boundary.py
"""
import config as C
from descargas import descargar


def main():
    if C.BOUNDARY_GEOJSON.exists():
        print(f"ya existe {C.BOUNDARY_GEOJSON.name}")
        return
    descargar(C.BOUNDARY_URL, C.BOUNDARY_GEOJSON)
    print(f"ok {C.BOUNDARY_GEOJSON.name}")


if __name__ == "__main__":
    main()
