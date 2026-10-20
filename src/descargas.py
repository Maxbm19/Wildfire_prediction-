"""
descargas.py
=====================================================================
Helper HTTP compartido por los scripts download_*.py: reintentos con
backoff y escritura atomica (archivo .part + rename), asi Snakemake
nunca ve un archivo a medio bajar como si estuviera completo.
"""
import os
import time
from pathlib import Path

import requests


def descargar(url: str, destino: Path, params: dict | None = None,
              intentos: int = 4, timeout: int = 300) -> Path:
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    # temporal propio de cada proceso: si dos corridas bajan el mismo archivo
    # a la vez no se pisan (el rename es atomico y gana la ultima, igual de valida)
    tmp = destino.with_name(f"{destino.name}.{os.getpid()}.part")
    for i in range(1, intentos + 1):
        try:
            with requests.get(url, params=params, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            tmp.replace(destino)
            return destino
        except requests.RequestException as e:
            if i == intentos:
                raise
            espera = 2 ** i
            print(f"  error ({e}); reintento {i}/{intentos - 1} en {espera}s")
            time.sleep(espera)
    return destino
