#!/usr/bin/env bash
# diario.sh — corrida diaria del modo sombra
# =====================================================================
# 1. predice el riesgo de hoy con los datos hasta ayer
# 2. evalua contra FIRMS los dias ya cerrados
# 3. mide el data drift de los ultimos 14 dias contra el entrenamiento
# Todo queda en data/live/diario.log. Pensado para cron/launchd (ver README),
# por eso no depende del PATH de la terminal.
set -uo pipefail
cd "$(dirname "$0")/.."
UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
mkdir -p data/live
{
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') ==="
  "$UV" run python src/predict.py || echo "!! predict.py fallo (codigo $?)"
  "$UV" run python src/evaluar_sombra.py || echo "!! evaluar_sombra.py fallo (codigo $?)"
  "$UV" run python src/drift.py || echo "!! drift.py fallo (codigo $?)"
} >> data/live/diario.log 2>&1
