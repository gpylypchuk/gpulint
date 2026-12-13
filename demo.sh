#!/usr/bin/env bash
# GPULint — demo de punta a punta.
# Uso (desde la raíz del repo wetboys):
#   bash demo.sh            # instala, corre tests y todas las demos
#   bash demo.sh --rapido   # solo Monte Carlo y dinámica molecular (sin el corazón, que la primera vez tarda minutos)
#   bash demo.sh --sin-tests
set -uo pipefail

RAPIDO=0; TESTS=1
for a in "$@"; do
  case "$a" in
    --rapido) RAPIDO=1 ;;
    --sin-tests) TESTS=0 ;;
    -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
    *) echo "Opción desconocida: $a"; exit 2 ;;
  esac
done

VERDE=$'\e[32m'; ROJO=$'\e[31m'; CIAN=$'\e[36m'; NEGRITA=$'\e[1m'; FIN=$'\e[0m'
[ -t 1 ] || { VERDE=""; ROJO=""; CIAN=""; NEGRITA=""; FIN=""; }
titulo() { echo; echo "${NEGRITA}${CIAN}== $* ==${FIN}"; }
ok()     { echo "${VERDE}✓ $*${FIN}"; }
mal()    { echo "${ROJO}✗ $*${FIN}"; }

cd "$(dirname "$0")"
[ -f requirements.txt ] && [ -d gpulint ] || { mal "Corré este script desde la raíz del repo wetboys."; exit 1; }
export PYTHONUTF8=1

titulo "1. Entorno"
PY=""
for c in python3.12 python3; do command -v "$c" >/dev/null 2>&1 && { PY="$c"; break; }; done
[ -n "$PY" ] || { mal "No encontré Python 3 (se recomienda 3.12)."; exit 1; }
ok "Python: $($PY --version)"

HAY_GPU=0
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  HAY_GPU=1; ok "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
else
  echo "Sin GPU NVIDIA: se instalan y corren los tests de CPU; las demos del CLI se saltean."
fi

if [ ! -d .venv ]; then
  echo "Creando entorno virtual .venv ..."
  "$PY" -m venv .venv || { mal "No se pudo crear el venv."; exit 1; }
fi
source .venv/bin/activate
echo "Instalando dependencias (la primera vez baja PyTorch, ~2,5 GB) ..."
pip install -q --upgrade pip >/dev/null
pip install -q -r requirements.txt || { mal "Falló pip install -r requirements.txt"; exit 1; }
ok "Dependencias instaladas"

if [ "$HAY_GPU" = 1 ]; then
  python check_triton.py && ok "Triton funciona en la GPU" || { mal "check_triton.py falló"; exit 1; }
fi

if [ "$TESTS" = 1 ]; then
  titulo "2. Tests"
  python -m pytest -q && ok "Tests en verde" || mal "Algún test falló (ver arriba)"
fi

[ "$HAY_GPU" = 1 ] || { echo; echo "Fin: sin GPU no se pueden correr las demos del CLI."; exit 0; }

LOCK=""; command -v flock >/dev/null 2>&1 && LOCK="flock /tmp/gpu.lock"
TOTAL=0; BIEN=0
demo() {
  local desc="$1" esperado="$2"; shift 2
  titulo "$desc"
  echo "\$ python -m gpulint $*"
  $LOCK python -m gpulint "$@"; local rc=$?
  TOTAL=$((TOTAL+1))
  if [ "$rc" = "$esperado" ]; then
    BIEN=$((BIEN+1)); ok "Resultado esperado (código $rc)"
  else
    mal "Se esperaba código $esperado y salió $rc"
  fi
}

demo "3a. Monte Carlo · bug de Itô (pasa el test clásico, GPULint lo detecta)" 1 check bug:ito --dominio mc
demo "3b. Monte Carlo · código correcto (sin falsas alarmas)"                 0 check fp32 --dominio mc
demo "3c. Dinámica molecular · ε mal copiado un 0,5 %"                         1 check bug:eps --dominio md
demo "3d. Dinámica molecular · código correcto"                                0 check fp32 --dominio md

if [ "$RAPIDO" = 0 ]; then
  echo; echo "Corazón simulado: la primera vez arma la referencia (30 corridas fp32 + 30 fp64), puede tardar varios minutos."
  demo "3e. Corazón · número mal copiado (pasa el test clásico, GPULint lo detecta)" 1 check bug:eps0
  demo "3f. Corazón · código correcto"                                               0 check fp32
  titulo "3g. Búsqueda: la versión más rápida que sigue siendo correcta"
  $LOCK python -m gpulint search
fi

titulo "Resumen"
if [ "$BIEN" = "$TOTAL" ]; then
  ok "$BIEN de $TOTAL demos dieron el resultado esperado"
else
  mal "$BIEN de $TOTAL demos dieron el resultado esperado"
fi
echo "Resultados completos: RESULTS.md · gráficos y videos: figures/"
