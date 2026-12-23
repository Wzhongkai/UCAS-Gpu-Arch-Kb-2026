#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
export GPU_KB_USE_GPU="${GPU_KB_USE_GPU:-auto}"
export GPU_KB_PROC_MODE="${GPU_KB_PROC_MODE:-auto}"
export GPU_KB_MULTI_AUDIT="${GPU_KB_MULTI_AUDIT:-1}"
export LLAMA_ARG_CACHE_RAM="${LLAMA_ARG_CACHE_RAM:-0}"
ARGS=()
for arg in "$@"; do
  case "$arg" in
    --cpu) export GPU_KB_USE_GPU=0 ;;
    --no-audit) export GPU_KB_MULTI_AUDIT=0 ;;
    *) ARGS+=("$arg") ;;
  esac
done
PY="python3"
[ -x "$ROOT/.venv/bin/python" ] && PY="$ROOT/.venv/bin/python"
exec "$PY" "$ROOT/src/rag_server.py" "${ARGS[@]}"
