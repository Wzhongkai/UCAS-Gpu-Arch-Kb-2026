#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/.npm-global/bin:$PATH"
export GPU_KB_USE_GPU="${GPU_KB_USE_GPU:-auto}"
export GPU_KB_PROC_MODE="${GPU_KB_PROC_MODE:-auto}"
export GPU_KB_CALC_TOOL=0
export LLAMA_ARG_CACHE_RAM=0
echo "[GPU知识库 · 跨平台 RAG+流程验算增强版 ($(uname -m))]"
exec python3 "$DIR/src/rag_server.py" "$@"
