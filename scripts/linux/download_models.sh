#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
PY=""
if [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="python3"
elif command -v python >/dev/null 2>&1 && python -c "import sys; raise SystemExit(0 if sys.version_info[0]>=3 else 1)" >/dev/null 2>&1; then
  PY="python"
else
  echo "[提示] 未检测到 Python 3，请先安装 Python 3.9+。" >&2
  exit 1
fi
exec "$PY" "$ROOT/src/download_models.py" "$@"
