#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/.npm-global/bin:$PATH"

if [ ! -f "$DIR/配置/复习选项.json" ]; then
  python3 "$DIR/src/setup_ai.py"
fi

exec python3 "$DIR/src/launch.py" "$@"
