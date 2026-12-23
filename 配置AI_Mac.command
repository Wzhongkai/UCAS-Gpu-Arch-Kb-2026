#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

# Include common Homebrew / npm / local paths for Apple Silicon & Intel Mac
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/.npm-global/bin:$PATH"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[错误] 未找到 python3。macOS 请运行 xcode-select --install 或 brew install python3。"
  read -r -p "按回车退出..." _ || true
  exit 1
fi

python3 "$DIR/src/setup_ai.py" "$@"

if [ $# -eq 0 ]; then
  echo ""
  read -r -p "配置完成，按回车关闭窗口..." _ || true
fi
