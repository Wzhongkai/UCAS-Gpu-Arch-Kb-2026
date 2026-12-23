#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

# Support both Apple Silicon (/opt/homebrew/bin) and Intel Mac (/usr/local/bin)
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/.npm-global/bin:$PATH"

echo "================================================================"
echo "  GPU 架构与编程知识库 · macOS 启动脚本 ($(uname -m))"
echo "================================================================"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[错误] 未找到 python3。请先运行: xcode-select --install 或 brew install python3"
  read -r -p "按回车退出..." _ || true
  exit 1
fi

if [ ! -f "$DIR/配置/复习选项.json" ]; then
  echo "[首次启动] 正在运行 AI 初始化配置（Antigravity / Codex 二选一）..."
  python3 "$DIR/src/setup_ai.py"
fi

if [ ! -x "$DIR/models/runtime/llama-server" ] && ! command -v llama-server >/dev/null 2>&1; then
  echo "[提示] 未检测到 macOS 版 llama-server（离线 4B/8B 兜底需要；使用 agy / codex / DeepSeek 在线模型不受影响）。"
  echo "      如需在 Mac 上离线运行 Qwen3 4B/8B，请在终端执行: brew install llama.cpp"
  echo ""
fi

echo "[启动] 正在启动本地服务并打开浏览器，请勿关闭此终端窗口（按 Ctrl+C 退出）..."
python3 "$DIR/src/launch.py" "$@"
