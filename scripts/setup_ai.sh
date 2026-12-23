#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$DIR"
exec python3 "$DIR/src/setup_ai.py" "$@"
