#!/usr/bin/env bash
# Launch the Live Dual Tenstorrent Grayskull (196-Core) Ratatui TUI
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export ARCH_NAME="${ARCH_NAME:-grayskull}"
export TT_METAL_HOME="${TT_METAL_HOME:-/home/baruch/Downloads/1796921225_tenstorrent-grayskull-build-env_2026-12-10/repos/tt-metal}"

if [[ ! -x "./bin/tt-abio-tui-tt" ]]; then
  echo "Building Dual-Grayskull TUI (bin/tt-abio-tui-tt)..."
  make tui-tt
fi

exec ./bin/tt-abio-tui-tt "$@"
