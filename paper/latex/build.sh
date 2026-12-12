#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TECTONIC_BIN="${TECTONIC_BIN:-}"
if [[ -z "$TECTONIC_BIN" ]]; then
  if command -v tectonic >/dev/null 2>&1; then
    TECTONIC_BIN="$(command -v tectonic)"
  elif [[ -x "$HOME/.local/bin/tectonic" ]]; then
    TECTONIC_BIN="$HOME/.local/bin/tectonic"
  else
    echo "ERROR: tectonic not found in PATH or ~/.local/bin/tectonic" >&2
    exit 1
  fi
fi

echo "Using TeX engine: $TECTONIC_BIN ($("$TECTONIC_BIN" --version))"
"$TECTONIC_BIN" -X compile main.tex
"$TECTONIC_BIN" -X compile supplementary.tex
ls -lh "$SCRIPT_DIR/main.pdf" "$SCRIPT_DIR/supplementary.pdf"
