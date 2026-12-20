#!/usr/bin/env bash
# Employee Knowledge Assistant - one-command launcher for macOS / Linux.
# Usage: ./run.sh   (first run installs everything, then opens the app)
set -euo pipefail
cd "$(dirname "$0")"

PY=""
for candidate in python3.12 python3.11 python3.13 python3.10 python3 python; do
  if command -v "$candidate" >/dev/null 2>&1 && \
     "$candidate" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)' 2>/dev/null; then
    PY="$candidate"
    break
  fi
done

if [ -z "$PY" ]; then
  echo "Python 3.10-3.13 was not found."
  echo "  macOS:  brew install python@3.12"
  echo "  Ubuntu: sudo apt install python3 python3-venv"
  exit 1
fi

exec "$PY" run.py "$@"
