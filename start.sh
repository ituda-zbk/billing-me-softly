#!/bin/sh
# Billing me softly (Linux/macOS): pokreće aplikaciju i otvara preglednik (vidi start.py).
cd "$(dirname "$0")" || exit 1
if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3.10+ nije pronađen. Instaliraj ga (npr. sudo apt install python3 python3-venv)." >&2
  exit 1
fi
exec python3 start.py "$@"
