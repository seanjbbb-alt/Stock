#!/usr/bin/env bash
# QuantSignal launcher (macOS / Linux). First run installs everything into .venv
# (a few minutes); later runs start in seconds. Opens http://localhost:8501
set -euo pipefail
cd "$(dirname "$0")"

PY="$(command -v python3 || command -v python || true)"
if [ -z "$PY" ]; then
  echo "Python 3.10+ is required. Install it from https://www.python.org/downloads/ and run this again."
  exit 1
fi
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
  echo "Python 3.10 or newer is required (found $("$PY" --version 2>&1))."
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "First run: creating a private Python environment in .venv ..."
  "$PY" -m venv .venv
fi
# Reinstall only when requirements.txt changes.
STAMP=".venv/.requirements.sha"
HASH="$(.venv/bin/python -c 'import hashlib;print(hashlib.sha256(open("requirements.txt","rb").read()).hexdigest())')"
if [ ! -f "$STAMP" ] || [ "$(cat "$STAMP")" != "$HASH" ]; then
  echo "Installing dependencies (one time, a few minutes) ..."
  .venv/bin/python -m pip install --upgrade pip >/dev/null
  .venv/bin/python -m pip install -r requirements.txt
  .venv/bin/python -m pip install --no-deps -e . >/dev/null
  echo "$HASH" > "$STAMP"
fi
[ -f .env ] || cp .env.example .env

echo "Starting QuantSignal ..."
exec .venv/bin/python -m quantsignal.launch
