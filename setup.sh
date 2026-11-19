#!/usr/bin/env bash
# Builds everything this repo needs that is not in git: the Python environment, this package and the model weights.
# Safe to re-run: the venv is reused and cached weights are not downloaded again.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON_FOR_VENV="${PYTHON_FOR_VENV:-python3.11}"

if [ "$(uname)" != "Darwin" ]; then
  echo "Core ML conversion needs macOS." >&2
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  "$PYTHON_FOR_VENV" -m venv .venv
fi
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt
# Editable install of src/moonshine_coreml, so scripts import it by name and see code changes without reinstalling.
.venv/bin/python -m pip install --quiet --no-deps --editable .

.venv/bin/python scripts/download_model.py
