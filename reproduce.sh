#!/usr/bin/env bash
# Rebuilds every reported result from the saved predictions and checks the numbers.
# Needs: git, internet (official data, PyPI), Python 3.10 to 3.13. No GPU.
# Choose another interpreter with: PYTHON=python3.11 bash reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
"$PYTHON" -c 'import sys; v = sys.version_info[:2]; sys.exit(0 if (3, 10) <= v <= (3, 13) else f"Python 3.10 to 3.13 is needed, found {v[0]}.{v[1]}")'
[ -d .venv ] || "$PYTHON" -m venv .venv
.venv/bin/python -m pip install -q -r requirements.txt
.venv/bin/python -m src.evaluate
.venv/bin/python -m src.check
