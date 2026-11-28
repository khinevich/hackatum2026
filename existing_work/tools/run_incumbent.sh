#!/bin/bash
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
python_bin=${PYTHON:-"$root/.venv/bin/python"}
exec "$python_bin" "$root/tools/run_incumbent.py" "$@"
