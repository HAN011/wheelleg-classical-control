#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
session=$(mktemp -d "$PWD/session.XXXXXXXX")
printf '%s\n' "$session"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
exec "${R4_PYTHON:-.venv/bin/python}" -B play.py --status "$session/play-status.json" "$@"
