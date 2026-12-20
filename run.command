#!/usr/bin/env bash
# SO-101: окно. Двойной клик в Finder или ./run.command
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    echo "Нет .venv. Создайте его (см. README.md):"
    echo "  python3.12 -m venv .venv"
    echo "  .venv/bin/python -m pip install -r requirements-robot.txt"
    exit 1
fi
exec .venv/bin/python app.py "$@"
