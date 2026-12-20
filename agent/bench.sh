#!/bin/bash
# Полный замер, около 30 минут. Запуск: agent/bench.sh, таблица: .venv/bin/python -m agent.bench table docs/bench/*.json
set -e
cd "$(dirname "$0")/.."
run() { "${PYTHON:-.venv/bin/python}" -m agent.bench run "$@"; }
d=docs/bench
run 40 50 $d/main40.json миска,угол,мандарин
run 40 20 $d/trouble40.json сдвинули,отняли,уронил,"миску переставили","угол заняли",кот
run 40 20 $d/chain40.json "сложи все","два предмета","вторая фраза","полный круг","помеха в цепочке","в непустую миску","тесная миска",щелчок
run 20 20 $d/main20.json миска,угол
run 60 20 $d/main60.json миска,угол
