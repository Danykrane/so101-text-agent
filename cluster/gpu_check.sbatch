#!/bin/bash
# Проверка сцены, эксперта, EGL и скорости сбора на узле с V100 (torch на ней не нужен).
#SBATCH -J so101-check -t 0:15:00 --gres=gpu:v100:1 -c 8
#SBATCH -o logs/%x-%j.out
set -euo pipefail
source "${WS:?задайте рабочий каталог}/cluster/env.sh"
hostname; nvidia-smi --query-gpu=name,driver_version --format=csv
cd $WS/cluster; OUT=$WS/logs/scene.jpg python sim.py; python test_sim.py
rm -rf $WS/data/smoke $WS/data/smoke_parts
time python collect.py verif 16 --workers 8 --out $WS/data/smoke 2>&1 | grep -v mp4
echo CHECK_OK
