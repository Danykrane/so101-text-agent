#!/bin/bash
# sbatch verifier.sbatch <вариант> [зерен] [эпох]: одна модель на задачу, чтобы влезть в 30 минут очереди test
#SBATCH -J so101-verif -t 0:30:00 --gres=gpu:v100:1 -c 4
#SBATCH -o logs/%x-%j.out
set -euo pipefail
source "${WS:?задайте рабочий каталог}/cluster/env.sh" v100
cd $WS/cluster
python -W ignore verifier.py train --data $WS/data/so101_verif/small.npz --real $WS/data/real --out $WS/runs/verifier/$1 --variants $1 --seeds ${2:-1} --epochs ${3:-10}
