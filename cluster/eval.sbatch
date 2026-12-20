#!/bin/bash
# sbatch eval.sbatch <имя прогона> [контрольная точка]: политика на 100 сценах без помех и по 50 со сдвигом и падением
#SBATCH -J so101-eval -t 0:30:00 --gres=gpu:v100:1 -c 8
#SBATCH -o logs/%x-%j.out
set -euo pipefail
source "${WS:?задайте рабочий каталог}/cluster/env.sh" v100
export OMP_NUM_THREADS=1
cd $WS/cluster; K=${2:-last}; C=$(readlink -f $WS/runs/$1/checkpoints/$K)/pretrained_model; O=$WS/runs/eval/$1_$(basename $(dirname $C))
mkdir -p $WS/runs/eval
python eval_policy.py --ckpt $C -n 100 --workers 7 --video ${O}.mp4 --out $O.json
for d in shift drop; do python eval_policy.py --ckpt $C -n 50 --workers 7 --disturb $d --out ${O}_$d.json; done
echo EVAL_OK
