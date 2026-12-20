#!/bin/bash
# ACT с нуля. Прерванную или вытесненную задачу продолжает с последней контрольной точки.
# sbatch act.sbatch <имя> [шагов] [доп. ключи lerobot-train]
#SBATCH -J so101-act -t 3:00:00 --gres=gpu:a100:1 -c 12 --requeue --open-mode=append
#SBATCH -o logs/%x-%j.out
set -euo pipefail
E=${ENVKIND:-}; N=${1:-act}; STEPS=${2:-60000}; shift 2 || true
source "${WS:?задайте рабочий каталог}/cluster/env.sh" $E
hostname; nvidia-smi --query-gpu=name --format=csv,noheader; date
R=$WS/runs/$N; L=$R/checkpoints/last/pretrained_model/train_config.json
if [ -e $L ]; then
  lerobot-train --config_path=$L --resume=true --steps=$STEPS
else
  rm -rf $R
  lerobot-train --policy.type=act --policy.push_to_hub=false --policy.device=cuda --policy.use_amp=true \
    --dataset.repo_id=local/so101_demos --dataset.root=$WS/data/${DATA:-so101_demos_v2} --dataset.image_transforms.enable=true \
    --policy.chunk_size=60 --policy.n_action_steps=20 --policy.optimizer_lr=5e-5 --policy.optimizer_lr_backbone=1e-5 \
    --batch_size=64 --num_workers=11 --steps=$STEPS --save_freq=5000 --log_freq=200 --env_eval_freq=0 \
    --output_dir=$R --job_name=$N "$@"
fi
date; echo ACT_OK $N
