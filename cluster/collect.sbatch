#!/bin/bash
# sbatch collect.sbatch demos 900 so101_demos_v2 | verif 1000 so101_verif
#SBATCH -J so101-collect -t 0:30:00 --gres=gpu:v100:1 -c 10
#SBATCH -o logs/%x-%j.out
set -euo pipefail
source "${WS:?задайте рабочий каталог}/cluster/env.sh"
export OMP_NUM_THREADS=1
cd $WS/cluster; D=$WS/data/${3:-so101_$1}
rm -rf ${D}_parts
python collect.py $1 $2 --workers 10 --out $D 2>&1 | grep -vE "mp4|Map:|^$"
python view.py $D $WS/logs/view_$(basename $D).jpg 2>/dev/null
echo COLLECT_OK $1
