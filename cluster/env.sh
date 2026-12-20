# Общее окружение: WS=/ваш/рабочий/каталог source env.sh. Все лежит в нем, ~ не засоряем.
export WS=${WS:?задайте WS, рабочий каталог на кластере}
export CONDA_PKGS_DIRS=$WS/cache/conda PIP_CACHE_DIR=$WS/cache/pip UV_CACHE_DIR=$WS/cache/uv
export HF_HOME=$WS/cache/hf HF_LEROBOT_HOME=$WS/data/lerobot TORCH_HOME=$WS/cache/torch
export MPLCONFIGDIR=$WS/cache/mpl MUJOCO_GL=egl PYTHONPATH=$WS/cluster WANDB_MODE=disabled HF_HUB_DISABLE_TELEMETRY=1
module load python/miniconda 2>/dev/null
if [ -d $WS/env ]; then source activate $WS/env; fi
# V100: torch из основного окружения на ней не работает (нет sm_70)
if [ "${1:-}" = v100 ]; then source $WS/env_v100/bin/activate; fi
export SVT_LOG=1 AV_LOG_LEVEL=error
