#!/bin/bash
# Установка окружения. На логин-узле допустимо: только скачивание и распаковка.
# lerobot: тот же коммит, что в conda lerobot на Mac (версии 0.6.2 на PyPI нет).
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p $WS/{cache,data,runs,logs}
[ -d $WS/env ] || conda create -y -q -p $WS/env -c conda-forge --override-channels python=3.12 "ffmpeg=7" uv
source activate $WS/env
nice uv pip install "lerobot[dataset,training,smolvla] @ git+https://github.com/huggingface/lerobot@9e5ee9859480e425a97a6836bb3fee479539beb5" "mujoco==4.2.0" scikit-learn
python -c "import torch,lerobot,mujoco;print(torch.__version__,torch.version.cuda,torch.cuda.get_arch_list(),lerobot.__version__,mujoco.__version__)"
echo SETUP_OK
