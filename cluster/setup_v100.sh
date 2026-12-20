#!/bin/bash
# Надстройка над env: torch cu126 (есть ядра для V100). Включается: source env.sh v100
set -euo pipefail
source "$(dirname "$0")/env.sh"
[ -d $WS/env_v100 ] || python -m venv --system-site-packages $WS/env_v100
source $WS/env_v100/bin/activate
nice uv pip install --python $WS/env_v100/bin/python "torch==2.14.1" "torchvision==0.29.1" --index-url https://download.pytorch.org/whl/cu126
python -c "import torch,torchvision;print(torch.__version__,torch.cuda.get_arch_list())"
echo V100_OK
