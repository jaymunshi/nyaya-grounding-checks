#!/bin/bash
set -e
cd ~/jev
[ -d venv-bench ] || python3 -m venv venv-bench
. venv-bench/bin/activate
pip install -q --upgrade pip
pip install -q torch --index-url https://download.pytorch.org/whl/cpu
pip install -q "transformers==4.44.2" "tokenizers<0.20" datasets sentencepiece "numpy<2"
python -c "import torch,transformers,datasets;print('torch',torch.__version__,'tf',transformers.__version__)"
echo ENV_DONE
