#!/bin/bash
# Pod setup for the Nyāya fusion runs. Idempotent. Everything lives on the /workspace volume.
set -euo pipefail
W=/workspace/nyaya
mkdir -p $W/{models,data,out,logs}
export HF_HOME=/workspace/hf
cd $W

[ -d venv ] || python3 -m venv --system-site-packages venv   # reuse the template's torch 2.8
. venv/bin/activate
pip install -q --upgrade pip
pip install -q -U "transformers>=4.57" accelerate bitsandbytes datasets scikit-learn numpy huggingface_hub
# Fast kernels for Gated DeltaNet; transformers falls back to slow torch code without them.
pip install -q flash-linear-attention || echo "WARN: fla not installed"
pip install -q causal-conv1d || echo "WARN: causal-conv1d not built (CUDA mismatch), torch fallback for the conv"

python - <<'EOF'
import torch, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("transformers", transformers.__version__)
EOF

# 21 GB 4-bit checkpoint (compressed-tensors). The bf16 original is 55.6 GB and does not fit the volume.
python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3.8-27B', local_dir='$W/models/qwen38-27b', max_workers=8)"
python -c "from datasets import load_dataset; load_dataset('wandb/RAGTruth-processed')"
echo SETUP_DONE
