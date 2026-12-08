#!/bin/bash
# Stage runner. Usage: bash run_all.sh <stage>. Stages run one at a time; each logs to /workspace/nyaya/logs.
# Cost at RTX A6000 $0.59/h. Stop the pod after each stage that ends a session.
set -euo pipefail
W=/workspace/nyaya
export HF_HOME=/workspace/hf
cd $W/code
stage=${1:?stage: setup|smoke|minicheck|extract|heads|eval4}
log=$W/logs/$stage-$(date +%m%d-%H%M).log
start=$(date +%s)
case $stage in
  setup)     bash setup.sh ;;
  smoke)     . $W/venv/bin/activate; python smoke.py ;;
  minicheck) [ -d $W/venv-mc ] || { python3 -m venv $W/venv-mc; $W/venv-mc/bin/pip install -q \
               "minicheck[llm] @ git+https://github.com/Liyan06/MiniCheck.git@main" datasets scikit-learn; }
             $W/venv-mc/bin/python minicheck_ragtruth.py ;;
  extract)   . $W/venv/bin/activate
             python extract.py --split train --n 1500 --out $W/out/hs_train.npz
             python extract.py --split test --n 600 --out $W/out/hs_test.npz ;;
  heads)     . $W/venv/bin/activate
             python train_heads.py --train $W/out/hs_train.npz --test $W/out/hs_test.npz --out $W/out/heads.json ;;
  eval4)     . $W/venv/bin/activate
             python eval4.py --n 150 --batch 8
             python eval4_score.py ;;
esac 2>&1 | tee $log
mins=$(( ($(date +%s) - start) / 60 ))
echo "STAGE $stage done in ${mins} min, approx \$$(python3 -c "print(round($mins/60*0.59,2))")" | tee -a $log
