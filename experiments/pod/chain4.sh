#!/bin/bash
# Smaller backbone: same probe recipe on Qwen3-1.7B (bf16, 28 layers). Runs after chain3.
W=/workspace/nyaya; L=$W/logs/chain.log; cd $W/code
until grep -q "CHAIN3_DONE" $L; do sleep 30; done
echo "$(date +%H:%M:%S) stage small-backbone start" >> $L
. $W/venv/bin/activate; export HF_HOME=/workspace/hf NYAYA_MODEL=Qwen/Qwen3-1.7B NYAYA_BF16=1
{ python extract.py --split train --n 1500 --layers 7,14,21,28 --out $W/out/hs17_train.npz &&
  python extract.py --split test --n 600 --layers 7,14,21,28 --out $W/out/hs17_test.npz &&
  python train_heads.py --train $W/out/hs17_train.npz --test $W/out/hs17_test.npz --out $W/out/heads17.json; } > $W/logs/small.nohup 2>&1
grep -q '"gate"' $W/logs/small.nohup && echo "$(date +%H:%M:%S) small-backbone ok" >> $L || echo "$(date +%H:%M:%S) FAIL small-backbone" >> $L
echo "$(date +%H:%M:%S) CHAIN4_DONE" >> $L
