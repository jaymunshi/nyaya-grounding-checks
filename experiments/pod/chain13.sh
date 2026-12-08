#!/bin/bash
# After chain12: finance benchmark rerun (fin70v2) on newer small models + 27B, then judges and scores.
W=/workspace/nyaya; L=$W/logs/chain.log; cd $W/code
export HF_HOME=/workspace/hf; PY=$W/venv/bin/python
clean_gpu() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 $p; done; sleep 5; }
stage() { local n=$1 t=$2 m=$3; shift 3
  clean_gpu; echo "$(date +%H:%M:%S) stage $n start" >> $L
  timeout $t "$@" > $W/logs/$n.nohup 2>&1
  grep -q "$m" $W/logs/$n.nohup && echo "$(date +%H:%M:%S) $n ok" >> $L || echo "$(date +%H:%M:%S) FAIL $n" >> $L
}
while pgrep -f "^bash chain1[0124].sh" >/dev/null; do sleep 30; done
for m in 0.8B 2B 4B 9B; do
  NYAYA_BF16=1 stage fin_gen_$m 2h FIN_GEN_DONE env NYAYA_BF16=1 $PY fin70v2.py --phase gen --model Qwen/Qwen3.5-$m --batch 16
done
stage fin_gen_35bA3b 3h FIN_GEN_DONE $PY fin70v2.py --phase gen --model Qwen/Qwen3.6-35B-A3B --batch 8
stage fin_gen_27b 3h FIN_GEN_DONE $PY fin70v2.py --phase gen --model /workspace/nyaya/models/qwen38-27b --batch 8
stage fin_judge 7h FIN_JUDGE_DONE $PY fin70v2.py --phase judge
stage fin_score 15m FIN_SCORE_DONE $PY fin70v2.py --phase score
clean_gpu; echo "$(date +%H:%M:%S) CHAIN13_DONE" >> $L
