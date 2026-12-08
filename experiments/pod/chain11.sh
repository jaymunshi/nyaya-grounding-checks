#!/bin/bash
# After chain10: extend eval4/eval5 to every unique test prompt, rescore, second judge.
W=/workspace/nyaya; L=$W/logs/chain.log; cd $W/code
export HF_HOME=/workspace/hf
PY=$W/venv/bin/python
clean_gpu() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 $p; done; sleep 5; }
stage() { local n=$1 t=$2 m=$3; shift 3
  clean_gpu; echo "$(date +%H:%M:%S) stage $n start" >> $L
  timeout $t "$@" > $W/logs/$n.nohup 2>&1
  grep -q "$m" $W/logs/$n.nohup && echo "$(date +%H:%M:%S) $n ok" >> $L || echo "$(date +%H:%M:%S) FAIL $n" >> $L
}
while pgrep -f "bash chain10.sh" >/dev/null; do sleep 30; done
stage eval4_all 7h EVAL4_GEN_DONE $PY eval4.py --n 0 --batch 8 --resume
stage eval4_all_score 40m EVAL4_SCORE_DONE $PY eval4_score.py --out $W/out/eval4_all_scores.json
stage eval5_all 9h EVAL5_GEN_DONE bash eval5_par.sh
stage eval5_all_score 40m EVAL4_SCORE_DONE $PY eval4_score.py --inp $W/out/eval5.jsonl --out $W/out/eval5_all_scores.json --arms never,always,selftag,heads,judge,fusion,judge_fusion,fusion_prev,judge_fusion_prev,never_single
stage judge2 3h JUDGE2_DONE $PY judge2.py
clean_gpu; echo "$(date +%H:%M:%S) CHAIN11_DONE" >> $L
