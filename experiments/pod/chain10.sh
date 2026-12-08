#!/bin/bash
# After chain9: Gate 1 query head, then fusion/judge arms, then Kev-27B baseline. Timeouts + clean GPU per stage.
W=/workspace/nyaya; L=$W/logs/chain.log; cd $W/code
export HF_HOME=/workspace/hf
PY=$W/venv/bin/python
clean_gpu() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 $p; done; sleep 5; }
stage() { # name timeout marker cmd...
  local n=$1 t=$2 m=$3; shift 3
  clean_gpu; echo "$(date +%H:%M:%S) stage $n start" >> $L
  timeout $t "$@" > $W/logs/$n.nohup 2>&1
  grep -q "$m" $W/logs/$n.nohup && echo "$(date +%H:%M:%S) $n ok" >> $L || echo "$(date +%H:%M:%S) FAIL $n" >> $L
}
while kill -0 11996 2>/dev/null; do sleep 30; done
stage verify600b 40m VERIFY600_DONE $PY verify600.py
stage query_gate 75m QUERY_GATE_DONE $PY query_gate.py
if [ -s $W/out/query_gate_head.npz ] && [ "$(wc -l < $W/out/eval4.jsonl 2>/dev/null)" = "150" ]; then
  stage eval5 7h EVAL5_GEN_DONE $PY eval5.py
  stage eval5_score 30m EVAL4_SCORE_DONE $PY eval4_score.py --inp $W/out/eval5.jsonl --out $W/out/eval5_scores.json \
    --arms never,always,selftag,heads,judge,fusion,judge_fusion,fusion_prev,judge_fusion_prev
else echo "$(date +%H:%M:%S) SKIP eval5 (missing query head or eval4.jsonl)" >> $L; fi
stage kev600 90m KEV600_DONE $PY kev600.py
clean_gpu; echo "$(date +%H:%M:%S) CHAIN10_DONE" >> $L
