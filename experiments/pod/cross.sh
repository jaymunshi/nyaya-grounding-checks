#!/bin/bash
# Cross-family replication (pre-registered in FACTS.md, 2026-10-20): temporal (§2.1) and finance (§5.9) on OLMo 2 and,
# if an HF token for the gated Gemma 3 repos is present when the OLMo runs finish, Gemma 3. Same scripts, prompts,
# seeds and judge as the Qwen runs; only the generator changes.
W=/workspace/nyaya; L=$W/logs/chain.log; cd $W/code
export HF_HOME=/workspace/hf; PY=$W/venv/bin/python
mkdir -p $W/logs $W/out
clean_gpu() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 $p; done; sleep 5; }
stage() { # name timeout marker cmd...   with an idle-GPU watchdog (0% util for 20 min after a 10 min grace -> kill)
  local n=$1 t=$2 m=$3; shift 3
  grep -q " $n ok$" $L && return 0
  clean_gpu; echo "$(date +%H:%M:%S) stage $n start" >> $L
  timeout $t "$@" > $W/logs/$n.nohup 2>&1 &
  local pid=$! idle=0
  for _ in $(seq 60); do kill -0 $pid 2>/dev/null || break; sleep 10; done   # 10 min grace for download/load
  while kill -0 $pid 2>/dev/null; do
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    if [ "${u:-0}" -eq 0 ]; then idle=$((idle + 1)); else idle=0; fi
    if [ $idle -ge 20 ]; then echo "$(date +%H:%M:%S) WATCHDOG idle GPU, killing $n" >> $L; pkill -P $pid; kill $pid; break; fi
    sleep 60
  done
  wait $pid 2>/dev/null
  grep -q "$m" $W/logs/$n.nohup && echo "$(date +%H:%M:%S) $n ok" >> $L || echo "$(date +%H:%M:%S) FAIL $n" >> $L
}
revision() { grep -q "^$1 " $W/out/revisions.txt 2>/dev/null && return 0; $PY -c "from huggingface_hub import model_info as m; print('$1', m('$1').sha)" >> $W/out/revisions.txt 2>&1; }
# Newer huggingface_hub keeps files in a shared hub/blobs store: removing a model dir leaves its blobs behind
# (filled the disk once). Delete every blob no remaining symlink points to.
prune_blobs() { ( cd $HF_HOME/hub && find . -path ./blobs -prune -o -type l -print0 | xargs -0 -r readlink -f | sort -u > /tmp/keep.txt
  find blobs -type f | while read b; do grep -qxF "$(readlink -f "$b")" /tmp/keep.txt || rm -f "$b"; done ); }
drop_cache() { grep -q " fin_gen_$(basename $1) ok$" $L || return 0; rm -rf "$HF_HOME/hub/models--$(echo $1 | sed 's#/#--#g')"; prune_blobs; }

run_model() { # hf_id bf16(1/0) fin_batch
  local id=$1 bf=$2 fb=$3 tag=$(basename $1)
  revision $id
  stage t_$tag 2h TEMPORAL_GEN_DONE env NYAYA_BF16=$bf $PY temporal_eval.py --model $id
  stage fin_gen_$tag 3h FIN_GEN_DONE env NYAYA_BF16=$bf $PY fin70v2.py --phase gen --model $id --batch $fb
  drop_cache $id
}

# Restart support: wait for a stage left running by a previous controller and record its outcome.
if [ -n "$ORPHAN_PID" ]; then
  while kill -0 $ORPHAN_PID 2>/dev/null; do sleep 20; done
  grep -q "$ORPHAN_MARK" $W/logs/$ORPHAN_NAME.nohup && echo "$(date +%H:%M:%S) $ORPHAN_NAME ok" >> $L     || echo "$(date +%H:%M:%S) FAIL $ORPHAN_NAME" >> $L
fi
echo "$(date +%H:%M:%S) CROSS start" >> $L
run_model allenai/OLMo-2-0425-1B-Instruct 1 16
run_model allenai/OLMo-2-1124-7B-Instruct 1 16
run_model allenai/OLMo-2-1124-13B-Instruct 1 16
run_model allenai/OLMo-2-0325-32B-Instruct 0 8
if [ -s $HF_HOME/token ]; then
  echo "$(date +%H:%M:%S) HF token present: running Gemma 3" >> $L
  run_model google/gemma-3-1b-it 1 16
  run_model google/gemma-3-4b-it 1 16
  run_model google/gemma-3-12b-it 1 16
  run_model google/gemma-3-27b-it 0 8
else
  echo "$(date +%H:%M:%S) no HF token: Gemma 3 skipped" >> $L
fi
# Amendment (FACTS.md, 2026-10-20, before any result): two more labs at the ~27B size.
run_model zai-org/GLM-4-32B-0414 0 8
run_model mistralai/Mistral-Small-3.1-24B-Instruct-2503 0 8
stage t_score 15m TEMPORAL_SCORE_DONE $PY temporal_eval.py --score
stage fin_judge 6h FIN_JUDGE_DONE $PY fin70v2.py --phase judge
stage fin_score 15m FIN_SCORE_DONE $PY fin70v2.py --phase score
clean_gpu; echo "$(date +%H:%M:%S) CROSS_DONE" >> $L
