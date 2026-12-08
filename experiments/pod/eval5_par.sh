#!/bin/bash
# Two eval5 workers sharing the A40 (each ~20 GB), then merge their shard files into eval5.jsonl (deduplicated by id).
W=/workspace/nyaya; PY=$W/venv/bin/python; cd $W/code
$PY backfill_never_single.py > $W/logs/backfill.nohup 2>&1   # first 150 records predate never_single
$PY eval5.py --resume --shard 0/2 > $W/logs/eval5_s0.nohup 2>&1 &
sleep 120   # stagger model loading
$PY eval5.py --resume --shard 1/2 > $W/logs/eval5_s1.nohup 2>&1 &
wait
$PY - <<'PYEOF'
import json, os
out = "/workspace/nyaya/out/eval5.jsonl"
recs, seen = [], set()
for f in (out, out + ".s0", out + ".s1"):
    if os.path.exists(f):
        for l in open(f):
            r = json.loads(l)
            if r["id"] not in seen:
                seen.add(r["id"]); recs.append(r)
open(out, "w").write("".join(json.dumps(r) + "\n" for r in recs))
print("merged", len(recs))
PYEOF
grep -q EVAL5_GEN_DONE $W/logs/eval5_s0.nohup && grep -q EVAL5_GEN_DONE $W/logs/eval5_s1.nohup && echo EVAL5_GEN_DONE
