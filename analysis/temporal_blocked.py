import json, os, sys, numpy as np
for d in sys.argv[1:]:
    for f in sorted(os.listdir(d)):
        if not f.startswith("gen_"): continue
        rs=[json.loads(l) for l in open(os.path.join(d,f),encoding="utf-8")]
        m=rs[0]["model"]
        def acc(arm, blocked_wrong=False):
            x=[r for r in rs if r["arm"]==arm]
            ok=[(r["verdict_ok"] and not (blocked_wrong and r["blocked"])) for r in x]
            return 100*np.mean(ok)
        D=[r for r in rs if r["arm"]=="D_enforce"]
        bl=100*np.mean([r["blocked"] for r in D])
        bl_vok=100*np.mean([r["blocked"] and r["verdict_ok"] for r in D])
        first=100*np.mean([r["verdict_ok"] for r in D if r["attempts"]==1]) if any(r["attempts"]==1 for r in D) else float('nan')
        retried=[r for r in D if r["attempts"]>1]
        # paired bootstrap D(blocked wrong) - B over 40 cases
        def per(arm,bw):
            return np.array([np.mean([(r["verdict_ok"] and not (bw and r["blocked"])) for r in rs if r["arm"]==arm and r["id"]==i]) for i in range(40)])
        dd=per("D_enforce",True)-per("B_text",False); rng=np.random.default_rng(7)
        bs=[dd[rng.choice(40,40)].mean() for _ in range(2000)]
        print(f"{m:38s} B {acc('B_text'):5.1f} C {acc('C_tagged'):5.1f} D {acc('D_enforce'):5.1f} D_blockedwrong {acc('D_enforce',True):5.1f} blocked {bl:4.1f} (verdict ok but blocked {bl_vok:4.1f}) retried {100*len(retried)/len(D):4.1f}% | Dbw-B {100*dd.mean():+.1f} [{100*np.percentile(bs,2.5):+.1f},{100*np.percentile(bs,97.5):+.1f}]")
