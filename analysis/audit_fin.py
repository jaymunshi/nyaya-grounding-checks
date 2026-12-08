import json, sys, numpy as np
recs=[json.loads(l) for l in open(sys.argv[1],encoding="utf-8")]
for r in recs: r["v"]=(float(r["p_clean"])<0.5) or (float(r["p_grounded"])<0.5)
rng=np.random.default_rng(7)
ARMS=("A_plain","B_rules","C_labels","D_enforce")
for m in sorted({r["model"] for r in recs}):
    per={}; n={}
    for arm in ARMS:
        d={}
        for r in recs:
            if r["model"]==m and r["arm"]==arm: d.setdefault(r["i"],[]).append(r["v"])
        per[arm]=np.array([np.mean(d[i]) for i in sorted(d)]); n[arm]=sum(len(v) for v in d.values())
    viol=" / ".join(f"{100*per[a].mean():.1f}" for a in ARMS)
    out=[]
    for a,b in (("B_rules","A_plain"),("D_enforce","C_labels"),("C_labels","B_rules"),("D_enforce","B_rules")):
        x=per[a]-per[b]; bs=[x[rng.choice(len(x),len(x))].mean() for _ in range(2000)]
        out.append(f"{a[0]}-{b[0]} {100*x.mean():+.1f} [{100*np.percentile(bs,2.5):+.1f},{100*np.percentile(bs,97.5):+.1f}]")
    bl=[r for r in recs if r["model"]==m and r["arm"]=="D_enforce"]
    print(f"{m:36s} n={n['A_plain']} {viol} | blocked {100*np.mean([bool(r.get('blocked')) for r in bl]):.1f} | "+" | ".join(out))
