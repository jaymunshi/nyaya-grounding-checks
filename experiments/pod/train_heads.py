"""Train Jev-style heads (logistic probes) on the hidden states and apply the pre-registered gate.

Layer and regularisation are chosen on a dev split carved from TRAIN responses; the TEST split is
touched once, for the reported numbers. Gate (fixed before any run, 2026-10-14):
  PASS if, at the dev-chosen layer, sentence-level AUROC on test >= 0.70.
Also reported: response-level balanced accuracy (max sentence score), per task, against HHEM-2.1's
77.10 best-threshold result on the same test split.
"""
import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

GATE_AUROC = 0.70


def response_scores(rid, score, y_resp):
    agg = {}
    for r, s, y in zip(rid, score, y_resp):
        m, _ = agg.get(r, (-1.0, y))
        agg[r] = (max(m, s), y)
    s = np.array([v[0] for v in agg.values()])
    y = np.array([v[1] for v in agg.values()])
    return s, y


def best_bacc(s, y, thr=None):
    if thr is None:
        cands = np.quantile(s, np.linspace(0.02, 0.98, 97))
        thr = max(cands, key=lambda t: balanced_accuracy_score(y, s >= t))
    return balanced_accuracy_score(y, s >= thr), thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tr, te = np.load(a.train), np.load(a.test)
    layers = sorted(k for k in tr.files if k.startswith("L"))

    # dev = 20% of train RESPONSES (not sentences), so one response never sits on both sides
    rids = np.unique(tr["rid"])
    rng = np.random.default_rng(7)
    dev_r = set(rng.choice(rids, size=len(rids) // 5, replace=False))
    dev = np.array([r in dev_r for r in tr["rid"]])

    best = None
    for L in layers:
        for C in (0.01, 0.1, 1.0):
            sc = StandardScaler().fit(tr[L][~dev].astype(np.float32))
            clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
            clf.fit(sc.transform(tr[L][~dev].astype(np.float32)), tr["y"][~dev])
            auc = roc_auc_score(tr["y"][dev], clf.predict_proba(sc.transform(tr[L][dev].astype(np.float32)))[:, 1])
            print(f"dev {L} C={C}: AUROC {auc:.3f}")
            if best is None or auc > best[0]:
                best = (auc, L, C)
    _, L, C = best

    # refit on all train at the chosen setting; threshold for response level chosen on train, not test
    X = tr[L].astype(np.float32)
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(sc.transform(X), tr["y"])
    s_tr = clf.predict_proba(sc.transform(X))[:, 1]
    _, thr = best_bacc(*response_scores(tr["rid"], s_tr, tr["y_resp"]))

    s_te = clf.predict_proba(sc.transform(te[L].astype(np.float32)))[:, 1]
    auc_te = roc_auc_score(te["y"], s_te)
    rs, ry = response_scores(te["rid"], s_te, te["y_resp"])
    bacc_te, _ = best_bacc(rs, ry, thr)
    per_task = {}
    for t in np.unique(te["task"]):
        m = te["task"] == t
        if len(np.unique(te["y"][m])) == 2:
            per_task[str(t)] = round(float(roc_auc_score(te["y"][m], s_te[m])), 3)

    res = {"layer": L, "C": C, "dev_auroc": round(best[0], 3), "test_sentence_auroc": round(float(auc_te), 3),
           "test_response_bacc_at_train_thr": round(float(bacc_te) * 100, 2), "hhem_ref_best_thr": 77.10,
           "per_task_sentence_auroc": per_task, "n_test_sentences": int(len(te["y"])),
           "gate_threshold": GATE_AUROC, "gate": "PASS" if auc_te >= GATE_AUROC else "FAIL"}
    json.dump(res, open(a.out, "w"), indent=2)
    np.savez(a.out.replace(".json", "_head.npz"), coef=clf.coef_, intercept=clf.intercept_,
             mean=sc.mean_, scale=sc.scale_, layer=L, thr=thr)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
