"""Gate 1 (judge the query first): can Qwen3.8-27B tell, from the prompt alone and before writing anything, which
prompts lead to hallucinated answers?

Feature: hidden state at the last prompt token (end of the thinking-off assistant prefix), layers 32/48. RAGTruth has
6 responses per prompt, written by 6 different models; the label is prompt risk = share of those responses with a
human-labelled hallucination, binarised at >= 1/3. So this measures prompt difficulty across models, not Qwen's own
failures (disclosed). Train prompts and test prompts come from the train and test splits, no overlap.
Pre-registered gate: test AUROC >= 0.65. Writes query_gate.json and query_gate_head.npz (threshold chosen on train).
"""
import json
import random

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from common import chat_prefix, load_model, ragtruth

LAYERS = (32, 48)
GATE = 0.65


def prompts(split):
    ds = ragtruth(split)
    groups = {}
    for r in ds:
        key = (r["task_type"], r["context"], r["query"])
        g = groups.setdefault(key, {"row": r, "y": []})
        g["y"].append(bool(json.loads(r["hallucination_labels"])) if r["hallucination_labels"] else False)
    return list(groups.values())


def features(tok, model, items):
    X = {L: [] for L in LAYERS}
    for k, g in enumerate(items):
        ids = tok(chat_prefix(tok, g["row"]), add_special_tokens=False)["input_ids"][-6000:]
        with torch.no_grad():
            hs = model(input_ids=torch.tensor([ids], device="cuda:0"), output_hidden_states=True).hidden_states
        for L in LAYERS:
            X[L].append(hs[L][0, -1].float().cpu().numpy())
        if k % 200 == 0:
            print(k, len(items), flush=True)
    return {L: np.stack(v) for L, v in X.items()}


def main():
    tok, model = load_model()
    tr, te = prompts("train"), prompts("test")
    rng = random.Random(7)
    by_task = {}
    for g in tr:
        by_task.setdefault(g["row"]["task_type"], []).append(g)
    tr = [g for t in sorted(by_task) for g in rng.sample(by_task[t], min(len(by_task[t]), 500))]
    rate = lambda gs: np.array([np.mean(g["y"]) for g in gs])  # noqa: E731
    ytr, yte = (rate(tr) >= 1 / 3).astype(int), (rate(te) >= 1 / 3).astype(int)
    print(f"train {len(tr)} prompts ({ytr.mean():.2f} risky), test {len(te)} ({yte.mean():.2f} risky)", flush=True)
    Xtr, Xte = features(tok, model, tr), features(tok, model, te)

    best = None
    for L in LAYERS:
        for C in (0.01, 0.1, 1.0):
            aucs = []
            for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(Xtr[L], ytr):
                sc = StandardScaler().fit(Xtr[L][a])
                clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr[L][a]), ytr[a])
                aucs.append(roc_auc_score(ytr[b], clf.predict_proba(sc.transform(Xtr[L][b]))[:, 1]))
            print(f"cv L{L} C={C}: {np.mean(aucs):.3f}", flush=True)
            if best is None or np.mean(aucs) > best[0]:
                best = (float(np.mean(aucs)), L, C)
    _, L, C = best
    sc = StandardScaler().fit(Xtr[L])
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr[L]), ytr)
    s_tr = clf.predict_proba(sc.transform(Xtr[L]))[:, 1]
    thr = float(np.quantile(s_tr, 1 - ytr.mean()))  # flag the same share of prompts as are risky in train
    s_te = clf.predict_proba(sc.transform(Xte[L]))[:, 1]
    tasks = np.array([g["row"]["task_type"] for g in te])
    res = {"layer": L, "C": C, "cv_auroc": round(best[0], 3), "test_auroc": round(float(roc_auc_score(yte, s_te)), 3),
           "spearman_vs_rate": round(float(__import__("scipy.stats").stats.spearmanr(s_te, rate(te)).correlation), 3),
           "per_task_auroc": {t: round(float(roc_auc_score(yte[tasks == t], s_te[tasks == t])), 3)
                              for t in sorted(set(tasks)) if len(set(yte[tasks == t])) == 2},
           "flag_rate_test": round(float((s_te >= thr).mean()), 3), "n_train": len(tr), "n_test": len(te),
           "risky_share_test": round(float(yte.mean()), 3), "gate_threshold": GATE}
    res["gate"] = "PASS" if res["test_auroc"] >= GATE else "FAIL"
    json.dump(res, open("/workspace/nyaya/out/query_gate.json", "w"), indent=2)
    np.savez("/workspace/nyaya/out/query_gate_head.npz", coef=clf.coef_, intercept=clf.intercept_, mean=sc.mean_,
             scale=sc.scale_, layer=L, thr=thr)
    print(json.dumps(res, indent=2))
    print("QUERY_GATE_DONE")


if __name__ == "__main__":
    main()
