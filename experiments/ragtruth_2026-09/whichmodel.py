from collections import Counter
import json
from datasets import load_dataset
ds = load_dataset("wandb/RAGTruth-processed")["test"]
c = Counter(r["model"] for r in ds)
print("responses written by:")
for m, n in c.most_common():
    halluc = sum(1 for r in ds if r["model"] == m and json.loads(r["hallucination_labels"]))
    print(f"  {m:28s} n={n:5d}  hallucinated {halluc / n * 100:5.1f}%")
