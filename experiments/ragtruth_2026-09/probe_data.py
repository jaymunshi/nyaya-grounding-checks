"""Check what LLM-AggreFact / RAGTruth look like before running the full benchmark."""
from datasets import load_dataset
for name in ["lytang/LLM-AggreFact", "wandb/RAGTruth-processed", "flowaicom/RAGTruth"]:
    try:
        d = load_dataset(name)
        k = list(d.keys())
        s = d[k[0]][0]
        print(f"OK {name}: splits={ {kk: len(d[kk]) for kk in k} }")
        print("   fields:", {f: (str(v)[:60] + '...') if isinstance(v, str) and len(str(v)) > 60 else v for f, v in s.items()})
        if "dataset" in s:
            import collections
            c = collections.Counter(d[k[0]]["dataset"])
            print("   datasets:", dict(c))
    except Exception as e:
        print(f"FAIL {name}: {type(e).__name__} {str(e)[:120]}")
