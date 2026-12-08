from transformers import AutoModelForSequenceClassification
m = AutoModelForSequenceClassification.from_pretrained("vectara/hallucination_evaluation_model", trust_remote_code=True)
m.eval()
pairs = [
    ("The capital of France is Paris.", "Paris is the capital of France."),
    ("The capital of France is Paris.", "The capital of France is Berlin."),
    ("Revenue rose 12% to $47.2M in Q2.", "Revenue rose 12% to $42.1M in Q2."),
]
import transformers; print("transformers", transformers.__version__)
for (s, c), v in zip(pairs, m.predict(pairs)):
    print(f"  {float(v):.3f}  {c}")
