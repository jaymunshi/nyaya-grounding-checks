# Prompts in `experiments/pod/verify27b.py`

Copied unchanged from the script as run: Judge27.

```python
class Judge27(npm.Judge):
    def __init__(self):  # noqa: D107  reuse score(); swap the loader
        self.tok, self.model = load_model()
        self.cont = {k: self.tok.encode(v, add_special_tokens=False) for k, v in npm.LABELS.items()}
```
