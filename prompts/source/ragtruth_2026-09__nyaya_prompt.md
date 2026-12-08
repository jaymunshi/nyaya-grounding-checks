# Prompts in `experiments/ragtruth_2026-09/nyaya_prompt.py`

Copied unchanged from the script as run: PROMPT, LABELS, Judge.

```python
PROMPT = """You verify text against a data record, following strict grounding rules:
- every name, number, time and attribute in the text must appear in the record
- the text may not add anything absent from the record
- the text may not contradict any field of the record

RECORD:
{record}

TEXT: {text}

Verdict (one word, SUPPORTED or CONTRADICTED):"""


LABELS = {"grounded": " SUPPORTED", "hallucinated": " CONTRADICTED"}


class Judge:
    def __init__(self, name):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()
        self.cont = {k: self.tok.encode(v, add_special_tokens=False) for k, v in LABELS.items()}

    def score(self, record, text):
        """P(grounded) from the two label continuations."""
        chat = self.tok.apply_chat_template([{"role": "user", "content": PROMPT.format(record=record, text=text)}],
                                            add_generation_prompt=True, enable_thinking=False, tokenize=False)
        prompt_ids = self.tok(chat, return_tensors="pt").input_ids.cuda()
        totals = {}
        for label, cont in self.cont.items():
            ids = torch.cat([prompt_ids, torch.tensor([cont], device="cuda")], dim=1)
            with torch.no_grad():
                logits = self.model(ids).logits[0]
            lp = torch.log_softmax(logits.float(), -1)
            start = prompt_ids.shape[1] - 1
            totals[label] = sum(float(lp[start + i, t]) for i, t in enumerate(cont))
        g, h = totals["grounded"], totals["hallucinated"]
        m = max(g, h)
        import math
        return math.exp(g - m) / (math.exp(g - m) + math.exp(h - m))
```
