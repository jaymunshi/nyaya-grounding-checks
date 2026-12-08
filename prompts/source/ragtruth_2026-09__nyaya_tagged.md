# Prompts in `experiments/ragtruth_2026-09/nyaya_tagged.py`

Copied unchanged from the script as run: TAGS, PROMPT, TagJudge.

```python
TAGS = {
    "GROUNDED": " GROUNDED",
    "PRATYAKSA": " PRATYAKSA",
    "ANUMANA": " ANUMANA",
    "UPAMANA": " UPAMANA",
    "SABDA": " SABDA",
}


PROMPT = """You audit one claim against a data record using Nyāya pramāṇa categories.

RECORD:
{record}

CLAIM: {claim}

Tag the claim with exactly one category:
PRATYAKSA - names an entity, place or thing that is not in the record
ANUMANA - states a number, time or derived fact that does not trace to the record
UPAMANA - gives an attribute the wrong value, polarity or unit
SABDA - asserts something the record cannot attest
GROUNDED - every detail traces to the record

Category:"""


class TagJudge:
    def __init__(self, name):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()
        self.cont = {k: self.tok.encode(v, add_special_tokens=False) for k, v in TAGS.items()}

    def tag(self, record, claim):
        chat = self.tok.apply_chat_template([{"role": "user", "content": PROMPT.format(record=record, claim=claim)}],
                                            add_generation_prompt=True, enable_thinking=False, tokenize=False)
        ids = self.tok(chat, return_tensors="pt").input_ids.cuda()
        lps = {}
        for tag, cont in self.cont.items():
            full = torch.cat([ids, torch.tensor([cont], device="cuda")], dim=1)
            with torch.no_grad():
                lg = torch.log_softmax(self.model(full).logits[0].float(), -1)
            start = ids.shape[1] - 1
            lps[tag] = sum(float(lg[start + i, t]) for i, t in enumerate(cont)) / len(cont)  # length-normalised
        m = max(lps.values())
        e = {k: math.exp(v - m) for k, v in lps.items()}
        z = sum(e.values())
        return {k: v / z for k, v in e.items()}
```
