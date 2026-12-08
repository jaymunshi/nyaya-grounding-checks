# Prompts in `experiments/pod/common.py`

Copied unchanged from the script as run: SYSTEM, load_model, chat_prefix.

```python
SYSTEM = "Answer using only the provided context."


def load_model():
    """Qwen3.8-27B is published as a vision-language class; try text-only loaders first."""
    from transformers import AutoTokenizer, BitsAndBytesConfig
    if "Mistral-Small" in MODEL_DIR:
        # Cross-family round (2026-10-20): the official template injects a default system message with the real
        # current date (strftime_now), which would contaminate the no-date arm. Use the plain v7 format, user turns
        # only, as every other model gets; the tokenizer needs the regex fix transformers warns about.
        tok = AutoTokenizer.from_pretrained(MODEL_DIR, fix_mistral_regex=True)
        tok.chat_template = ("{{ bos_token }}{% for m in messages %}{% if m['role'] == 'user' %}[INST]{{ m['content'] }}"
                             "[/INST]{% elif m['role'] == 'assistant' %}{{ m['content'] }}{{ eos_token }}{% endif %}"
                             "{% endfor %}")
    else:
        tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    # The AWQ (compressed-tensors) checkpoint is decompressed to bf16 by transformers (~54 GB), which does not fit
    # a 48 GB card, so we quantise the official weights at load instead.
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    last = None
    for name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        try:
            cls = getattr(__import__("transformers", fromlist=[name]), name)
            q = None if os.environ.get("NYAYA_BF16") == "1" else bnb
            model = cls.from_pretrained(MODEL_DIR, quantization_config=q, dtype=torch.bfloat16, device_map="cuda:0")
            model.eval()
            print(f"loaded with {name}; vram {torch.cuda.memory_allocated() / 1e9:.1f} GB")
            return tok, model
        except Exception as e:  # noqa: BLE001  report and try the next loader
            last = e
            print(f"{name} failed: {type(e).__name__}: {str(e)[:200]}")
    raise last


def chat_prefix(tok, row):
    """Prompt up to the start of the assistant turn; the response is teacher-forced after it."""
    user = f"Context:\n{row['context']}\n\n{row['query']}" if row.get("query") else f"Context:\n{row['context']}"
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
```
