# Prompts in `experiments/pod/eval4.py`

Copied unchanged from the script as run: SELFTAG_NOTE, prompt_ids.

```python
SELFTAG_NOTE = (f"\n\nAfter your answer, if any statement in it is not directly stated in the context, "
                f"write {UNSURE} on its own line.")


def prompt_ids(tok, row, thinking, extra=""):
    user = (f"Context:\n{row['context']}\n\n{row['query']}" if row["query"] else f"Context:\n{row['context']}") + extra
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    return tok(text, add_special_tokens=False)["input_ids"]
```
