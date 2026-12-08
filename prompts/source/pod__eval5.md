# Prompts in `experiments/pod/eval5.py`

Copied unchanged from the script as run: fusion_answer.

```python
def fusion_answer(tok, model, head, layer, p_ids, max_new, think_budget, max_iv, thr):
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    close = tok.convert_tokens_to_ids("</think>")
    ctx = list(p_ids)       # everything the model has seen (prompt, answer, inserted thinking)
    ans = []                # visible answer tokens
    sent0, mark = 0, len(ctx)   # where the current sentence starts, in ans and in ctx
    feed, cache, iv, spent, flagged, scored = ctx, None, 0, 0, [], False
    while len(ans) < max_new:
        with torch.no_grad():
            out = model(input_ids=torch.tensor([feed], device="cuda:0"), past_key_values=cache, use_cache=True,
                        output_hidden_states=True)
        cache = out.past_key_values
        # did the answer token just fed close a sentence? score its hidden state (the position the head was trained on)
        sent = tok.decode(ans[sent0:])
        if scored and END.search(sent) and len(sent.strip()) >= 15:
            if iv < max_iv and head_score(head, out.hidden_states[layer][0, -1]) >= thr:
                iv += 1
                flagged.append(sent.strip())
                ans = ans[:sent0]
                note = (f"<think>\nI was about to write: \"{sent.strip()}\" This may not be supported by the context. "
                        f"Let me check it against the context before continuing.\n")
                ctx = ctx[:mark] + tok(note, add_special_tokens=False)["input_ids"]
                gen = model.generate(input_ids=torch.tensor([ctx], device="cuda:0"), max_new_tokens=think_budget,
                                     do_sample=False, eos_token_id=[close, *eos], pad_token_id=tok.eos_token_id)
                think = gen[0, len(ctx):].tolist()
                think = think[:think.index(close)] if close in think else [t for t in think if t not in eos]
                spent += len(think)
                ctx = ctx + think + tok("\n</think>\n\n", add_special_tokens=False)["input_ids"]
                feed, cache, scored = ctx, None, False
                sent0, mark = len(ans), len(ctx)
                continue
            sent0, mark = len(ans), len(ctx)
        nxt = int(out.logits[0, -1].argmax())
        if nxt in eos:
            break
        ans.append(nxt)
        ctx.append(nxt)
        feed, scored = [nxt], True
    return tok.decode(ans, skip_special_tokens=True).strip(), len(ans) + spent, flagged
```
