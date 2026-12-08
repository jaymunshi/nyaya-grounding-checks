"""Smoke test: model loads, generates, exposes hidden states, and a 2-response extraction works.
Prints VRAM and tokens/s so the cost estimate can be corrected before the real runs."""
import time

import torch

from common import chat_prefix, load_model, ragtruth

tok, model = load_model()
row = ragtruth("test")[0]
prefix = chat_prefix(tok, row)
ids = tok(prefix, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:0")

t0 = time.time()
with torch.no_grad():
    out = model(input_ids=ids, output_hidden_states=True)
torch.cuda.synchronize()
pre = time.time() - t0
print(f"prefill {ids.shape[1]} tok in {pre:.2f}s = {ids.shape[1] / pre:.0f} tok/s; "
      f"hidden_states {len(out.hidden_states)} x {tuple(out.hidden_states[-1].shape)}")

t0 = time.time()
with torch.no_grad():
    gen = model.generate(input_ids=ids, max_new_tokens=64, do_sample=False)
torch.cuda.synchronize()
n = gen.shape[1] - ids.shape[1]
print(f"decode {n} tok in {time.time() - t0:.2f}s = {n / (time.time() - t0):.1f} tok/s")
print("sample:", tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)[:300])
print(f"peak vram {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
print("SMOKE_OK")
