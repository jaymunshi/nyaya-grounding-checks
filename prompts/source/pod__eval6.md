# Prompts in `experiments/pod/eval6.py`

Copied unchanged from the script as run: RULES, render_nyaya, prompt_ids.

```python
RULES = ("\n\nRules: use only the facts given. State yes/no attributes exactly as given and never turn a No into a "
         "Yes. Attribute opinions to the reviewers who gave them. Do not add facts that are not listed. Do not compute "
         "new numbers; use the values provided.")


def render_nyaya(ctx):
    try:
        d = ast.literal_eval(ctx[ctx.index("{"):ctx.rindex("}") + 1])  # RAGTruth appends "Overview:"
    except Exception:  # noqa: BLE001  unparseable record: fall back to raw
        return None
    out = ["PRATYAKṢA (observed facts from the record)"]
    for k, label in (("name", "Name"), ("address", "Address"), ("city", "City"), ("state", "State"),
                     ("categories", "Categories")):
        if d.get(k):
            out.append(f"- {label}: {d[k]}")
    if d.get("business_stars") is not None:
        out.append(f"- Business rating: {d['business_stars']} out of 5 stars")
    if d.get("hours"):
        out.append("- Hours: " + "; ".join(f"{day} {hhmm(t)}" for day, t in d["hours"].items()))
    for k, v in (d.get("attributes") or {}).items():
        if isinstance(v, dict):
            out.append(f"- {k}: " + ", ".join(f"{kk}: {yn(vv)}" for kk, vv in v.items()))
        else:
            out.append(f"- {k}: {yn(v)}")
    reviews = d.get("review_info") or []
    if reviews:
        stars = [r["review_stars"] for r in reviews if r.get("review_stars") is not None]
        dates = sorted(str(r.get("review_date", ""))[:10] for r in reviews if r.get("review_date"))
        out.append("\nANUMĀNA (computed by code from the record; use as given)")
        out.append(f"- Number of reviews provided: {len(reviews)}")
        if stars:
            out.append(f"- Mean star rating of these reviews: {np.mean(stars):.1f} (individual: "
                       + ", ".join(str(s) for s in stars) + ")")
        if dates:
            out.append(f"- Review dates range from {dates[0]} to {dates[-1]}")
        out.append("\nŚABDA (testimony: individual reviewers' opinions, to be attributed, not stated as fact)")
        for i, r in enumerate(reviews, 1):
            out.append(f"- Review {i} ({r.get('review_stars')} stars, {str(r.get('review_date', ''))[:10]}): "
                       f"{r.get('review_text', '').strip()}")
    out.append("\nAnything not listed above is unknown.")
    return "\n".join(out)


def prompt_ids(tok, ctx, query, rules):
    user = f"Context:\n{ctx}\n\n{query}" + (RULES if rules else "")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]
```
