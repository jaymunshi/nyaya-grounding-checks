"""Load HHEM-2.1-Open on current transformers.

Its remote code predates `all_tied_weights_keys`, which new transformers expects
on every model class. Setting it on the dynamically-loaded class is enough.
"""
from transformers.dynamic_module_utils import get_class_from_dynamic_module

MODEL = "vectara/hallucination_evaluation_model"


def load_hhem():
    cls = get_class_from_dynamic_module("modeling_hhem_v2.HHEMv2ForSequenceClassification", MODEL)
    cls.all_tied_weights_keys = {}   # new transformers expects a dict here
    m = cls.from_pretrained(MODEL)
    # Disabling the tied-weights bookkeeping above leaves encoder.embed_tokens uninitialized;
    # re-tie it to the shared embedding, as the original code did.
    t5 = m.t5.transformer
    t5.encoder.embed_tokens.weight = t5.shared.weight
    if hasattr(t5, "decoder"):
        t5.decoder.embed_tokens.weight = t5.shared.weight
    m.eval()
    return m


if __name__ == "__main__":
    import transformers
    m = load_hhem()
    pairs = [
        ("The capital of France is Paris.", "Paris is the capital of France."),   # grounded
        ("The capital of France is Paris.", "The capital of France is Berlin."),  # not
        ("Revenue rose 12% to $47.2M in Q2.", "Revenue rose 12% to $42.1M in Q2."),  # wrong number
    ]
    print("transformers", transformers.__version__)
    for (src, claim), s in zip(pairs, m.predict(pairs)):
        print(f"  {float(s):.3f}  {claim}")
