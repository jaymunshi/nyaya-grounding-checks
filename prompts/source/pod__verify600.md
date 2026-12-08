# Prompts in `experiments/pod/verify600.py`

Copied unchanged from the script as run: RECORD_PROMPT, GENERIC_PROMPT, TEXT_PROMPT.

```python
RECORD_PROMPT = npm.PROMPT


GENERIC_PROMPT = """Is the text supported by the source?

SOURCE:
{record}

TEXT: {text}

Verdict (one word, SUPPORTED or CONTRADICTED):"""


TEXT_PROMPT = npm.PROMPT.replace("against a data record", "against a source text").replace(
    "appear in the record", "appear in the source").replace("absent from the record", "absent from the source").replace(
    "any field of the record", "anything in the source").replace("RECORD:", "SOURCE:")
```
