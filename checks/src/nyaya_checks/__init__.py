"""Pramāṇa-typed runtime checks against LLM hallucination.

Policy (see README): run the checks against the fact basis the model was shown; on failure return the failures to
the model and regenerate; never edit the output; after bounded retries, drop it.
"""
from . import finance, temporal
from .text import unlocked_names, untraced_numbers

__all__ = ["finance", "temporal", "untraced_numbers", "unlocked_names"]
__version__ = "0.1.0"
