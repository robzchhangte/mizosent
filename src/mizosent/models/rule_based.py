"""
Rule-based SBD baseline.

Classifies each Candidate as boundary / non-boundary using deterministic rules:
  1. Protect abbreviations via the gazetteer (abbrev.is_protected).
  2. Require the right context to start with a capital letter, digit, or quote
     for a period to count as a boundary.
  3. Handle no-space word.Word joins: lower→Upper transition not in gazetteer.
"""

from __future__ import annotations

import re

from mizosent.abbrev import is_protected
from mizosent.candidates import Candidate

# right context patterns that indicate a new sentence
_SENT_START_RE = re.compile(r'^[\s]*["""\'(]?[A-ZÁÉÍÓÚÀÈÌÒÙÑḀ-ỿ]')
_DIGIT_START_RE = re.compile(r'^\s*\d')


def predict(candidate: Candidate) -> bool:
    """Return True if this candidate is predicted to be a sentence boundary."""
    if candidate.punct in "?!":
        # treat ? and ! as near-unambiguous boundaries
        return True

    left = candidate.left_token
    right_ctx = candidate.right_context

    # protect known abbreviations, initials, decimals, ordinals
    if is_protected(left):
        return False

    # no space after period: check for lower→Upper (no-space join)
    if right_ctx and not right_ctx[0].isspace():
        first_char = right_ctx[0] if right_ctx else ""
        if first_char.isupper():
            return True
        return False  # e.g. mid-word hyphenation artifact

    # space after period: require sentence-start pattern
    if _SENT_START_RE.match(right_ctx) or _DIGIT_START_RE.match(right_ctx):
        return True

    return False


def predict_batch(candidates: list[Candidate]) -> list[bool]:
    return [predict(c) for c in candidates]
