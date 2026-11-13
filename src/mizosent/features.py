"""
Per-candidate feature extraction for classical ML (CRF / logistic regression).
All features are string-valued so they work directly with sklearn-crfsuite.
"""

from __future__ import annotations

import re
from mizosent.abbrev import get_gazetteer
from mizosent.candidates import Candidate

_DECIMAL_RE  = re.compile(r"^\d+(\.\d+)+$")
_DIGIT_RE    = re.compile(r"\d")
_UPPER_RE    = re.compile(r"^[A-Z]")
_ALL_CAPS_RE = re.compile(r"^[A-Z]+$")


def _tok_features(tok: str, prefix: str) -> dict[str, str]:
    tok_lower = tok.lower()
    feats: dict[str, str] = {
        f"{prefix}:tok":      tok_lower[:20],
        f"{prefix}:suffix2":  tok_lower[-2:],
        f"{prefix}:suffix3":  tok_lower[-3:],
        f"{prefix}:is_upper": str(tok[:1].isupper()),
        f"{prefix}:all_caps": str(bool(_ALL_CAPS_RE.match(tok))),
        f"{prefix}:has_dig":  str(bool(_DIGIT_RE.search(tok))),
        f"{prefix}:len_bin":  _len_bin(tok),
    }
    return feats


def _len_bin(tok: str) -> str:
    n = len(tok)
    if n <= 1:   return "1"
    if n <= 3:   return "2-3"
    if n <= 6:   return "4-6"
    return "7+"


def extract(candidate: Candidate) -> dict[str, str]:
    gaz = get_gazetteer()
    left  = candidate.left_token
    right = candidate.right_token.rstrip(".?!")
    left_stripped = left.rstrip(".")

    feats: dict[str, str] = {}

    # Punctuation type
    feats["punct"] = candidate.punct

    # Left-token features
    feats.update(_tok_features(left, "left"))
    feats["left:in_gaz"]       = str(left_stripped in gaz or left in gaz)
    feats["left:is_initial"]   = str(len(left_stripped) == 1 and left_stripped.isupper())
    feats["left:is_decimal"]   = str(bool(_DECIMAL_RE.match(left_stripped)))
    feats["left:has_dot"]      = str("." in left_stripped)
    feats["left:is_digit_tok"] = str(left_stripped.isdigit())

    # Right-token features
    feats.update(_tok_features(right, "right"))
    feats["right:is_upper"]    = str(bool(_UPPER_RE.match(right)))
    feats["right:is_empty"]    = str(right == "")

    # Space-after-punct signal
    right_ctx = candidate.right_context
    feats["space_after"] = str(right_ctx[:1] == " " if right_ctx else "empty")

    # Left bigram context (last 2 chars of left context before the left token)
    left_ctx_trimmed = candidate.left_context.rstrip()
    before_left = left_ctx_trimmed[: -len(left)] if left and left_ctx_trimmed.endswith(left) else left_ctx_trimmed
    feats["left_ctx_end2"] = before_left[-2:].lower()

    # Right bigram (first char after punct+space)
    first_right_char = right_ctx.lstrip()[:1] if right_ctx else ""
    feats["right_first_char"] = first_right_char.lower() if first_right_char else "<empty>"
    feats["right_first_upper"] = str(first_right_char.isupper())

    return feats


def extract_batch(candidates: list[Candidate]) -> list[dict[str, str]]:
    return [extract(c) for c in candidates]
