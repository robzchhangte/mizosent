"""
Mizo+English abbreviation gazetteer and protection API.

mine_from_train() derives candidates automatically; the CURATED set adds
hand-verified entries and filters clear false positives.
"""

from __future__ import annotations

import re

from mizosent.data import load_paragraphs

# Hand-curated abbreviations confirmed in Mizo text.
# Each entry is the token that precedes '.' (case-sensitive).
CURATED: frozenset[str] = frozenset(
    [
        # Titles / honorifics
        "Dr", "Mr", "Mrs", "Ms", "Prof", "Rev", "Er", "Adv",
        # Organisational / legislative
        "No", "Rs", "Sl", "Ltd", "Inc", "Co", "Govt", "Dept",
        "MP", "MLA", "MLAs", "IAS", "IPS", "IFS",
        # Common Mizo usage
        "gen", "w.e.f",  # multi-dot handled separately
        # Single uppercase initials (A–Z)
        *[chr(c) for c in range(ord("A"), ord("Z") + 1)],
    ]
)

# Tokens that look like abbreviations by shape but actually end sentences
# when followed by a capitalised Mizo/English word.
# These are excluded from the gazetteer (left to the classifier).
_EXCLUSIONS: frozenset[str] = frozenset()


_ABBREV_SHAPE_RE = re.compile(
    r"""^(
        [A-Z]{1,5}          |   # uppercase acronym/initial: No, Rs, IAS
        [A-Z][a-z]{1,4}     |   # title/honorific: Dr, Mr, Ltd, Gen, Adv
        \d+(\.\d+)*         |   # number or decimal: 4, 4.5, 3.6
        [A-Za-z](\.[A-Za-z])+ # multi-dot: w.e.f, e.g
    )$""",
    re.VERBOSE,
)


def mine_from_train(min_freq: int = 3) -> frozenset[str]:
    """
    Find ABBREVIATION-SHAPED tokens before internal '.' at least min_freq times
    in the train paragraphs. Only keeps tokens shaped like abbreviations
    (uppercase acronyms, titles, numbers, multi-dot sequences).
    """
    from collections import Counter
    counts: Counter[str] = Counter()
    for para in load_paragraphs("train"):
        body = para.text
        for m in re.finditer(r"(\S+)\.", body):
            tok = m.group(1)
            if _ABBREV_SHAPE_RE.match(tok):
                counts[tok] += 1
    return frozenset(t for t, c in counts.items() if c >= min_freq and t not in _EXCLUSIONS)


MINED: frozenset[str] = frozenset([
    '0', '1', '10', '100', '11', '12', '12.4', '123', '13', '13.1', '14', '15', '15.5', '16', '16.8', 
    '17', '17.4', '18', '19', '2', '20', '21', '211', '22', '23', '25', '25.11', '27', '27.3', '28', 
    '29.6', '3', '3.6', '30', '30.11', '31.1', '31.10', '32', '33', '34', '36', '37', '38', '39', '4', 
    '4.5', '40', '42', '44', '45', '46', '47', '48', '49', '5', '50', '500', '51', '52', '56', '57', 
    '58', '59', '6', '60', '62', '65', '7', '7.11', '73', '77', '8', '8.10', '80', '81', '83', '9', 
    '90', '92', '94', '98', 'A', 'A.K', 'A.R', 'Addl', 'Assn', 'Asst', 'B', 'B.C', 'B.D', 'BA', 'Bn', 
    'Br', 'Brig', 'C', 'C.C', 'C.H', 'C.L', 'C.T', 'Ch', 'Col', 'Cr', 'D', 'D.C', 'D.E', 'D.L', 'Dec', 
    'Dept', 'Deptt', 'Dist', 'Dr', 'Dt', 'Dy', 'E', 'Er', 'Excl', 'F', 'Feb', 'Fin', 'G', 'Gen', 'Govt', 
    'H', 'H.C', 'H.T', 'Hqrs', 'I', 'J', 'J.H', 'Joh', 'Jr', 'Jt', 'K', 'K.S', 'Kgs', 'Kor', 'L', 'L.H', 
    'L.N', 'Lt', 'Ltd', 'M', 'M.R', 'Mr', 'Mrs', 'Mt', 'N', 'N.K', 'NOS', 'Nl', 'No', 'Nos', 'Nov', 'Oct', 
    'Ov', 'P', 'P.B', 'P.C', 'P.L', 'P.R', 'PC', 'Ph', 'Pi', 'Pro', 'Prof', 'Pu', 'Pvt', 'R', 'R.C', 'R.D', 
    'R.K', 'R.L', 'Rev', 'Rs', 'S', 'S.P', 'Sec', 'Secy', 'Sept', 'Sl', 'Sr', 'St', 'Sub', 'T', 'T.T', 
    'Tv', 'U', 'U.K', 'U.S', 'V', 'V.L', 'Vety', 'W', 'Z', 'a.m', 'p.m'
])

# Combined gazetteer (lazy-initialised on first access)
_GAZETTEER: frozenset[str] | None = None


def get_gazetteer() -> frozenset[str]:
    global _GAZETTEER
    if _GAZETTEER is None:
        try:
            mined = mine_from_train()
        except Exception:
            # Fallback to pre-computed mined list if data directory/file doesn't exist
            mined = MINED
        _GAZETTEER = CURATED | mined
    return _GAZETTEER



# ── Protection predicates ────────────────────────────────────────────────────

_DECIMAL_RE = re.compile(r"^\d+$")
_ORDINAL_RE = re.compile(r"^\d+(st|nd|rd|th)?$")
_MULTI_DOT_RE = re.compile(r"\.")  # token already contains a dot (w.e.f etc.)


def is_protected(left_token: str) -> bool:
    """Return True if the period after left_token should NOT be a boundary."""
    tok = left_token.rstrip(".")
    if not tok:
        return False
    gaz = get_gazetteer()
    if tok in gaz:
        return True
    if _DECIMAL_RE.match(tok) or _ORDINAL_RE.match(tok):
        return True
    # single uppercase letter initial
    if len(tok) == 1 and tok.isupper():
        return True
    # token already contains a dot (w.e.f, e.g., i.e.)
    if "." in tok:
        return True
    return False
