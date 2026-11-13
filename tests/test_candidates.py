"""Tests for candidate building and abbreviation protection."""

import pytest

from mizosent.candidates import Candidate, build_dataset, dataset_stats, iter_candidates
from mizosent.data import Paragraph
from mizosent.abbrev import is_protected
from mizosent.eval import prf1


# ── Abbreviation protection unit tests ──────────────────────────────────────

@pytest.mark.parametrize("token,expected", [
    ("No",   True),   # No.4369
    ("K",    True),   # name initial
    ("Rs",   True),   # currency
    ("Dr",   True),   # title
    ("Ltd",  True),   # company suffix
    ("4",    True),   # ordinal/number
    ("4.5",  True),   # decimal left side (already has dot)
    ("w.e",  True),   # multi-dot token
    ("Govt", True),   # government abbreviation
    # tokens that should NOT be protected
    ("Aizawl", False),
    ("chuan",  False),
    ("si",     False),
])
def test_is_protected(token, expected):
    assert is_protected(token) == expected


# ── Paragraph construction ───────────────────────────────────────────────────

def test_paragraph_boundary_offsets():
    # Manually construct a paragraph matching the real data format
    para = Paragraph(
        para_id=0,
        text="Hello world. Foo bar. Baz qux?",
        boundary_offsets=[11, 20, 29],
        boundary_chars=[".", ".", "?"],
    )
    for offset, char in zip(para.boundary_offsets, para.boundary_chars):
        assert para.text[offset] == char


def test_paragraph_nospace_join():
    # Simulate a real no-space join (word.Word)
    para = Paragraph(
        para_id=0,
        text="End.Start here.",
        boundary_offsets=[3, 14],
        boundary_chars=[".", "."],
    )
    assert para.text[3] == "."
    assert para.text[14] == "."


# ── Candidate enumeration ────────────────────────────────────────────────────

def test_candidates_from_toy_paragraph():
    # "Govt. of India issued No. 42." — only the last period is a boundary
    # We manufacture a Paragraph directly
    text = "Govt. of India issued No. 42. Next sentence."
    # offsets: '.' at 4 (Govt.), '.' at 24 (No.), '.' at 28 (42.), '.' at 43 (sentence.)
    # only 28 and 43 are "real" boundaries here for test
    para = Paragraph(para_id=0, text=text, boundary_offsets=[28, 43], boundary_chars=[".", "."])
    cands = list(iter_candidates([para]))
    # should find a candidate at every '.'
    offsets = [c.char_offset for c in cands]
    assert 4 in offsets   # Govt.
    assert 24 in offsets  # No.
    assert 28 in offsets  # 42.
    assert 43 in offsets  # sentence.
    # boundary labels
    boundary_map = {c.char_offset: c.is_boundary for c in cands}
    assert boundary_map[4] is False
    assert boundary_map[24] is False
    assert boundary_map[28] is True
    assert boundary_map[43] is True


def test_candidate_context_tokens():
    text = "A. B."
    para = Paragraph(para_id=0, text=text, boundary_offsets=[1, 4], boundary_chars=[".", "."])
    cands = list(iter_candidates([para]))
    first = next(c for c in cands if c.char_offset == 1)
    assert first.left_token == "A"
    assert first.right_token == "B."


# ── Metric correctness ───────────────────────────────────────────────────────

def test_prf1_perfect():
    gold = [True, True, False, False]
    pred = [True, True, False, False]
    r = prf1(gold, pred)
    assert r["precision"] == 1.0
    assert r["recall"] == 1.0
    assert r["f1"] == 1.0


def test_prf1_all_wrong():
    gold = [True, True, False, False]
    pred = [False, False, True, True]
    r = prf1(gold, pred)
    assert r["tp"] == 0
    assert r["f1"] == 0.0


def test_prf1_mixed():
    gold = [True, True, False]
    pred = [True, False, True]  # tp=1, fp=1, fn=1
    r = prf1(gold, pred)
    assert r["tp"] == 1
    assert r["fp"] == 1
    assert r["fn"] == 1
    assert abs(r["precision"] - 0.5) < 1e-6
    assert abs(r["recall"] - 0.5) < 1e-6


# ── Dataset stats sanity check (uses real data) ──────────────────────────────

def test_dataset_stats_train():
    candidates = build_dataset("train", seed=42)
    stats = dataset_stats(candidates)
    assert stats["total"] > 10000, "Expected many candidates from train"
    assert 0.3 < stats["pos_rate"] < 0.9, "Positive rate should be reasonable"
    assert "." in stats["punct_dist"]
