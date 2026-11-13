"""
Enumerate sentence-boundary candidates from paragraphs.

A candidate is every occurrence of . ? ! … (and trailing-quote variants) in the
paragraph's raw text. Each candidate is labelled:
  is_boundary=True  if its char offset is a gold boundary from the annotated field
  is_boundary=False otherwise (abbreviation, decimal, initial, list number, ...)
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

from mizosent.data import SPLIT, Paragraph, load_paragraphs

_CAND_RE = re.compile(r'[.?!…]|(?<=[.?!])[“”’]')

CONTEXT_WINDOW = 50  # chars each side


@dataclass
class Candidate:
    para_id:       int
    char_offset:   int    # offset of terminal punct in paragraph text
    punct:         str
    left_context:  str    # up to CONTEXT_WINDOW chars before punct
    right_context: str    # up to CONTEXT_WINDOW chars after punct
    left_token:    str    # last whitespace-delimited token before punct
    right_token:   str    # first whitespace-delimited token after punct
    is_boundary:   bool


def iter_candidates(paragraphs: list[Paragraph]) -> Iterator[Candidate]:
    for para in paragraphs:
        boundary_set = set(para.boundary_offsets)
        text = para.text
        for m in _CAND_RE.finditer(text):
            offset = m.start()
            punct  = m.group()
            left   = text[max(0, offset - CONTEXT_WINDOW) : offset]
            right  = text[offset + len(punct) : offset + len(punct) + CONTEXT_WINDOW]
            left_tok  = left.split()[-1]  if left.split()  else ""
            right_tok = right.split()[0]  if right.split() else ""
            yield Candidate(
                para_id=para.para_id,
                char_offset=offset,
                punct=punct,
                left_context=left,
                right_context=right,
                left_token=left_tok,
                right_token=right_tok,
                is_boundary=(offset in boundary_set),
            )


def build_dataset(split: SPLIT, *, seed: int = 42) -> list[Candidate]:
    paragraphs = load_paragraphs(split, seed=seed)
    return list(iter_candidates(paragraphs))


def save_dataset(candidates: list[Candidate], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in candidates:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_dataset(path: Path) -> list[Candidate]:
    candidates = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            candidates.append(Candidate(**d))
    return candidates


def dataset_stats(candidates: list[Candidate]) -> dict:
    total = len(candidates)
    pos   = sum(1 for c in candidates if c.is_boundary)
    neg   = total - pos
    punct_dist: dict[str, int] = {}
    for c in candidates:
        punct_dist[c.punct] = punct_dist.get(c.punct, 0) + 1
    return {
        "total":    total,
        "positive": pos,
        "negative": neg,
        "pos_rate": round(pos / total, 4) if total else 0,
        "punct_dist": punct_dist,
    }
