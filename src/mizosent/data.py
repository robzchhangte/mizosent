"""
Load and split the MizoSBD dataset at the paragraph level.

Source: all/mizosent_data.jsonl — 8,000 paragraphs with gold <s> boundary annotations.
Split is done by paragraph (not sentence) to prevent document-level leakage.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

SPLIT = Literal["train", "dev", "test"]

# Resolve paths relative to the package source tree
_PKG_ROOT  = Path(__file__).parents[2]   # .../mizosent/
JSONL_PATH = _PKG_ROOT / "all" / "mizosbd_data.jsonl"

TERMINAL_PUNCT = frozenset(".?!")

# Paragraph-level split sizes (80 / 10 / 10 of 8000)
_SPLIT_SIZES = {"train": 6400, "dev": 800, "test": 800}


@dataclass
class Paragraph:
    """One source paragraph with its gold sentence-boundary positions."""
    para_id: int
    text: str                           # original raw text (may have word.Word joins)
    boundary_offsets: list[int] = field(default_factory=list)
    boundary_chars:   list[str] = field(default_factory=list)


def _parse_boundaries(original: str, annotated: str) -> tuple[list[int], list[str]]:
    """
    Extract char offsets of sentence-terminal punctuation from annotated text.
    Sentences are separated by <s> in annotated; the same content (minus spaces
    at no-space join points) appears in original.
    """
    sentences = [s.strip() for s in annotated.split("<s>") if s.strip()]
    offsets: list[int] = []
    chars:   list[str] = []
    cursor = 0
    for sent in sentences:
        pos = original.find(sent, cursor)
        if pos == -1:
            continue
        end = pos + len(sent) - 1
        if 0 <= end < len(original) and original[end] in TERMINAL_PUNCT:
            offsets.append(end)
            chars.append(original[end])
        cursor = pos + len(sent)
    return offsets, chars


def load_paragraphs(
    split: SPLIT,
    *,
    jsonl_path: Path = JSONL_PATH,
    seed: int = 42,
) -> list[Paragraph]:
    """Load all records, shuffle by paragraph, then return the requested split."""
    records: list[dict] = []
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))

    rng = random.Random(seed)
    rng.shuffle(records)

    sizes = _SPLIT_SIZES
    slices = {
        "train": records[: sizes["train"]],
        "dev":   records[sizes["train"] : sizes["train"] + sizes["dev"]],
        "test":  records[sizes["train"] + sizes["dev"] :],
    }
    chosen = slices[split]

    paragraphs: list[Paragraph] = []
    for i, rec in enumerate(chosen):
        offsets, chars = _parse_boundaries(rec["original"], rec["annotated"])
        paragraphs.append(Paragraph(
            para_id=i,
            text=rec["original"],
            boundary_offsets=offsets,
            boundary_chars=chars,
        ))
    return paragraphs


def split_stats(split: SPLIT, **kwargs) -> dict:
    paras = load_paragraphs(split, **kwargs)
    total_sents = sum(len(p.boundary_offsets) for p in paras)
    return {
        "paragraphs": len(paras),
        "sentences":  total_sents,
        "avg_sents_per_para": round(total_sents / len(paras), 2) if paras else 0,
    }
