"""
SaT/WtP (Segment-any-Text / Where's the Point) zero-shot multilingual segmenter.
Minixhofer et al. 2023 — ACL 2023 — https://aclanthology.org/2023.acl-long.398

Zero-shot cross-lingual evaluation: Mizo is not in the training data.
Uses the paragraph-level offset adapter identical to punkt_spacy.py.
"""

from __future__ import annotations

from pathlib import Path

from mizosent.candidates import Candidate
from mizosent.data import load_paragraphs
from mizosent.models.punkt_spacy import _build_para_map, _offsets_to_predictions

MODEL_ID = "sat-3l-sm"


def _sentences_to_boundary_offsets(text: str, sentences: list[str]) -> set[int]:
    """
    Convert a list of sentence strings (returned by SaT.split) back to
    character offsets of sentence-terminal punctuation in the original text.

    SaT returns sentences that together concatenate back to the original text
    (possibly with leading/trailing whitespace on each segment).  We track a
    running cursor and find the last non-whitespace character of each sentence
    (except the final one, which has no following boundary).
    """
    offsets: set[int] = set()
    pos = 0
    for sent in sentences[:-1]:
        end = pos + len(sent)
        # Walk backward within this sentence to find last non-whitespace char
        j = end - 1
        while j >= pos and text[j : j + 1] in (" ", "\t", "\n", "\r"):
            j -= 1
        if j >= pos:
            offsets.add(j)
        pos = end
    return offsets


class SaTWtPModel:
    """
    Zero-shot SaT multilingual segmenter wrapped as a MizoSBD model.
    No training step — stateless.
    """

    def __init__(self, model_id: str = MODEL_ID) -> None:
        from wtpsplit import SaT
        self._sat = SaT(model_id)
        self._model_id = model_id

    def predict(self, candidates: list[Candidate]) -> list[bool]:
        para_map = _build_para_map(candidates)
        test_paras = {p.para_id: p.text for p in load_paragraphs("test")}

        all_preds: dict[int, bool] = {}
        for para_id, cands in para_map.items():
            text = test_paras.get(para_id, "")
            if not text:
                for c in cands:
                    all_preds[id(c)] = False
                continue

            try:
                sentences: list[str] = self._sat.split(text)
                boundary_offsets = _sentences_to_boundary_offsets(text, sentences)
            except Exception:
                boundary_offsets = set()

            for c, p in zip(cands, _offsets_to_predictions(cands, boundary_offsets)):
                all_preds[id(c)] = p

        return [all_preds[id(c)] for c in candidates]

    def save(self, path: Path) -> None:
        pass  # stateless

    @classmethod
    def load(cls, path: Path) -> "SaTWtPModel":
        return cls()
