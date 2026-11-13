"""
Off-the-shelf and unsupervised SBD baselines for comparison.

All three classes follow the same interface as other models:
  predict(candidates: list[Candidate]) -> list[bool]

NLTK Punkt and spaCy work at paragraph level, so they use an adapter:
  paragraph text -> predicted sentence-end offsets -> candidate predictions.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path

from mizosent.candidates import Candidate
from mizosent.data import SPLIT, load_paragraphs

# ── Shared adapter ────────────────────────────────────────────────────────────

def _build_para_map(candidates: list[Candidate]) -> dict[int, list[Candidate]]:
    """Group candidates by para_id."""
    para_map: dict[int, list[Candidate]] = {}
    for c in candidates:
        para_map.setdefault(c.para_id, []).append(c)
    return para_map


def _offsets_to_predictions(
    candidates: list[Candidate],
    predicted_boundary_offsets: set[int],
) -> list[bool]:
    """
    Map paragraph-level predicted boundary offsets back to per-candidate bools.
    A candidate at char_offset is predicted True if that offset (or offset-1
    for trailing-quote variants) is in the predicted set.
    """
    preds = []
    for c in candidates:
        hit = (
            c.char_offset in predicted_boundary_offsets
            or (c.char_offset - 1) in predicted_boundary_offsets
        )
        preds.append(hit)
    return preds


# ── 1. Naive Rule ─────────────────────────────────────────────────────────────

_SENT_START_RE = re.compile(r'^\s+[A-ZÁÉÍÓÚḀ-ỿ"\'(]')


class NaiveRuleModel:
    """
    Simplest possible rule: cut at '?' / '!', or at '.' when followed by
    whitespace + uppercase letter. No gazetteer, no training.
    This is the honest lower bound — zero domain knowledge.
    """

    def predict(self, candidates: list[Candidate]) -> list[bool]:
        preds = []
        for c in candidates:
            if c.punct in "?!":
                preds.append(True)
            elif c.punct == ".":
                preds.append(bool(_SENT_START_RE.match(c.right_context)))
            else:
                preds.append(False)
        return preds

    # No save/load needed — stateless
    def save(self, path: Path) -> None:
        pass

    @classmethod
    def load(cls, path: Path) -> "NaiveRuleModel":
        return cls()


# ── 2. NLTK Punkt ────────────────────────────────────────────────────────────

class PunktModel:
    """
    NLTK PunktSentenceTokenizer trained unsupervised on raw train paragraph texts.
    The canonical SBD baseline in the literature (Kiss & Strunk 2006).
    No labels used — only the raw text of training paragraphs.
    """

    def __init__(self) -> None:
        self._tokenizer = None

    def fit(self, train_candidates: list[Candidate] | None = None, split: SPLIT = "train") -> "PunktModel":
        from nltk.tokenize.punkt import PunktTrainer, PunktSentenceTokenizer

        paragraphs = load_paragraphs(split)
        raw_texts = [p.text for p in paragraphs]

        trainer = PunktTrainer()
        for text in raw_texts:
            trainer.train(text, finalize=False)
        trainer.finalize_training()

        self._tokenizer = PunktSentenceTokenizer(trainer.get_params())
        return self

    def predict(self, candidates: list[Candidate]) -> list[bool]:
        assert self._tokenizer is not None, "Call fit() first"
        para_map = _build_para_map(candidates)

        # build para_id -> text from the paragraphs used at eval time
        # we reconstruct text from left+right context of first candidate per para
        # but safer: reload the correct split's paragraphs
        # Since we don't store the split name, we use candidate para_ids to
        # match against test paragraphs loaded fresh.
        test_paras = {p.para_id: p.text for p in load_paragraphs("test")}

        all_preds: dict[int, bool] = {}
        for para_id, cands in para_map.items():
            text = test_paras.get(para_id, "")
            if not text:
                for c in cands:
                    all_preds[id(c)] = False
                continue

            try:
                spans = list(self._tokenizer.span_tokenize(text))
            except Exception:
                spans = []

            # boundary = last char of each span
            boundary_offsets: set[int] = set()
            for start, end in spans:
                if end > 0:
                    boundary_offsets.add(end - 1)

            for c, p in zip(cands, _offsets_to_predictions(cands, boundary_offsets)):
                all_preds[id(c)] = p

        return [all_preds[id(c)] for c in candidates]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self._tokenizer, f)

    @classmethod
    def load(cls, path: Path) -> "PunktModel":
        obj = cls()
        with path.open("rb") as f:
            obj._tokenizer = pickle.load(f)
        return obj


# ── 3. spaCy Sentencizer ──────────────────────────────────────────────────────

class SpacySentencizerModel:
    """
    spaCy blank pipeline with only the 'sentencizer' component.
    Rule-based: splits on .!? with basic heuristics. No language model,
    no Mizo knowledge. Shows what an off-the-shelf toolkit gives on an
    unseen low-resource language.
    """

    def __init__(self) -> None:
        import spacy
        self._nlp = spacy.blank("xx")  # language-agnostic blank model
        self._nlp.add_pipe("sentencizer")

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

            doc = self._nlp(text)
            boundary_offsets: set[int] = set()
            for sent in doc.sents:
                end = sent.end_char
                if end > 0:
                    boundary_offsets.add(end - 1)

            for c, p in zip(cands, _offsets_to_predictions(cands, boundary_offsets)):
                all_preds[id(c)] = p

        return [all_preds[id(c)] for c in candidates]

    def save(self, path: Path) -> None:
        pass  # stateless

    @classmethod
    def load(cls, path: Path) -> "SpacySentencizerModel":
        return cls()
