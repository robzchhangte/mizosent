"""
CRF and Logistic Regression candidate classifiers.

sklearn-crfsuite treats each candidate as a length-1 sequence (sequence of one
item), which lets us reuse the CRF machinery while keeping the data model
identical to the rule-based baseline.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import sklearn_crfsuite
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer

from mizosent.candidates import Candidate
from mizosent.features import extract_batch


class CRFModel:
    """sklearn-crfsuite wrapper for per-candidate classification."""

    def __init__(
        self,
        algorithm: str = "lbfgs",
        c1: float = 0.1,
        c2: float = 0.1,
        max_iterations: int = 200,
    ) -> None:
        self.crf = sklearn_crfsuite.CRF(
            algorithm=algorithm,
            c1=c1,
            c2=c2,
            max_iterations=max_iterations,
            all_possible_transitions=True,
        )

    def _to_sequences(self, candidates: list[Candidate]) -> tuple[list, list]:
        feats = extract_batch(candidates)
        # wrap each candidate as a singleton sequence for crfsuite
        X = [[f] for f in feats]
        y = [["B" if c.is_boundary else "O"] for c in candidates]
        return X, y

    def fit(self, candidates: list[Candidate]) -> "CRFModel":
        X, y = self._to_sequences(candidates)
        self.crf.fit(X, y)
        return self

    def predict(self, candidates: list[Candidate]) -> list[bool]:
        feats = extract_batch(candidates)
        X = [[f] for f in feats]
        preds = self.crf.predict(X)
        return [seq[0] == "B" for seq in preds]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self.crf, f)

    @classmethod
    def load(cls, path: Path) -> "CRFModel":
        obj = cls.__new__(cls)
        with path.open("rb") as f:
            obj.crf = pickle.load(f)
        return obj

    def top_features(self, n: int = 20) -> dict:
        """Return top positive and negative features by weight."""
        weights = self.crf.state_features_
        pos = sorted(
            [(v, k) for k, v in weights.items() if k[1] == "B"],
            reverse=True,
        )[:n]
        neg = sorted(
            [(v, k) for k, v in weights.items() if k[1] == "O"],
            reverse=True,
        )[:n]
        return {"boundary": pos, "non_boundary": neg}


class LogRegModel:
    """Logistic regression over the same feature dict (DictVectorizer)."""

    def __init__(self, C: float = 1.0, seed: int = 42) -> None:
        self.dv = DictVectorizer(sparse=True)
        self.clf = LogisticRegression(C=C, max_iter=1000, random_state=seed, n_jobs=-1)

    def fit(self, candidates: list[Candidate]) -> "LogRegModel":
        feats = extract_batch(candidates)
        X = self.dv.fit_transform(feats)
        y = [int(c.is_boundary) for c in candidates]
        self.clf.fit(X, y)
        return self

    def predict(self, candidates: list[Candidate]) -> list[bool]:
        feats = extract_batch(candidates)
        X = self.dv.transform(feats)
        return [bool(p) for p in self.clf.predict(X)]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump((self.dv, self.clf), f)

    @classmethod
    def load(cls, path: Path) -> "LogRegModel":
        obj = cls.__new__(cls)
        with path.open("rb") as f:
            obj.dv, obj.clf = pickle.load(f)
        return obj
