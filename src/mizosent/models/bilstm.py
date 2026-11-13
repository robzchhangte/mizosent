"""
Char + token BiLSTM boundary classifier.

Architecture:
  - Char embedding → BiLSTM → char repr of left/right tokens
  - Token embedding → concat with char repr → MLP → boundary logit
  - Trained on the same Candidate objects as the other models
"""

from __future__ import annotations

import pickle
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from mizosent.candidates import Candidate

# ── Vocabulary helpers ────────────────────────────────────────────────────────

PAD, UNK = "<PAD>", "<UNK>"
CONTEXT_CHARS = 40   # chars to use from left/right context


def build_vocabs(candidates: list[Candidate]) -> tuple[dict, dict]:
    chars: set[str] = {PAD, UNK}
    tokens: set[str] = {PAD, UNK}
    for c in candidates:
        for ch in (c.left_context + c.right_context):
            chars.add(ch)
        tokens.add(c.left_token.lower()[:20])
        tokens.add(c.right_token.lower()[:20])
    char_vocab  = {ch: i for i, ch in enumerate(sorted(chars))}
    token_vocab = {t: i for i, t in enumerate(sorted(tokens))}
    return char_vocab, token_vocab


# ── Dataset ───────────────────────────────────────────────────────────────────

class CandidateDataset(Dataset):
    def __init__(
        self,
        candidates: list[Candidate],
        char_vocab: dict[str, int],
        token_vocab: dict[str, int],
    ) -> None:
        self.candidates = candidates
        self.cv = char_vocab
        self.tv = token_vocab

    def _enc_chars(self, text: str, length: int) -> list[int]:
        unk = self.cv[UNK]
        ids = [self.cv.get(ch, unk) for ch in text[:length]]
        ids += [self.cv[PAD]] * max(0, length - len(ids))
        return ids

    def _enc_tok(self, tok: str) -> int:
        return self.tv.get(tok.lower()[:20], self.tv[UNK])

    def __len__(self) -> int:
        return len(self.candidates)

    def __getitem__(self, idx: int):
        c = self.candidates[idx]
        left_chars  = self._enc_chars(c.left_context[-CONTEXT_CHARS:],  CONTEXT_CHARS)
        right_chars = self._enc_chars(c.right_context[:CONTEXT_CHARS],  CONTEXT_CHARS)
        left_tok    = self._enc_tok(c.left_token)
        right_tok   = self._enc_tok(c.right_token)
        punct_id    = {"." : 0, "?" : 1, "!" : 2}.get(c.punct, 3)
        label       = int(c.is_boundary)
        return (
            torch.tensor(left_chars,  dtype=torch.long),
            torch.tensor(right_chars, dtype=torch.long),
            torch.tensor(left_tok,    dtype=torch.long),
            torch.tensor(right_tok,   dtype=torch.long),
            torch.tensor(punct_id,    dtype=torch.long),
            torch.tensor(label,       dtype=torch.float),
        )


# ── Model ─────────────────────────────────────────────────────────────────────

class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        char_vocab_size: int,
        token_vocab_size: int,
        char_emb_dim: int = 32,
        tok_emb_dim: int = 64,
        lstm_hidden: int = 64,
        mlp_hidden: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.char_emb  = nn.Embedding(char_vocab_size, char_emb_dim, padding_idx=0)
        self.tok_emb   = nn.Embedding(token_vocab_size, tok_emb_dim, padding_idx=0)
        self.punct_emb = nn.Embedding(5, 8)

        self.char_lstm = nn.LSTM(
            char_emb_dim, lstm_hidden, batch_first=True, bidirectional=True
        )
        # input to MLP: 2*left_bilstm + 2*right_bilstm + 2*tok_emb + punct_emb
        mlp_in = 4 * lstm_hidden + 2 * tok_emb_dim + 8
        self.mlp = nn.Sequential(
            nn.Linear(mlp_in, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 1),
        )

    def _encode_chars(self, chars: torch.Tensor) -> torch.Tensor:
        emb = self.char_emb(chars)
        _, (h, _) = self.char_lstm(emb)
        # h: (2, batch, hidden) → concat forward+backward
        return torch.cat([h[0], h[1]], dim=-1)  # (batch, 2*hidden)

    def forward(
        self,
        left_chars: torch.Tensor,
        right_chars: torch.Tensor,
        left_tok: torch.Tensor,
        right_tok: torch.Tensor,
        punct: torch.Tensor,
    ) -> torch.Tensor:
        lc = self._encode_chars(left_chars)
        rc = self._encode_chars(right_chars)
        lt = self.tok_emb(left_tok)
        rt = self.tok_emb(right_tok)
        pe = self.punct_emb(punct)
        x  = torch.cat([lc, rc, lt, rt, pe], dim=-1)
        return self.mlp(x).squeeze(-1)


# ── Trainer wrapper ───────────────────────────────────────────────────────────

class BiLSTMModel:
    def __init__(
        self,
        char_emb_dim: int = 32,
        tok_emb_dim: int = 64,
        lstm_hidden: int = 64,
        mlp_hidden: int = 128,
        dropout: float = 0.3,
        lr: float = 1e-3,
        batch_size: int = 256,
        epochs: int = 10,
        patience: int = 3,
        seed: int = 42,
    ) -> None:
        self.hparams = dict(
            char_emb_dim=char_emb_dim, tok_emb_dim=tok_emb_dim,
            lstm_hidden=lstm_hidden, mlp_hidden=mlp_hidden,
            dropout=dropout, lr=lr, batch_size=batch_size,
            epochs=epochs, patience=patience, seed=seed,
        )
        self.char_vocab: dict | None = None
        self.token_vocab: dict | None = None
        self.model: BiLSTMClassifier | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(
        self,
        train_cands: list[Candidate],
        dev_cands: list[Candidate] | None = None,
    ) -> "BiLSTMModel":
        hp = self.hparams
        _set_seed(hp["seed"])

        self.char_vocab, self.token_vocab = build_vocabs(train_cands)
        self.model = BiLSTMClassifier(
            char_vocab_size=len(self.char_vocab),
            token_vocab_size=len(self.token_vocab),
            char_emb_dim=hp["char_emb_dim"],
            tok_emb_dim=hp["tok_emb_dim"],
            lstm_hidden=hp["lstm_hidden"],
            mlp_hidden=hp["mlp_hidden"],
            dropout=hp["dropout"],
        ).to(self.device)

        train_ds = CandidateDataset(train_cands, self.char_vocab, self.token_vocab)
        train_dl = DataLoader(train_ds, batch_size=hp["batch_size"], shuffle=True)

        optim = torch.optim.Adam(self.model.parameters(), lr=hp["lr"])
        loss_fn = nn.BCEWithLogitsLoss()

        best_f1, patience_left = 0.0, hp["patience"]
        best_state = None

        for epoch in range(hp["epochs"]):
            self.model.train()
            total_loss = 0.0
            for batch in train_dl:
                lc, rc, lt, rt, pu, labels = [b.to(self.device) for b in batch]
                logits = self.model(lc, rc, lt, rt, pu)
                loss = loss_fn(logits, labels)
                optim.zero_grad()
                loss.backward()
                optim.step()
                total_loss += loss.item()

            if dev_cands:
                pred = self.predict(dev_cands)
                from mizosent.eval import prf1
                gold = [c.is_boundary for c in dev_cands]
                metrics = prf1(gold, pred)
                f1 = metrics["f1"]
                print(f"  Epoch {epoch+1}: loss={total_loss/len(train_dl):.4f}  dev_F1={f1:.4f}")
                if f1 > best_f1:
                    best_f1 = f1
                    best_state = {k: v.cpu() for k, v in self.model.state_dict().items()}
                    patience_left = hp["patience"]
                else:
                    patience_left -= 1
                    if patience_left == 0:
                        print(f"  Early stopping at epoch {epoch+1}")
                        break
            else:
                print(f"  Epoch {epoch+1}: loss={total_loss/len(train_dl):.4f}")

        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        return self

    @torch.no_grad()
    def predict(self, candidates: list[Candidate]) -> list[bool]:
        assert self.model is not None, "Call fit() first"
        self.model.eval()
        ds = CandidateDataset(candidates, self.char_vocab, self.token_vocab)
        dl = DataLoader(ds, batch_size=512, shuffle=False)
        preds: list[bool] = []
        for batch in dl:
            lc, rc, lt, rt, pu, _ = [b.to(self.device) for b in batch]
            logits = self.model(lc, rc, lt, rt, pu)
            preds.extend((logits > 0).cpu().tolist())
        return preds

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict":   self.model.state_dict(),
                "char_vocab":   self.char_vocab,
                "token_vocab":  self.token_vocab,
                "hparams":      self.hparams,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "BiLSTMModel":
        ckpt = torch.load(path, map_location="cpu")
        obj = cls(**ckpt["hparams"])
        obj.char_vocab  = ckpt["char_vocab"]
        obj.token_vocab = ckpt["token_vocab"]
        obj.model = BiLSTMClassifier(
            char_vocab_size=len(obj.char_vocab),
            token_vocab_size=len(obj.token_vocab),
            char_emb_dim=obj.hparams["char_emb_dim"],
            tok_emb_dim=obj.hparams["tok_emb_dim"],
            lstm_hidden=obj.hparams["lstm_hidden"],
            mlp_hidden=obj.hparams["mlp_hidden"],
            dropout=0.0,
        )
        obj.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        obj.model.load_state_dict(ckpt["state_dict"])
        obj.model.to(obj.device)
        return obj


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
