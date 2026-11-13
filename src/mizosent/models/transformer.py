"""
Transformer-based sentence boundary classifier for Mizo.

Architecture:
  - AutoTokenizer tokenizes each candidate as "{left_context}{punct} {right_context}"
  - AutoModelForSequenceClassification(num_labels=2) fine-tuned end-to-end
  - Manual training loop with AdamW + linear warmup + gradient clipping
  - Early stopping on dev F1 with patience
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from mizosent.candidates import Candidate

# ── Dataset ───────────────────────────────────────────────────────────────────

_NO_DECAY = {"bias", "LayerNorm.weight", "layer_norm.weight"}


class CandidateTextDataset(Dataset):
    def __init__(
        self,
        candidates: list[Candidate],
        tokenizer: AutoTokenizer,
        max_length: int = 128,
    ) -> None:
        self.candidates = candidates
        self.tok = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.candidates)

    def __getitem__(self, idx: int) -> dict:
        c = self.candidates[idx]
        text = c.left_context + c.punct + " " + c.right_context
        enc = self.tok(text, truncation=True, max_length=self.max_length)
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": int(c.is_boundary),
        }


def _make_collate_fn(tokenizer: AutoTokenizer):
    def collate_fn(batch: list[dict]) -> dict:
        labels = torch.tensor(
            [item.pop("labels") for item in batch], dtype=torch.long
        )
        padded = tokenizer.pad(batch, return_tensors="pt")
        padded["labels"] = labels
        return padded
    return collate_fn


# ── Main model class ──────────────────────────────────────────────────────────

class TransformerModel:
    def __init__(
        self,
        model_name: str = "xlm-roberta-base",
        lr: float = 2e-5,
        batch_size: int = 32,
        epochs: int = 5,
        patience: int = 2,
        max_length: int = 128,
        seed: int = 42,
    ) -> None:
        self.hparams = dict(
            model_name=model_name,
            lr=lr,
            batch_size=batch_size,
            epochs=epochs,
            patience=patience,
            max_length=max_length,
            seed=seed,
        )
        self.tokenizer: AutoTokenizer | None = None
        self.model: AutoModelForSequenceClassification | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(
        self,
        train_cands: list[Candidate],
        dev_cands: list[Candidate] | None = None,
    ) -> "TransformerModel":
        hp = self.hparams
        _set_seed(hp["seed"])

        self.tokenizer = AutoTokenizer.from_pretrained(hp["model_name"])
        self.model = AutoModelForSequenceClassification.from_pretrained(
            hp["model_name"], num_labels=2
        ).to(self.device)

        train_ds = CandidateTextDataset(train_cands, self.tokenizer, hp["max_length"])
        train_dl = DataLoader(
            train_ds,
            batch_size=hp["batch_size"],
            shuffle=True,
            collate_fn=_make_collate_fn(self.tokenizer),
        )

        decay_params = [
            p for n, p in self.model.named_parameters()
            if p.requires_grad and not any(nd in n for nd in _NO_DECAY)
        ]
        no_decay_params = [
            p for n, p in self.model.named_parameters()
            if p.requires_grad and any(nd in n for nd in _NO_DECAY)
        ]
        optimizer = AdamW(
            [
                {"params": decay_params, "weight_decay": 0.01},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=hp["lr"],
            eps=1e-8,
        )

        total_steps = len(train_dl) * hp["epochs"]
        warmup_steps = max(1, int(0.1 * total_steps))
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        best_f1, patience_left = 0.0, hp["patience"]
        best_state: dict | None = None

        for epoch in range(hp["epochs"]):
            self.model.train()
            total_loss = 0.0

            pbar = tqdm(train_dl, desc=f"Epoch {epoch + 1}/{hp['epochs']}", leave=False)
            for batch in pbar:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                loss = outputs.loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

                total_loss += loss.item()
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            avg_loss = total_loss / len(train_dl)

            if dev_cands:
                pred = self.predict(dev_cands)
                from mizosent.eval import prf1
                gold = [c.is_boundary for c in dev_cands]
                metrics = prf1(gold, pred)
                f1 = metrics["f1"]
                print(f"  Epoch {epoch + 1}: loss={avg_loss:.4f}  dev_F1={f1:.4f}")
                if f1 > best_f1:
                    best_f1 = f1
                    best_state = {k: v.cpu() for k, v in self.model.state_dict().items()}
                    patience_left = hp["patience"]
                else:
                    patience_left -= 1
                    if patience_left == 0:
                        print(f"  Early stopping at epoch {epoch + 1}")
                        break
            else:
                print(f"  Epoch {epoch + 1}: loss={avg_loss:.4f}")

        if best_state is not None:
            self.model.load_state_dict(
                {k: v.to(self.device) for k, v in best_state.items()}
            )
        return self

    @torch.no_grad()
    def predict(self, candidates: list[Candidate]) -> list[bool]:
        assert self.model is not None, "Call fit() or load() first"
        self.model.eval()

        ds = CandidateTextDataset(candidates, self.tokenizer, self.hparams["max_length"])
        dl = DataLoader(
            ds,
            batch_size=self.hparams["batch_size"] * 2,
            shuffle=False,
            collate_fn=_make_collate_fn(self.tokenizer),
        )

        preds: list[bool] = []
        for batch in dl:
            batch = {k: v.to(self.device) for k, v in batch.items() if k != "labels"}
            outputs = self.model(**batch)
            predicted = outputs.logits.argmax(dim=-1)
            preds.extend(predicted.bool().cpu().tolist())
        return preds

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        (path / "meta.json").write_text(
            json.dumps(self.hparams, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> "TransformerModel":
        path = Path(path)
        hparams = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        obj = cls(**hparams)
        obj.tokenizer = AutoTokenizer.from_pretrained(path)
        obj.model = AutoModelForSequenceClassification.from_pretrained(path)
        obj.model.to(obj.device)
        return obj


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
