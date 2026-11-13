"""
Evaluation: boundary-level P/R/F1, abbreviation hard-subset, McNemar test,
error analysis CSV.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Sequence

from mizosent.candidates import Candidate

# ── Abbreviation category patterns (for hard-subset breakdown) ──────────────

_ABBREV_CATS = {
    "no_number":    re.compile(r"^No$", re.I),
    "initial":      re.compile(r"^[A-Z]$"),
    "currency_rs":  re.compile(r"^Rs$"),
    "title":        re.compile(r"^(Dr|Mr|Mrs|Ms|Prof|Rev|Er|Adv)$"),
    "ordinal":      re.compile(r"^\d+(st|nd|rd|th)?$"),
    "decimal_ctx":  re.compile(r"^\d+$"),
    "multi_dot":    re.compile(r"\."),         # token already has a dot
    "org":          re.compile(r"^(Ltd|Inc|Co|Govt|Dept|Sl|MP|MLA|IAS|IPS|gen)$"),
}


def _abbrev_category(left_token: str) -> str | None:
    tok = left_token.rstrip(".")
    for cat, pat in _ABBREV_CATS.items():
        if pat.search(tok):
            return cat
    return None


# ── Core metrics ─────────────────────────────────────────────────────────────

def prf1(gold: Sequence[bool], pred: Sequence[bool]) -> dict[str, float]:
    tp = sum(g and p for g, p in zip(gold, pred))
    fp = sum(not g and p for g, p in zip(gold, pred))
    fn = sum(g and not p for g, p in zip(gold, pred))
    tn = sum(not g and not p for g, p in zip(gold, pred))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) else 0.0)
    # negative class (non-boundary) metrics
    neg_p = tn / (tn + fn) if (tn + fn) else 0.0
    neg_r = tn / (tn + fp) if (tn + fp) else 0.0
    neg_f1 = (2 * neg_p * neg_r / (neg_p + neg_r)) if (neg_p + neg_r) else 0.0
    macro_f1 = round((f1 + neg_f1) / 2, 4)
    return {
        "precision": round(precision, 4),
        "recall":    round(recall,    4),
        "f1":        round(f1,        4),
        "macro_f1":  macro_f1,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "support": sum(gold),
    }


def always_true_baseline(gold: Sequence[bool]) -> dict[str, float]:
    """Trivial majority-class baseline — always predict boundary."""
    return prf1(gold, [True] * len(gold))


def abbrev_subset_metrics(
    candidates: list[Candidate],
    gold: Sequence[bool],
    pred: Sequence[bool],
) -> dict[str, dict]:
    """
    For each abbreviation category, compute error rate on NEGATIVE candidates
    (is_boundary=False) within that category. A 'miss' means we predicted True
    (false boundary) on a non-boundary abbreviation candidate.
    """
    cat_stats: dict[str, dict[str, int]] = {}
    for c, g, p in zip(candidates, gold, pred):
        if g:
            continue  # only look at true negatives (abbrev/decimal/etc.)
        cat = _abbrev_category(c.left_token)
        if cat is None:
            cat = "other_negative"
        if cat not in cat_stats:
            cat_stats[cat] = {"total": 0, "errors": 0}
        cat_stats[cat]["total"] += 1
        if p:  # predicted boundary on a non-boundary → false positive / error
            cat_stats[cat]["errors"] += 1

    result = {}
    for cat, s in cat_stats.items():
        result[cat] = {
            "total":      s["total"],
            "errors":     s["errors"],
            "error_rate": round(s["errors"] / s["total"], 4) if s["total"] else 0.0,
        }
    return result


def mcnemar(
    gold: Sequence[bool],
    pred_a: Sequence[bool],
    pred_b: Sequence[bool],
) -> dict[str, float]:
    """McNemar's test comparing model A vs B. Returns chi2 and p-value."""
    from scipy.stats import chi2 as chi2_dist

    # b = A correct, B wrong; c = A wrong, B correct
    b = sum(g == a and g != bb for g, a, bb in zip(gold, pred_a, pred_b))
    c = sum(g != a and g == bb for g, a, bb in zip(gold, pred_a, pred_b))
    n = b + c
    if n == 0:
        return {"b": 0, "c": 0, "chi2": 0.0, "p": 1.0}
    # continuity-corrected McNemar
    chi2 = (abs(b - c) - 1) ** 2 / n
    p = 1 - chi2_dist.cdf(chi2, df=1)
    return {"b": b, "c": c, "chi2": round(chi2, 4), "p": round(p, 4)}


# ── Reporting ─────────────────────────────────────────────────────────────────

def evaluate(
    candidates: list[Candidate],
    pred: Sequence[bool],
    *,
    model_name: str = "model",
    results_dir: Path | None = None,
    compare_pred: Sequence[bool] | None = None,
    compare_name: str = "baseline",
) -> dict:
    gold = [c.is_boundary for c in candidates]
    metrics = prf1(gold, pred)
    abbrev = abbrev_subset_metrics(candidates, gold, pred)
    result = {
        "model": model_name,
        "metrics": metrics,
        "abbrev_subset": abbrev,
    }
    if compare_pred is not None:
        result["mcnemar_vs_" + compare_name] = mcnemar(gold, list(compare_pred), list(pred))

    if results_dir is not None:
        results_dir.mkdir(parents=True, exist_ok=True)
        out = results_dir / f"{model_name}.json"
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        _write_errors(candidates, gold, pred, model_name, results_dir)

    return result


def _write_errors(
    candidates: list[Candidate],
    gold: list[bool],
    pred: list[bool],
    model_name: str,
    results_dir: Path,
) -> None:
    path = results_dir / f"{model_name}_errors.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["error_type", "left_token", "punct", "left_context", "right_context"])
        for c, g, p in zip(candidates, gold, pred):
            if g == p:
                continue
            etype = "FP" if p and not g else "FN"
            writer.writerow([etype, c.left_token, c.punct,
                             c.left_context[-40:], c.right_context[:40]])


def print_report(result: dict) -> None:
    m = result["metrics"]
    print(f"\n{'='*50}")
    print(f"Model : {result['model']}")
    print(f"P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}  MacroF1={m['macro_f1']:.4f}")
    print(f"TP={m['tp']}  FP={m['fp']}  FN={m['fn']}  TN={m['tn']}  Support={m['support']}")
    if result.get("abbrev_subset"):
        print("\nAbbreviation hard-subset error rates:")
        for cat, s in sorted(result["abbrev_subset"].items()):
            if s["total"] > 0:
                print(f"  {cat:20s}  errors={s['errors']:4d}/{s['total']:4d}"
                      f"  rate={s['error_rate']:.4f}")
    for k, v in result.items():
        if k.startswith("mcnemar"):
            print(f"\n{k}: chi2={v['chi2']}  p={v['p']}")
    print("=" * 50)
