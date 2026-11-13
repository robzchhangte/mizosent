"""Command-line entry point for MizoSBD."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

RESULTS_DIR = Path(__file__).parents[2] / "results"
CACHE_DIR   = Path(__file__).parents[2] / "results" / "candidates"

_STATELESS = {"rule_based", "naive_rule", "spacy_sentencizer", "sat_wtp"}
_ALL_MODELS = ["naive_rule", "spacy_sentencizer", "punkt", "rule_based",
               "logreg", "crf", "bilstm", "transformer", "sat_wtp"]


def cmd_build_dataset(args: argparse.Namespace) -> None:
    from mizosent.candidates import build_dataset, dataset_stats, save_dataset
    for split in ("train", "dev", "test"):
        print(f"Building {split} candidates...")
        cands = build_dataset(split, seed=args.seed)
        stats = dataset_stats(cands)
        print(f"  {split}: {stats}")
        out = CACHE_DIR / f"{split}_candidates.jsonl"
        save_dataset(cands, out)
        print(f"  Saved to {out}")


def cmd_train(args: argparse.Namespace) -> None:
    if args.model in _STATELESS:
        print(f"{args.model} has no training step.")
        return

    from mizosent.candidates import load_dataset
    train_cands = load_dataset(CACHE_DIR / "train_candidates.jsonl")

    if args.model == "punkt":
        from mizosent.models.punkt_spacy import PunktModel
        model = PunktModel()
        model.fit(split="train")
        model.save(RESULTS_DIR / "punkt_model.pkl")
        print("Punkt model saved.")

    elif args.model == "crf":
        from mizosent.models.crf import CRFModel
        model = CRFModel()
        model.fit(train_cands)
        model.save(RESULTS_DIR / "crf_model.pkl")
        print("CRF model saved.")

    elif args.model == "logreg":
        from mizosent.models.crf import LogRegModel
        model = LogRegModel()
        model.fit(train_cands)
        model.save(RESULTS_DIR / "logreg_model.pkl")
        print("LogReg model saved.")

    elif args.model == "bilstm":
        dev_cands = load_dataset(CACHE_DIR / "dev_candidates.jsonl")
        from mizosent.models.bilstm import BiLSTMModel
        model = BiLSTMModel(seed=args.seed)
        model.fit(train_cands, dev_cands)
        model.save(RESULTS_DIR / "bilstm_model.pt")
        print("BiLSTM model saved.")

    elif args.model == "transformer":
        dev_cands = load_dataset(CACHE_DIR / "dev_candidates.jsonl")
        from mizosent.models.transformer import TransformerModel
        model = TransformerModel(model_name=args.model_name, seed=args.seed)
        model.fit(train_cands, dev_cands)
        model.save(RESULTS_DIR / "transformer_model")
        print("Transformer model saved.")

    else:
        raise ValueError(f"Unknown model: {args.model}")


def cmd_eval(args: argparse.Namespace) -> None:
    from mizosent.candidates import load_dataset
    from mizosent.eval import evaluate, print_report

    test_cands = load_dataset(CACHE_DIR / "test_candidates.jsonl")

    if args.model == "naive_rule":
        from mizosent.models.punkt_spacy import NaiveRuleModel
        pred = NaiveRuleModel().predict(test_cands)

    elif args.model == "spacy_sentencizer":
        from mizosent.models.punkt_spacy import SpacySentencizerModel
        pred = SpacySentencizerModel().predict(test_cands)

    elif args.model == "punkt":
        from mizosent.models.punkt_spacy import PunktModel
        model = PunktModel.load(RESULTS_DIR / "punkt_model.pkl")
        pred = model.predict(test_cands)

    elif args.model == "rule_based":
        from mizosent.models.rule_based import predict_batch
        pred = predict_batch(test_cands)

    elif args.model == "crf":
        from mizosent.models.crf import CRFModel
        pred = CRFModel.load(RESULTS_DIR / "crf_model.pkl").predict(test_cands)

    elif args.model == "logreg":
        from mizosent.models.crf import LogRegModel
        pred = LogRegModel.load(RESULTS_DIR / "logreg_model.pkl").predict(test_cands)

    elif args.model == "bilstm":
        from mizosent.models.bilstm import BiLSTMModel
        pred = BiLSTMModel.load(RESULTS_DIR / "bilstm_model.pt").predict(test_cands)

    elif args.model == "transformer":
        from mizosent.models.transformer import TransformerModel
        pred = TransformerModel.load(RESULTS_DIR / "transformer_model").predict(test_cands)

    elif args.model == "sat_wtp":
        from mizosent.models.sat_wtp import SaTWtPModel
        pred = SaTWtPModel().predict(test_cands)

    else:
        raise ValueError(f"Unknown model: {args.model}")

    result = evaluate(test_cands, pred, model_name=args.model, results_dir=RESULTS_DIR)
    print_report(result)


def cmd_split(args: argparse.Namespace) -> None:
    from mizosent import split_sentences
    
    # Read input
    if args.input_file == "-":
        text = sys.stdin.read()
    else:
        with open(args.input_file, encoding="utf-8") as f:
            text = f.read()
            
    # Split sentences
    sentences = split_sentences(text)
    
    # Write output
    if args.output == "-":
        for sent in sentences:
            sys.stdout.write(sent + "\n")
    else:
        with open(args.output, "w", encoding="utf-8") as f:
            for sent in sentences:
                f.write(sent + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(prog="mizosent")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-dataset", help="Build candidate datasets from splits")
    p_build.add_argument("--seed", type=int, default=42)

    p_train = sub.add_parser("train", help="Train a model")
    p_train.add_argument("--model", required=True, choices=_ALL_MODELS)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--model-name", default="xlm-roberta-base",
                         help="HuggingFace model name for transformer")

    p_eval = sub.add_parser("eval", help="Evaluate a model on the test set")
    p_eval.add_argument("--model", required=True, choices=_ALL_MODELS)

    p_split = sub.add_parser("split", help="Split text from a file or stdin into sentences (one per line)")
    p_split.add_argument("input_file", nargs="?", default="-", help="Input file path (default: stdin)")
    p_split.add_argument("--output", "-o", default="-", help="Output file path (default: stdout)")

    args = parser.parse_args()
    if args.command == "build-dataset":
        cmd_build_dataset(args)
    elif args.command == "train":
        cmd_train(args)
    elif args.command == "eval":
        cmd_eval(args)
    elif args.command == "split":
        cmd_split(args)


if __name__ == "__main__":
    main()
