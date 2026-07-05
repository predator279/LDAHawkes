#!/usr/bin/env python3
"""
Compare predicted vs actual top words for a target year.

Usage:
  python compare_top_words.py
  python compare_top_words.py --year 2020 --topn 30
  python compare_top_words.py --model outputs/hawkes_model_2010_2020_tuned.pkl \
      --data outputs/processed_data_2010_2020_tuned.pkl
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from hawkes.torch_model import HawkesTopicModelTorch
from train import CONFIG


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare predicted vs actual top words")
    parser.add_argument("--year", type=int, default=CONFIG.get("prediction_year", 2020))
    parser.add_argument("--topn", type=int, default=CONFIG.get("prediction_topn", 30))
    parser.add_argument("--model", type=str, default=str(Path(CONFIG["model_save_path"])))
    parser.add_argument("--data", type=str, default=str(Path(CONFIG["data_save_path"])))
    parser.add_argument("--context-window", type=float, default=CONFIG.get("context_window", 1.0))
    parser.add_argument("--out-csv", type=str, default=None)
    parser.add_argument("--out-json", type=str, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_path = Path(args.data)
    model_path = Path(args.model)

    if not data_path.exists():
        print(f"Data file not found: {data_path}")
        return 1
    if not model_path.exists():
        print(f"Model file not found: {model_path}")
        return 1

    data = pickle.load(open(data_path, "rb"))
    beta = data["beta"]
    theta = data["theta"]
    times = data["times"]
    vocab = data["vocab"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HawkesTopicModelTorch(
        K=CONFIG["K"],
        beta=beta,
        theta=theta,
        times=times,
        citation_weight=CONFIG["citation_weight"],
        weibull_k=CONFIG["weibull_k"],
        weibull_lam=CONFIG["weibull_lam"],
        device=device,
    )

    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["state_dict"])

    t_star = float(args.year) + 0.5
    _, pi_k = model.predict_topic_intensity(t_star, context_window=args.context_window)
    pred_word = (pi_k @ beta)
    pred_word = pred_word / (pred_word.sum() + 1e-10)

    idx = np.where((times >= args.year) & (times < args.year + 1.0))[0]
    if len(idx) == 0:
        print(f"No documents found for year {args.year} in data.")
        return 1

    theta_mean = theta[idx].mean(axis=0)
    actual_word = (theta_mean @ beta)
    actual_word = actual_word / (actual_word.sum() + 1e-10)

    pred_top = pred_word.argsort()[::-1][: args.topn]
    actual_top = actual_word.argsort()[::-1][: args.topn]

    outputs_dir = Path(__file__).resolve().parent / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    out_csv = Path(args.out_csv) if args.out_csv else (
        outputs_dir / f"compare_top_words_{args.year}_top{args.topn}.csv"
    )
    out_json = Path(args.out_json) if args.out_json else (
        outputs_dir / f"compare_top_words_{args.year}_top{args.topn}.json"
    )

    print(f"Year: {args.year} | Top-N: {args.topn}")
    print("Rank | Predicted        | Actual")
    print("-----+------------------+------------------")
    for i in range(args.topn):
        pred_word_i = vocab[pred_top[i]]
        actual_word_i = vocab[actual_top[i]]
        print(f"{i+1:>4} | {pred_word_i:<16} | {actual_word_i}")

    overlap = len(set(pred_top) & set(actual_top)) / max(args.topn, 1)
    print(f"\nTop-N overlap: {overlap:.4f}")

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "predicted", "actual"])
        for i in range(args.topn):
            writer.writerow([i + 1, vocab[pred_top[i]], vocab[actual_top[i]]])

    json_payload = {
        "year": args.year,
        "topn": args.topn,
        "overlap": overlap,
        "predicted": [vocab[i] for i in pred_top],
        "actual": [vocab[i] for i in actual_top],
    }
    with open(out_json, "w") as f:
        json.dump(json_payload, f, indent=2)

    print(f"\nSaved CSV: {out_csv}")
    print(f"Saved JSON: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
