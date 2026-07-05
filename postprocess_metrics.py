#!/usr/bin/env python3
"""
Post-process LDA metrics (coherence, diversity) from the latest train log
and append them to outputs/eval_metrics.json.

Usage:
  python postprocess_metrics.py
  python postprocess_metrics.py /path/to/train_*.log
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def find_latest_log(outputs_dir: Path) -> Path:
    logs = sorted(outputs_dir.glob("train_*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not logs:
        raise FileNotFoundError(f"No train_*.log files in {outputs_dir}")
    return logs[0]


def main() -> int:
    base_dir = Path(__file__).resolve().parent
    outputs_dir = base_dir / "outputs"

    if len(sys.argv) > 1:
        log_path = Path(sys.argv[1]).expanduser()
    else:
        log_path = find_latest_log(outputs_dir)

    if not log_path.exists():
        print(f"Log not found: {log_path}")
        return 1

    text = log_path.read_text(errors="ignore")
    coh_matches = re.findall(r"NPMI Coherence:\s*([-0-9.]+)", text)
    div_matches = re.findall(r"Topic Diversity:\s*([-0-9.]+)", text)

    if not coh_matches or not div_matches:
        print("No LDA coherence/diversity found in log. Run after LDA completes.")
        return 1

    lda_coh = float(coh_matches[-1])
    lda_div = float(div_matches[-1])

    metrics_path = outputs_dir / "eval_metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
    else:
        metrics = {}

    metrics["lda_coherence_metric"] = "c_npmi"
    metrics["lda_coherence_npmi"] = lda_coh
    metrics["lda_topic_diversity"] = lda_div
    metrics["lda_metrics_log"] = str(log_path)

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Updated {metrics_path} with LDA coherence/diversity from {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
