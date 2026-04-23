#!/usr/bin/env python
"""Simple terminal demo for the LEXA project.

This demo is intentionally lightweight: it presents saved model results and
real transcript examples from the processed metadata so it can run even when
the full raw IEMOCAP release is not available locally.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from _bootstrap import ensure_venv

ensure_venv(script_file=__file__)

TARGET_EMOTIONS = ["ang", "hap", "neu", "sad", "exc", "fru"]


def resolve_path(project_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def print_section(title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))


def format_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a simple terminal demo for LEXA.")
    parser.add_argument("--metrics", type=str, default="results/metrics/metrics.json", help="Training metrics JSON")
    parser.add_argument(
        "--split-summary",
        type=str,
        default="results/metrics/split_summary.json",
        help="Dataset split summary JSON",
    )
    parser.add_argument(
        "--inference-metrics",
        type=str,
        default="results/metrics/test_metrics.json",
        help="Inference metrics JSON",
    )
    parser.add_argument(
        "--metadata-csv",
        type=str,
        default="data/processed/iemocap_metadata.csv",
        help="Processed metadata CSV",
    )
    parser.add_argument("--examples-per-label", type=int, default=1, help="Examples to print for each emotion label")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible examples")
    args = parser.parse_args()

    metrics_path = resolve_path(PROJECT_ROOT, args.metrics)
    split_summary_path = resolve_path(PROJECT_ROOT, args.split_summary)
    inference_metrics_path = resolve_path(PROJECT_ROOT, args.inference_metrics)
    metadata_path = resolve_path(PROJECT_ROOT, args.metadata_csv)
    raw_data_root = PROJECT_ROOT / "data" / "raw" / "IEMOCAP_full_release"

    for path in (metrics_path, split_summary_path, inference_metrics_path, metadata_path):
        if not path.exists():
            raise FileNotFoundError(f"Required demo file not found: {path}")

    metrics = load_json(metrics_path)
    split_summary = load_json(split_summary_path)
    inference_metrics = load_json(inference_metrics_path)
    metadata = pd.read_csv(metadata_path)
    metadata["text"] = metadata["text"].fillna("").astype(str).str.strip()
    metadata = metadata[metadata["emotion"].isin(TARGET_EMOTIONS)].copy()
    metadata = metadata[metadata["text"] != ""].copy()

    rng = random.Random(args.seed)

    print("=" * 72)
    print("LEXA SIMPLE DEMO")
    print("=" * 72)
    print("This is a presentation-mode demo using saved artifacts from the repo.")
    if raw_data_root.exists():
        print(f"Raw dataset detected: {raw_data_root}")
    else:
        print("Raw dataset not detected, so this demo shows saved results and metadata examples.")

    print_section("Model Snapshot")
    print(f"Train accuracy : {format_pct(metrics['train_accuracy'])}")
    print(f"Val accuracy   : {format_pct(metrics['val_accuracy'])}")
    print(f"Test accuracy  : {format_pct(metrics['test_accuracy'])}")
    print(f"Macro F1       : {format_pct(metrics['macro_f1'])}")
    print(f"Mean confidence: {format_pct(inference_metrics['mean_confidence'])}")

    print_section("Dataset Split")
    print(f"Train samples: {split_summary['train_samples']}")
    print(f"Val samples  : {split_summary['val_samples']}")
    print(f"Test samples : {split_summary['test_samples']}")
    print(f"Labels       : {', '.join(split_summary['labels'])}")

    print_section("Per-Class Test F1")
    report = metrics["classification_report"]
    rows = []
    for label in TARGET_EMOTIONS:
        stats = report.get(label, {})
        rows.append((label, stats.get("f1-score", 0.0), int(stats.get("support", 0))))
    rows.sort(key=lambda item: item[1], reverse=True)
    for label, f1_score, support in rows:
        print(f"{label:<4} F1={format_pct(f1_score):>6}  support={support}")

    print_section("Sample Utterances")
    for label in TARGET_EMOTIONS:
        sample_rows = metadata[metadata["emotion"] == label]
        if sample_rows.empty:
            continue
        records = sample_rows[["utterance", "text"]].drop_duplicates().to_dict("records")
        chosen = rng.sample(records, k=min(args.examples_per_label, len(records)))
        for item in chosen:
            print(f"[{label}] {item['utterance']}: {item['text']}")

    print_section("Demo Command")
    print("python scripts/demo.py")


if __name__ == "__main__":
    main()
