import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from _bootstrap import ensure_venv

ensure_venv(module_name="src.inference")

from src.data.dataset import IEMOCAPDataset, collate_batch
from src.models.lexa import LEXAFramework
from src.utils.plotting import plot_confusion_matrix

TARGET_EMOTIONS = ["ang", "hap", "neu", "sad", "exc", "fru"]


def resolve_path(project_root: Path, value: str) -> Path:
    """Resolve CLI paths relative to the project root unless already absolute."""
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def main() -> None:
    parser = argparse.ArgumentParser(description="Inference using saved LEXA checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to saved checkpoint")
    parser.add_argument("--metadata-csv", type=str, default="data/processed/iemocap_metadata.csv", help="Metadata CSV path")
    parser.add_argument("--data-root", type=str, default="data/raw/IEMOCAP_full_release", help="Dataset root path")
    parser.add_argument("--test-split", type=float, default=0.2, help="Test split ratio")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--output-dir", type=str, default="results", help="Output directory for results")
    args = parser.parse_args()

    project_root = PROJECT_ROOT
    checkpoint_path = resolve_path(project_root, args.checkpoint)
    metadata_path = resolve_path(project_root, args.metadata_csv)
    data_root = resolve_path(project_root, args.data_root)
    output_root = resolve_path(project_root, args.output_dir)
    metrics_dir = output_root / "metrics"
    plots_dir = output_root / "plots"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_path}")
    if not data_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {data_root}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    metadata = pd.read_csv(metadata_path)
    metadata["text"] = metadata["text"].fillna("")
    metadata = metadata[metadata["emotion"].isin(TARGET_EMOTIONS)].copy()

    label_map = {label: idx for idx, label in enumerate(TARGET_EMOTIONS)}
    print(f"Emotions: {TARGET_EMOTIONS} (n={len(TARGET_EMOTIONS)})")

    _, test_meta = train_test_split(
        metadata,
        test_size=args.test_split,
        random_state=42,
        stratify=metadata["emotion"],
    )
    test_meta.reset_index(drop=True, inplace=True)

    test_dataset = IEMOCAPDataset(test_meta, data_root, label_map)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)

    print(f"Test samples: {len(test_dataset)}")

    model = LEXAFramework(num_classes=len(TARGET_EMOTIONS)).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    all_preds = []
    all_labels = []
    all_confidences = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Inference"):
            texts = batch["texts"]
            audio = batch["audio"].to(device)
            video = batch["video"].to(device)
            labels = batch["labels"].to(device)

            output = model(texts, audio, video)
            preds = output["emotion_pred"]
            confidences = output["confidence"]

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_confidences.extend(confidences.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_confidences = np.array(all_confidences)

    accuracy = np.mean(all_preds == all_labels) if len(all_labels) else 0.0
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(TARGET_EMOTIONS))))
    report = classification_report(all_labels, all_preds, target_names=TARGET_EMOTIONS, output_dict=True, zero_division=0)

    metrics = {
        "accuracy": float(accuracy),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "labels": TARGET_EMOTIONS,
        "classification_report": report,
        "mean_confidence": float(all_confidences.mean()) if len(all_confidences) else 0.0,
    }

    metrics_path = metrics_dir / "test_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    plot_confusion_matrix(cm, TARGET_EMOTIONS, plots_dir / "test_confusion_matrix.png")

    print("\n✓ Inference complete (LEXA with all 11 stages)")
    print(f"  Test Accuracy: {accuracy:.4f}")
    print(f"  Macro F1: {metrics['macro_f1']:.4f}")
    print(f"  Mean Confidence: {metrics['mean_confidence']:.4f}")
    print(f"  Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()
