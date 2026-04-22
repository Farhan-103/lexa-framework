import argparse
import json
import warnings
from pathlib import Path
import sys
from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from _bootstrap import ensure_venv

ensure_venv(module_name="src.train")

from src.data.dataset import IEMOCAPDataset, collate_batch
from src.models.lexa import LEXAFramework
from src.utils.plotting import plot_confusion_matrix, plot_label_distribution, plot_training_history

warnings.filterwarnings("ignore")

TARGET_EMOTIONS = ["ang", "hap", "neu", "sad", "exc", "fru"]


def resolve_path(project_root: Path, value: str) -> Path:
    """Resolve CLI paths relative to the project root unless already absolute."""
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def train_epoch(
    model: LEXAFramework,
    dataloader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    optimizer: optim.Adam,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    for batch in tqdm(dataloader, desc="Training", leave=False):
        texts = batch["texts"]
        audio = batch["audio"].to(device)
        video = batch["video"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        output = model(texts, audio, video)
        logits = output["emotion_logits"]
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    train_accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    return total_loss / max(len(dataloader), 1), train_accuracy


def evaluate(
    model: LEXAFramework,
    dataloader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    device: torch.device,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            texts = batch["texts"]
            audio = batch["audio"].to(device)
            video = batch["video"].to(device)
            labels = batch["labels"].to(device)

            output = model(texts, audio, video)
            logits = output["emotion_logits"]
            loss = criterion(logits, labels)
            total_loss += loss.item()

            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    accuracy = np.mean(all_preds == all_labels) if len(all_labels) else 0.0
    loss_avg = total_loss / max(len(dataloader), 1)
    return loss_avg, accuracy, all_preds, all_labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LEXA framework (all 11 stages from implement.txt).")
    parser.add_argument("--data-root", type=str, default="data/raw/IEMOCAP_full_release", help="Dataset root path")
    parser.add_argument("--metadata-csv", type=str, default="data/processed/iemocap_metadata.csv", help="Metadata CSV path")
    parser.add_argument("--output-dir", type=str, default="results", help="Output directory for checkpoints and metrics")
    parser.add_argument("--epochs", type=int, default=20, help="Maximum epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--patience", type=int, default=3, help="Early stopping patience")
    args = parser.parse_args()

    project_root = PROJECT_ROOT
    metadata_path = resolve_path(project_root, args.metadata_csv)
    data_root = resolve_path(project_root, args.data_root)
    output_root = resolve_path(project_root, args.output_dir)
    checkpoints_dir = output_root / "checkpoints"
    metrics_dir = output_root / "metrics"
    plots_dir = output_root / "plots"
    for folder in (checkpoints_dir, metrics_dir, plots_dir):
        folder.mkdir(parents=True, exist_ok=True)

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_path}")
    if not data_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {data_root}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'=' * 70}")
    print("LEXA Framework Training (All 11 Stages)")
    print(f"{'=' * 70}")
    print(f"Device: {device}")

    metadata = pd.read_csv(metadata_path)
    metadata["text"] = metadata["text"].fillna("")
    metadata = metadata[metadata["emotion"].isin(TARGET_EMOTIONS)].copy()

    emotion_labels = TARGET_EMOTIONS
    label_map = {label: idx for idx, label in enumerate(emotion_labels)}
    print(f"Emotions: {emotion_labels} (n={len(emotion_labels)})\n")

    train_meta, test_meta = train_test_split(
        metadata,
        test_size=0.2,
        random_state=42,
        stratify=metadata["emotion"],
    )
    train_meta, val_meta = train_test_split(
        train_meta,
        test_size=0.2,
        random_state=42,
        stratify=train_meta["emotion"],
    )

    train_meta.reset_index(drop=True, inplace=True)
    val_meta.reset_index(drop=True, inplace=True)
    test_meta.reset_index(drop=True, inplace=True)

    train_dataset = IEMOCAPDataset(train_meta, data_root, label_map)
    val_dataset = IEMOCAPDataset(val_meta, data_root, label_map)
    test_dataset = IEMOCAPDataset(test_meta, data_root, label_map)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}\n")

    model = LEXAFramework(num_classes=len(emotion_labels)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    best_val_accuracy = -1.0
    patience_counter = 0
    best_checkpoint_path = checkpoints_dir / "best_model.pt"

    training_history = {
        "epochs": [],
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }

    print(f"{'Epoch':<8} {'Train Loss':<12} {'Train Acc':<12} {'Val Loss':<12} {'Val Acc':<12}")
    print(f"{'-' * 70}")

    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)

        print(f"{epoch + 1:<8} {train_loss:<12.4f} {train_acc:<12.4f} {val_loss:<12.4f} {val_acc:<12.4f}", end="")

        training_history["epochs"].append(epoch + 1)
        training_history["train_loss"].append(float(train_loss))
        training_history["train_accuracy"].append(float(train_acc))
        training_history["val_loss"].append(float(val_loss))
        training_history["val_accuracy"].append(float(val_acc))

        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), best_checkpoint_path)
            print(" ✓ (best)")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(" (early stop)")
                break
            print()

    print(f"{'-' * 70}\n")

    model.load_state_dict(torch.load(best_checkpoint_path, map_location=device))
    test_loss, test_accuracy, test_preds, test_labels = evaluate(model, test_loader, criterion, device)

    cm = confusion_matrix(test_labels, test_preds, labels=list(range(len(emotion_labels))))
    report = classification_report(test_labels, test_preds, target_names=emotion_labels, output_dict=True, zero_division=0)

    metrics = {
        "train_accuracy": float(training_history["train_accuracy"][-1]),
        "val_accuracy": float(training_history["val_accuracy"][-1]),
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "labels": emotion_labels,
        "classification_report": report,
        "training_history": training_history,
    }

    metrics_path = metrics_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    split_summary = {
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "test_samples": len(test_dataset),
        "labels": emotion_labels,
    }
    with (metrics_dir / "split_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(split_summary, handle, indent=2)

    plot_confusion_matrix(cm, emotion_labels, plots_dir / "confusion_matrix.png")
    plot_label_distribution(metadata["emotion"], plots_dir / "label_distribution.png")
    plot_training_history(training_history, plots_dir / "training_curves.png")

    print(f"{'=' * 70}")
    print("Final Results:")
    print(f"{'=' * 70}")
    print(f"Train Accuracy:  {training_history['train_accuracy'][-1]:.4f}")
    print(f"Val Accuracy:    {training_history['val_accuracy'][-1]:.4f}")
    print(f"Test Accuracy:   {test_accuracy:.4f}")
    print(f"Test Loss:       {test_loss:.4f}")
    print(f"Macro F1:        {metrics['macro_f1']:.4f}")
    print(f"\nCheckpoint: {best_checkpoint_path}")
    print(f"Metrics:    {metrics_path}")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
