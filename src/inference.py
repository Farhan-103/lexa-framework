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
    parser.add_argument("--show-samples", type=int, default=5, help="Number of test samples to print with explanations")
    parser.add_argument(
        "--allow-missing-audio",
        action="store_true",
        help="Allow a metadata-only test demo when raw audio files are unavailable",
    )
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
    if not data_root.exists() and not args.allow_missing_audio:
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

    if data_root.exists():
        print(f"Dataset root: {data_root}")
    else:
        print("Dataset root not found; running metadata-only test demo with zeroed audio features.")

    test_dataset = IEMOCAPDataset(test_meta, data_root, label_map, allow_missing_audio=args.allow_missing_audio)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)

    print(f"Test samples: {len(test_dataset)}")

    model = LEXAFramework(num_classes=len(TARGET_EMOTIONS)).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    all_preds = []
    all_labels = []
    all_confidences = []
    sample_outputs = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Inference"):
            utterances = batch["utterances"]
            texts = batch["texts"]
            audio = batch["audio"].to(device)
            video = batch["video"].to(device)
            labels = batch["labels"].to(device)

            output = model(texts, audio, video)
            preds = output["emotion_pred"]
            confidences = output["confidence"]
            reliability = output["reliability_scores"]
            explanations = output["explanations"]
            cause_data = output["cause_data"]

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_confidences.extend(confidences.cpu().numpy())

            for index in range(len(texts)):
                cause_scores = cause_data["cause_scores"][index].detach().cpu().numpy().tolist()
                top_cause_score = float(cause_scores[0]) if cause_scores else 0.0
                sample_outputs.append(
                    {
                        "utterance": utterances[index],
                        "text": texts[index],
                        "true_label": TARGET_EMOTIONS[int(labels[index].item())],
                        "predicted_label": TARGET_EMOTIONS[int(preds[index].item())],
                        "confidence": float(confidences[index].item()),
                        "correct": bool(preds[index].item() == labels[index].item()),
                        "reliability": {
                            "text": float(reliability["text_reliability"][index].item()),
                            "audio": float(reliability["audio_reliability"][index].item()),
                            "video": float(reliability["video_reliability"][index].item()),
                        },
                        "top_cause_score": top_cause_score,
                        "explanation": explanations[index],
                    }
                )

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
    sample_predictions_path = metrics_dir / "test_sample_predictions.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    with sample_predictions_path.open("w", encoding="utf-8") as handle:
        json.dump(sample_outputs, handle, indent=2)

    plot_confusion_matrix(cm, TARGET_EMOTIONS, plots_dir / "test_confusion_matrix.png")

    print("\nInference complete (LEXA with all 11 stages)")
    print(f"  Test Accuracy: {accuracy:.4f}")
    print(f"  Macro F1: {metrics['macro_f1']:.4f}")
    print(f"  Mean Confidence: {metrics['mean_confidence']:.4f}")
    print(f"  Metrics saved to: {metrics_path}")
    print(f"  Sample predictions saved to: {sample_predictions_path}")

    samples_to_show = max(0, min(args.show_samples, len(sample_outputs)))
    if samples_to_show:
        print("\nSample test predictions with explainability:")
        for sample in sample_outputs[:samples_to_show]:
            print(f"  - {sample['utterance']} | true={sample['true_label']} pred={sample['predicted_label']} confidence={sample['confidence']:.2%}")
            print(f"    text: {sample['text']}")
            print(
                "    reliability: "
                f"text={sample['reliability']['text']:.3f}, "
                f"audio={sample['reliability']['audio']:.3f}, "
                f"video={sample['reliability']['video']:.3f}"
            )
            print(f"    explanation: {sample['explanation']}")


if __name__ == "__main__":
    main()
