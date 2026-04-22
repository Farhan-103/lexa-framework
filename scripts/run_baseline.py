#!/usr/bin/env python
"""Convenience script to run the baseline training with reasonable defaults."""

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from _bootstrap import ensure_venv

ensure_venv(script_file=__file__)


def main() -> None:
    root = PROJECT_ROOT

    # Determine Python executable
    env_python = root / ".venv" / "Scripts" / "python.exe"
    python_cmd = str(env_python) if env_python.exists() else sys.executable

    print("=" * 60)
    print("IEMOCAP Baseline Training")
    print("=" * 60)

    # Train
    print("\n[1/2] Training baseline with MiniLM + CNN...")
    result = subprocess.run(
        [
            python_cmd,
            "-m",
            "src.train",
            "--epochs", "20",
            "--batch-size", "16",
            "--data-root", "data/raw/IEMOCAP_full_release",
            "--metadata-csv", "data/processed/iemocap_metadata.csv",
            "--output-dir", "results",
        ],
        cwd=str(root),
    )
    if result.returncode != 0:
        print("❌ Training failed")
        sys.exit(1)

    # Inference
    print("\n[2/2] Running inference on test set...")
    result = subprocess.run(
        [
            python_cmd,
            "-m",
            "src.inference",
            "--checkpoint", "results/checkpoints/best_model.pt",
            "--data-root", "data/raw/IEMOCAP_full_release",
            "--metadata-csv", "data/processed/iemocap_metadata.csv",
            "--test-split", "0.20",
        ],
        cwd=str(root),
    )
    if result.returncode != 0:
        print("❌ Inference failed")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("✓ Complete! Results in: results/")
    print("=" * 60)


if __name__ == "__main__":
    main()
