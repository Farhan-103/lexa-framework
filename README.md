# LEXA

LEXA is a lightweight multimodal emotion recognition pipeline for IEMOCAP. The repository follows a standard ML project layout with separated data, model, stage, utility, script, and results folders.

## What It Does

- extracts and indexes IEMOCAP utterance data
- trains a 6-class emotion model for `ang`, `hap`, `neu`, `sad`, `exc`, and `fru`
- saves checkpoints, metrics, and plots in a structured results tree
- supports standalone inference from a saved checkpoint

## Project Structure

```text
lexa/
├── IEMOCAP_full_release.tar.gz
├── README.md
├── SETUP.md
├── implement.txt
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── IEMOCAP_full_release/
│   └── processed/
│       └── iemocap_metadata.csv
├── results/
│   ├── checkpoints/
│   │   └── best_model.pt
│   ├── metrics/
│   │   ├── metrics.json
│   │   ├── split_summary.json
│   │   └── test_metrics.json
│   └── plots/
│       ├── confusion_matrix.png
│       ├── label_distribution.png
│       ├── training_curves.png
│       └── test_confusion_matrix.png
├── scripts/
│   ├── bootstrap_env.ps1
│   ├── run_baseline.py
│   └── setup_data.py
└── src/
    ├── data/
    ├── models/
    ├── stages/
    └── utils/
```

## Environment

Create an isolated environment with:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Or run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/bootstrap_env.ps1
```

## Data Preparation

Extract the dataset and build metadata:

```powershell
python scripts/setup_data.py
```

This creates:

- `data/raw/IEMOCAP_full_release/`
- `data/processed/iemocap_metadata.csv`

## Training

```powershell
python -m src.train --epochs 20 --batch-size 16 --data-root data/raw/IEMOCAP_full_release --metadata-csv data/processed/iemocap_metadata.csv --output-dir results
```

Outputs:

- `results/checkpoints/best_model.pt`
- `results/metrics/metrics.json`
- `results/metrics/split_summary.json`
- `results/plots/confusion_matrix.png`
- `results/plots/label_distribution.png`
- `results/plots/training_curves.png`

## Inference

```powershell
python -m src.inference --checkpoint results/checkpoints/best_model.pt --data-root data/raw/IEMOCAP_full_release --metadata-csv data/processed/iemocap_metadata.csv --test-split 0.20
```

This writes:

- `results/metrics/test_metrics.json`
- `results/plots/test_confusion_matrix.png`

## Convenience Runner

Run training and inference back-to-back:

```powershell
python scripts/run_baseline.py
```

## Notes

- The pipeline uses a 6-class IEMOCAP setup.
- Rare labels like `xxx`, `oth`, `dis`, `fea`, and `sur` are filtered out by default.
- Relative paths are resolved from the repository root by default.
- The project keeps generated outputs under `results/` so the layout stays predictable.

## Report Notes

For the implementation summary, stage-by-stage flow, results interpretation, and future work wording, see [LEXA_IMPLEMENTATION_AND_FUTURE_WORK.md](LEXA_IMPLEMENTATION_AND_FUTURE_WORK.md).
