# LEXA Setup Guide

This guide matches the standard project structure used in the repository.

## 1. Create an isolated environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If you prefer a helper script:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/bootstrap_env.ps1
```

## 1.5 Run the simplest demo

If you want a quick presentation-style run before setting up the raw dataset:

```powershell
.\.venv\Scripts\python.exe scripts/demo.py
```

This uses saved metrics and processed metadata already in the repository.

The demo is a presentation wrapper around the saved results. It does not retrain the model, but it is useful when you want to show:

- train, validation, and test metrics
- per-class F1 scores
- example utterances from the processed metadata
- the lightweight baseline behavior without requiring the full raw dataset

## 2. Prepare the dataset

The repository expects the archive `IEMOCAP_full_release.tar.gz` in the project root.

```powershell
python scripts/setup_data.py
```

This will:

- extract the archive into `data/raw/IEMOCAP_full_release/`
- build `data/processed/iemocap_metadata.csv`
- keep the 6-class emotion set: `ang`, `hap`, `neu`, `sad`, `exc`, `fru`
- filter out rare labels like `xxx`, `oth`, `dis`, `fea`, and `sur`

## 3. Train the model

```powershell
python -m src.train --epochs 20 --batch-size 16 --data-root data/raw/IEMOCAP_full_release --metadata-csv data/processed/iemocap_metadata.csv --output-dir results
```

Artifacts are written to:

- `results/checkpoints/best_model.pt`
- `results/metrics/metrics.json`
- `results/metrics/split_summary.json`
- `results/plots/confusion_matrix.png`
- `results/plots/label_distribution.png`
- `results/plots/training_curves.png`

## 4. Run inference

```powershell
python -m src.inference --checkpoint results/checkpoints/best_model.pt --data-root data/raw/IEMOCAP_full_release --metadata-csv data/processed/iemocap_metadata.csv --test-split 0.20
```

This writes:

- `results/metrics/test_metrics.json`
- `results/plots/test_confusion_matrix.png`

To print sample-level test predictions and explainability details:

```powershell
.\.venv\Scripts\python.exe -m src.inference --checkpoint results/checkpoints/best_model.pt --data-root data/raw/IEMOCAP_full_release --metadata-csv data/processed/iemocap_metadata.csv --test-split 0.20 --show-samples 5
```

This additionally writes:

- `results/metrics/test_sample_predictions.json`

If the raw dataset folder is missing, use the fallback mode:

```powershell
.\.venv\Scripts\python.exe -m src.inference --checkpoint results/checkpoints/best_model.pt --data-root data/raw/IEMOCAP_full_release --metadata-csv data/processed/iemocap_metadata.csv --test-split 0.20 --show-samples 5 --allow-missing-audio
```

Fallback mode is meant for demo purposes only. It uses metadata from the test split and zeroed audio features so the prediction and explainability flow can still run.

## 5. One-command run

```powershell
python scripts/run_baseline.py
```

## 6. Report and Demo Notes

For the stage-by-stage explanation, result interpretation, and future work wording, see [LEXA_IMPLEMENTATION_AND_FUTURE_WORK.md](LEXA_IMPLEMENTATION_AND_FUTURE_WORK.md).

The current repo is intentionally kept as a lightweight baseline prototype:

- text and audio are real inputs
- video is present as a lightweight placeholder branch
- the demo and saved outputs are meant for presentation and reporting
- the implementation stays easy to run on the capstone timeline

## Folder layout

```text
lexa/
├── data/
│   ├── raw/
│   │   └── IEMOCAP_full_release/
│   └── processed/
│       └── iemocap_metadata.csv
├── results/
│   ├── checkpoints/
│   ├── metrics/
│   └── plots/
├── scripts/
└── src/
```

The current repository also includes `scripts/demo.py` and `results/metrics/test_sample_predictions.json` as part of the presentation and explainability flow.

## Troubleshooting

- If the dataset is missing, rerun `python scripts/setup_data.py`.
- If training is slow, reduce `--batch-size`.
- If you want a different output folder, pass `--output-dir <path>` to `src.train` and `src.inference`.
- If `src.inference` fails because `data/raw/IEMOCAP_full_release` is missing, rerun it with `--allow-missing-audio` for the demo fallback mode.
