from pathlib import Path


def project_root() -> Path:
    """Return the repository root."""
    return Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    return project_root() / "data"


def raw_data_dir() -> Path:
    return data_dir() / "raw"


def processed_data_dir() -> Path:
    return data_dir() / "processed"


def results_dir() -> Path:
    return project_root() / "results"


def checkpoints_dir() -> Path:
    return results_dir() / "checkpoints"


def metrics_dir() -> Path:
    return results_dir() / "metrics"


def plots_dir() -> Path:
    return results_dir() / "plots"
