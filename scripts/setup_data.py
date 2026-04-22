from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from _bootstrap import ensure_venv

ensure_venv(script_file=__file__)

from src.data.processing import extract_dataset, build_metadata
from src.utils.paths import processed_data_dir, project_root, raw_data_dir


def main() -> None:
    root = project_root()
    archive = root / "IEMOCAP_full_release.tar.gz"
    extract_root = raw_data_dir() / "IEMOCAP_full_release"

    if not archive.exists():
        raise FileNotFoundError(f"Dataset archive not found: {archive}")

    print(f"Extracting dataset from {archive} to {extract_root.parent}")
    extract_dataset(archive, extract_root)

    metadata_path = processed_data_dir() / "iemocap_metadata.csv"
    print(f"Building metadata CSV at {metadata_path}")
    build_metadata(extract_root, metadata_path)
    print("Done.")


if __name__ == "__main__":
    main()
