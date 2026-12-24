
from pathlib import Path
import pandas as pd


# Locate the GRID repository beside RiftTrace
PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRID_ROOT = (
    PROJECT_ROOT.parent
    / "stl-hackathon-2026-grid-starter"
)

LOL_FOLDER = GRID_ROOT / "lol"
META_FOLDER = GRID_ROOT / "meta"


def check_grid_dataset():
    """Check whether the expected GRID folders exist."""

    return {
        "grid_folder": GRID_ROOT.exists(),
        "lol_folder": LOL_FOLDER.exists(),
        "metadata_folder": META_FOLDER.exists(),
        "series_index": (LOL_FOLDER / "series.csv").exists(),
    }


def load_series_index():
    """Load the League of Legends series index."""

    series_file = LOL_FOLDER / "series.csv"

    if not series_file.exists():
        raise FileNotFoundError(
            f"Series index not found: {series_file}"
        )

    return pd.read_csv(series_file)


def load_metadata_table(filename):
    """Load a metadata CSV by filename."""

    file_path = META_FOLDER / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {file_path}"
        )

    return pd.read_csv(file_path)


def load_all_metadata():
    """Load available metadata tables."""

    metadata = {}

    for file_path in META_FOLDER.glob("*.csv"):
        metadata[file_path.stem] = pd.read_csv(file_path)

    return metadata
