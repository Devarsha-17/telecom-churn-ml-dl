"""Read-only access to the raw Expresso CSV. The raw file is never modified."""
import hashlib
from pathlib import Path

import pandas as pd

from .config import RAW_CSV, RAW_DTYPES


def load_raw(path=None, nrows=None) -> pd.DataFrame:
    """Load the raw CSV with original (upper-case) column names and compact dtypes."""
    path = Path(path or RAW_CSV)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Place Train.csv in data/raw/ "
            "or set the CHURN_RAW_CSV environment variable."
        )
    return pd.read_csv(path, dtype=RAW_DTYPES, nrows=nrows)


def file_fingerprint(path=None) -> dict:
    """SHA-256 + size, recorded so every result can be traced to the exact input file."""
    path = Path(path or RAW_CSV).resolve()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return {"file_name": path.name, "size_bytes": path.stat().st_size, "sha256": h.hexdigest()}
