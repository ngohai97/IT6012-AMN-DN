"""Helpers for reading the lab dataset (``data/sessions.npz``) and its labels."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import BENIGN, DEFAULT_DATA, K_MAX, N_TDP


def load_sessions(path: str | Path | None = None):
    """Load the sessions dataset.

    Returns ``(X_uint8, y_str)`` where ``X_uint8`` has shape
    ``(N, N_TDP, K_MAX)`` and ``y_str`` is a numpy array of label strings.
    """
    path = Path(path or DEFAULT_DATA)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python synth_data.py` or "
            f"`python pcap_to_sessions.py` in the workspace root first."
        )
    d = np.load(path, allow_pickle=False)
    X = d["X"]
    y = d["y"].astype(str)
    return X, y


def ordered_labels(y) -> list[str]:
    """Return sorted unique labels with ``Benign`` first, then families A-Z."""
    labels = sorted(set(str(v) for v in y))
    families = [l for l in labels if l != BENIGN]
    return [BENIGN] + families if BENIGN in labels else families


def known_families(y) -> list[str]:
    """RAT family names present in the dataset (excluding Benign)."""
    return [l for l in ordered_labels(y) if l != BENIGN]
