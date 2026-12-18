"""Configuration for the RAT Scanner application.

The app lives in ``<workspace>/app``. It reuses the RATID lab code that sits
in the workspace root (``config.py``, ``model.py``, ``pcap_to_sessions.py``)
and the dataset produced by ``synth_data.py`` / ``pcap_to_sessions.py``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = APP_DIR.parent          # workspace root (contains config.py, ...)
PACKAGE_DIR = APP_DIR / "package"       # packaged model artifacts
DEFAULT_DATA = WORKSPACE_DIR / "data" / "sessions.npz"

# Make sure ``import config`` / ``import model`` resolve to the workspace lab
# modules rather than anything else when the app is launched from inside app/.
if str(WORKSPACE_DIR) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR))

# ---------------------------------------------------------------------------
# Model / packaging defaults
# ---------------------------------------------------------------------------
# Number of first TCP-data packets (TDPs) that represent one session.
N_TDP = 5
# Max payload bytes kept per TDP in the dataset.
K_MAX = 256
# Payload length the packaged model is trained on (paper uses 64/128/256).
K_DEFAULT = 256

# Training budget for the packaged models.  The lab already converges to
# >99.9% in a handful of epochs; keep it modest so packaging stays quick.
EPOCHS_BINARY = 8
EPOCHS_MULTICLASS = 12
BATCH_SIZE = 128
VAL_SIZE = 0.10
SEED = 42

# Benign label used in the dataset.
BENIGN = "Benign"

# Decision thresholds
RAT_THRESHOLD = 0.5        # P(RAT) >= threshold => flagged as trojan
# Minimum softmax confidence for naming a family.  Below this we still report
# the top family but mark it as "uncertain".
FAMILY_CONFIDENCE_MIN = 0.55

# File types that can be scanned as packet captures.
PCAP_EXTENSIONS = (".pcap", ".pcapng", ".cap")

# ---------------------------------------------------------------------------
# Packaging manifest file names
# ---------------------------------------------------------------------------
META_FILE = "meta.json"
BINARY_MODEL_FILE = "ratid_binary.keras"
MULTICLASS_MODEL_FILE = "ratid_multiclass.keras"

# ---------------------------------------------------------------------------
# UI strings (native Tkinter desktop app)
# ---------------------------------------------------------------------------
UI_TITLE = "RAT Scanner - Trojan / Remote Access Trojan detector"
UI_SUBTITLE = (
    "RATID CNN (Tran et al.) over the first 5 TCP-data packets of each "
    "session. Select a folder containing .pcap files to scan for trojans."
)
