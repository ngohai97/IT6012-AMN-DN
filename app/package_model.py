"""Train the RATID models on the lab dataset and package them for the app.

Outputs (into ``app/package/``):
    ratid_binary.keras      - Benign vs RAT CNN
    ratid_multiclass.keras  - Benign + 19 known RAT families CNN
    meta.json               - class names, k, thresholds, training metrics

Run from the workspace root:
    python -m app.package_model
    python -m app.package_model --epochs 3 --k 128    # quick rebuild
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Allow running as `python app/package_model.py` as well as `python -m app...`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402

from app import config as C  # noqa: E402
from app.dataset import known_families, load_sessions, ordered_labels  # noqa: E402


def build_ratid(k: int, n_classes: int, n_tdp: int = C.N_TDP,
                dropout: float = 0.5):
    """RATID CNN (same architecture as workspace model.py)."""
    from tensorflow import keras
    from tensorflow.keras import layers

    model = keras.Sequential([
        layers.Input(shape=(n_tdp, k, 1)),
        layers.Conv2D(64, (3, 3), activation="relu", name="conv1"),
        layers.MaxPooling2D((1, 2), name="pool1"),
        layers.Conv2D(128, (3, 3), activation="relu", name="conv2"),
        layers.MaxPooling2D((1, 2), name="pool2"),
        layers.Flatten(name="flatten"),
        layers.Dense(256, activation="relu", name="dense"),
        layers.Dropout(dropout, name="dropout"),
        layers.Dense(n_classes, activation="softmax", name="output"),
    ], name=f"RATID_k{k}")
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def _prepare(X_uint8: np.ndarray, k: int) -> np.ndarray:
    return (X_uint8[:, :, :k].astype(np.float32) / 255.0)[..., None]


def package(data_path: str | None = None, out_dir: str | None = None,
            k: int = C.K_DEFAULT, epochs_bin: int = C.EPOCHS_BINARY,
            epochs_mc: int = C.EPOCHS_MULTICLASS) -> dict:
    """Train and save both models; return the metadata dict."""
    import tensorflow as tf
    from sklearn.model_selection import train_test_split

    tf.random.set_seed(C.SEED)
    np.random.seed(C.SEED)

    data_path = Path(data_path or C.DEFAULT_DATA)
    out_dir = Path(out_dir or C.PACKAGE_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_sessions(data_path)
    print(f"[package] dataset: {X.shape}, labels: {len(set(y))}")
    print(f"[package] k={k}, epochs_bin={epochs_bin}, epochs_mc={epochs_mc}")

    # Multiclass label list: Benign first, then every RAT family A-Z.
    class_names = ordered_labels(y)
    families = [c for c in class_names if c != C.BENIGN]
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    y_mc = np.array([name_to_idx[v] for v in y], dtype=np.int64)
    y_bin = (y != C.BENIGN).astype(np.int64)

    # Stratified split: 80% train/val, 20% held-out test.
    Xtr, Xte, ytr_mc, yte_mc, ytr_bin, yte_bin = train_test_split(
        X, y_mc, y_bin, test_size=0.20, stratify=y_mc,
        random_state=C.SEED)
    Xa, Xv, ya_mc, yv_mc, ya_bin, yv_bin = train_test_split(
        Xtr, ytr_mc, ytr_bin, test_size=C.VAL_SIZE, stratify=ytr_mc,
        random_state=C.SEED)

    Xa_p, Xv_p, Xte_p = _prepare(Xa, k), _prepare(Xv, k), _prepare(Xte, k)

    # ---------------- binary ----------------
    print(f"[package] training binary model ({len(Xa_p)} train / {len(Xv_p)} val)")
    t0 = time.time()
    bin_model = build_ratid(k, 2)
    bin_model.fit(Xa_p, ya_bin, validation_data=(Xv_p, yv_bin),
                  epochs=epochs_bin, batch_size=C.BATCH_SIZE, verbose=2)
    p = bin_model.predict(Xte_p, verbose=0)[:, 1]
    bin_acc = float(((p >= C.RAT_THRESHOLD).astype(int) == yte_bin).mean())
    print(f"[package] binary test accuracy: {bin_acc:.4f} ({time.time()-t0:.0f}s)")

    # ---------------- multiclass ----------------
    print(f"[package] training multiclass model "
          f"({len(Xa_p)} train / {len(Xv_p)} val, {len(class_names)} classes)")
    t0 = time.time()
    mc_model = build_ratid(k, len(class_names))
    mc_model.fit(Xa_p, ya_mc, validation_data=(Xv_p, yv_mc),
                 epochs=epochs_mc, batch_size=C.BATCH_SIZE, verbose=2)
    pred_mc = mc_model.predict(Xte_p, verbose=0).argmax(1)
    mc_acc = float((pred_mc == yte_mc).mean())
    print(f"[package] multiclass test accuracy: {mc_acc:.4f} "
          f"({time.time()-t0:.0f}s)")

    # ---------------- save ----------------
    bin_path = out_dir / C.BINARY_MODEL_FILE
    mc_path = out_dir / C.MULTICLASS_MODEL_FILE
    bin_model.save(bin_path)
    mc_model.save(mc_path)

    meta = {
        "app": "rat-scanner",
        "version": "1.0.0",
        "k": int(k),
        "n_tdp": int(C.N_TDP),
        "k_max": int(C.K_MAX),
        "class_names": class_names,
        "families": families,
        "benign_label": C.BENIGN,
        "rat_threshold": C.RAT_THRESHOLD,
        "family_confidence_min": C.FAMILY_CONFIDENCE_MIN,
        "metrics": {
            "binary_test_accuracy": bin_acc,
            "multiclass_test_accuracy": mc_acc,
        },
        "training": {
            "seed": C.SEED,
            "epochs_binary": epochs_bin,
            "epochs_multiclass": epochs_mc,
            "batch_size": C.BATCH_SIZE,
        },
        "files": {
            "binary": C.BINARY_MODEL_FILE,
            "multiclass": C.MULTICLASS_MODEL_FILE,
        },
    }
    (out_dir / C.META_FILE).write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[package] saved to {out_dir}")
    return meta


def main():
    ap = argparse.ArgumentParser(description="Package the RATID models for the app.")
    ap.add_argument("--data", default=None, help="path to sessions.npz")
    ap.add_argument("--out", default=None, help="output package directory")
    ap.add_argument("--k", type=int, default=C.K_DEFAULT)
    ap.add_argument("--epochs_bin", type=int, default=C.EPOCHS_BINARY)
    ap.add_argument("--epochs_mc", type=int, default=C.EPOCHS_MULTICLASS)
    args = ap.parse_args()
    package(args.data, args.out, args.k, args.epochs_bin, args.epochs_mc)


if __name__ == "__main__":
    main()
