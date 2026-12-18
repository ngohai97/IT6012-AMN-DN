"""Core detection logic: packet-capture session extraction + model inference.

This module is framework-light on purpose: it can be imported by the
Tkinter desktop UI, the CLI, or the training/packaging script.  TensorFlow is
imported lazily so the pure session-extraction helpers work even without TF
installed.
"""
from __future__ import annotations

import os
import socket
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from .config import BENIGN, K_DEFAULT, K_MAX, N_TDP, PCAP_EXTENSIONS

# ---------------------------------------------------------------------------
# Session extraction (mirrors pcap_to_sessions.py in the workspace root)
# ---------------------------------------------------------------------------


def _open_pcap_reader(f):
    """Open a pcap or pcapng stream and return a dpkt reader."""
    import dpkt

    magic = f.read(4)
    f.seek(0)
    if magic == b"\x0a\x0d\x0d\x0a":
        return dpkt.pcapng.Reader(f)
    return dpkt.pcap.Reader(f)


def _ip_to_str(raw) -> str:
    try:
        return socket.inet_ntop(socket.AF_INET, raw)
    except ValueError:
        return socket.inet_ntop(socket.AF_INET6, raw)


def extract_sessions_from_bytes(buf: bytes, n_tdp: int = N_TDP,
                                kmax: int = K_MAX) -> list[np.ndarray]:
    """Extract TCP sessions from an in-memory pcap/pcapng byte buffer.

    Returns a list of ``(n_tdp, kmax)`` uint8 matrices.
    """
    import dpkt

    flows: "OrderedDict[tuple, list[bytes]]" = OrderedDict()
    try:
        reader = _open_pcap_reader(_BytesReader(buf))
    except Exception:
        return []

    try:
        for _ts, pktbuf in reader:
            try:
                eth = dpkt.ethernet.Ethernet(pktbuf)
                ip = eth.data
                if not isinstance(ip, (dpkt.ip.IP, dpkt.ip6.IP6)):
                    continue
                tcp = ip.data
                if not isinstance(tcp, dpkt.tcp.TCP):
                    continue
            except Exception:
                continue
            payload = bytes(tcp.data)
            if len(payload) == 0:            # only TCP data packets (TDP)
                continue
            a = (_ip_to_str(ip.src), int(tcp.sport))
            b = (_ip_to_str(ip.dst), int(tcp.dport))
            key = (a, b) if a <= b else (b, a)   # bidirectional flow
            lst = flows.setdefault(key, [])
            if len(lst) < n_tdp:
                lst.append(payload)
    except Exception:
        # truncated / corrupt capture: keep whatever was parsed so far
        pass

    sessions = []
    for payloads in flows.values():
        if len(payloads) < n_tdp:
            continue
        m = np.zeros((n_tdp, kmax), dtype=np.uint8)
        for i, p in enumerate(payloads[:n_tdp]):
            p = p[:kmax]
            m[i, :len(p)] = np.frombuffer(p, dtype=np.uint8)
        sessions.append(m)
    return sessions


def extract_sessions_from_file(path: str | Path, n_tdp: int = N_TDP,
                               kmax: int = K_MAX) -> list[np.ndarray]:
    """Extract TCP sessions from a .pcap/.pcapng/.cap file on disk."""
    path = Path(path)
    try:
        buf = path.read_bytes()
    except OSError:
        return []
    return extract_sessions_from_bytes(buf, n_tdp=n_tdp, kmax=kmax)


class _BytesReader:
    """Minimal file-like wrapper so dpkt can read an in-memory buffer."""

    def __init__(self, data: bytes):
        import io
        self._bio = io.BytesIO(data)

    def read(self, n: int = -1) -> bytes:
        return self._bio.read(n)

    def seek(self, *args) -> int:
        return self._bio.seek(*args)

    def tell(self) -> int:
        return self._bio.tell()


# ---------------------------------------------------------------------------
# Folder scanning
# ---------------------------------------------------------------------------


@dataclass
class FileScanResult:
    """Result of scanning a single capture file."""
    path: Path
    n_sessions: int = 0
    is_trojan: bool = False
    rat_prob: float = 0.0
    family: str = BENIGN
    family_confidence: float = 0.0
    family_scores: list[tuple[str, float]] = field(default_factory=list)
    error: str | None = None


@dataclass
class FolderScanResult:
    """Aggregated scan result for a folder."""
    folder: Path
    file_results: list[FileScanResult] = field(default_factory=list)
    total_sessions: int = 0
    trojan_sessions: int = 0

    @property
    def has_trojan(self) -> bool:
        return self.trojan_sessions > 0 or any(r.is_trojan for r in self.file_results)

    @property
    def detected_families(self) -> list[str]:
        seen: list[str] = []
        for r in self.file_results:
            if r.is_trojan and r.family not in seen:
                seen.append(r.family)
        return seen

    @property
    def top_family(self) -> tuple[str, float]:
        """(family, max confidence) among trojan-positive files."""
        best = (None, 0.0)
        for r in self.file_results:
            if r.is_trojan and r.family_confidence > best[1]:
                best = (r.family, r.family_confidence)
        return best  # type: ignore[return-value]


def iter_capture_files(folder: str | Path,
                       exts: tuple[str, ...] = PCAP_EXTENSIONS) -> list[Path]:
    """Recursively list capture files inside ``folder`` (sorted, deterministic)."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    out: list[Path] = []
    for root, _dirs, files in os.walk(folder):
        for fn in sorted(files):
            if fn.lower().endswith(exts):
                out.append(Path(root) / fn)
    return sorted(out)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


class TrojanDetector:
    """Wraps the packaged RATID models and answers trojan / family queries."""

    def __init__(self, model_dir: str | Path, k: int | None = None,
                 threshold: float | None = None,
                 family_confidence_min: float | None = None,
                 verbose: bool = False):
        import json

        from .config import (BINARY_MODEL_FILE, FAMILY_CONFIDENCE_MIN,
                             META_FILE, MULTICLASS_MODEL_FILE, RAT_THRESHOLD)

        model_dir = Path(model_dir)
        meta_path = model_dir / META_FILE
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Packaged model not found in {model_dir}. Run "
                f"`python -m app.package_model` first."
            )
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.k = int(k or self.meta.get("k", K_DEFAULT))
        self.threshold = float(threshold if threshold is not None
                               else self.meta.get("rat_threshold", RAT_THRESHOLD))
        self.family_confidence_min = float(
            family_confidence_min if family_confidence_min is not None
            else self.meta.get("family_confidence_min", FAMILY_CONFIDENCE_MIN)
        )
        self.class_names: list[str] = list(self.meta["class_names"])
        self.families: list[str] = [c for c in self.class_names if c != BENIGN]
        self.verbose = verbose

        import tensorflow as tf
        self._tf = tf
        self.binary_model = tf.keras.models.load_model(
            model_dir / BINARY_MODEL_FILE, compile=False)
        self.multiclass_model = tf.keras.models.load_model(
            model_dir / MULTICLASS_MODEL_FILE, compile=False)
        if self.verbose:
            print(f"[detector] loaded k={self.k}, "
                  f"{len(self.families)} families, "
                  f"threshold={self.threshold}")

    # -- representation ----------------------------------------------------
    def _prepare(self, X_uint8: np.ndarray) -> np.ndarray:
        """uint8 (N, n_tdp, kmax) -> float32 (N, n_tdp, k, 1) in [0,1]."""
        X = X_uint8[:, :, :self.k].astype(np.float32) / 255.0
        return X[..., None]

    # -- batching ----------------------------------------------------------
    def _predict_batched(self, model, X: np.ndarray,
                         batch_size: int = 256) -> np.ndarray:
        out = []
        for i in range(0, len(X), batch_size):
            out.append(model(X[i:i + batch_size], training=False).numpy())
        return np.concatenate(out, axis=0) if out else np.zeros(
            (0, model.output_shape[-1]), np.float32)

    # -- per-session -------------------------------------------------------
    def predict_sessions(self, sessions: Iterable[np.ndarray],
                         batch_size: int = 256) -> list[dict]:
        """Return a list of per-session predictions (dicts)."""
        sessions = list(sessions)
        if not sessions:
            return []
        X = self._prepare(np.stack(sessions))
        rat_probs = self._predict_batched(self.binary_model, X,
                                          batch_size)[:, 1]
        mc_probs = self._predict_batched(self.multiclass_model, X,
                                         batch_size)
        results = []
        for i in range(len(sessions)):
            prob = float(rat_probs[i])
            is_trojan = prob >= self.threshold
            scores = mc_probs[i]
            order = np.argsort(scores)[::-1]
            top_idx = int(order[0])
            top_family = self.class_names[top_idx]
            top_conf = float(scores[top_idx])
            # Rank only RAT families for naming (Benign excluded from naming)
            fam_scores = [(self.class_names[int(j)], float(scores[j]))
                          for j in order
                          if self.class_names[int(j)] != BENIGN][:5]
            family = top_family if top_family != BENIGN else (
                fam_scores[0][0] if fam_scores else BENIGN)
            confidence = top_conf
            results.append({
                "is_trojan": bool(is_trojan),
                "rat_prob": prob,
                "family": family,
                "family_confidence": confidence,
                "family_certain": confidence >= self.family_confidence_min,
                "top_families": fam_scores,
            })
        return results

    # -- folder ------------------------------------------------------------
    def scan_folder(self, folder: str | Path, progress_cb=None,
                    max_files: int | None = None) -> FolderScanResult:
        """Scan every capture file in ``folder``.

        ``progress_cb(event_type, payload)`` is called as work progresses so
        the UI can stream log lines.  Events:
          ("start", folder_info_dict)
          ("file", {file, sessions, ...})
          ("error", {file, message})
          ("done", summary_dict)
        """
        folder = Path(folder)
        result = FolderScanResult(folder=folder)
        files = iter_capture_files(folder)
        if max_files is not None:
            files = files[:max_files]

        if progress_cb:
            progress_cb("start", {"folder": str(folder), "n_files": len(files)})

        for idx, fpath in enumerate(files, 1):
            rel = fpath.relative_to(folder) if folder in fpath.parents or \
                fpath.parent == folder else fpath
            try:
                sessions = extract_sessions_from_file(
                    fpath, n_tdp=N_TDP, kmax=K_MAX)
            except Exception as e:  # pragma: no cover - defensive
                fr = FileScanResult(path=fpath, error=str(e))
                result.file_results.append(fr)
                if progress_cb:
                    progress_cb("error", {"file": str(fpath), "message": str(e)})
                continue

            if not sessions:
                fr = FileScanResult(path=fpath, n_sessions=0,
                                    error="no complete 5-TDP sessions")
                result.file_results.append(fr)
                if progress_cb:
                    progress_cb("file", {"file": str(rel), "sessions": 0,
                                         "is_trojan": False,
                                         "skipped": True, "index": idx,
                                         "total": len(files)})
                continue

            preds = self.predict_sessions(sessions)
            n_trojan = sum(1 for p in preds if p["is_trojan"])
            # Pick the strongest trojan-positive session (or the majority).
            if n_trojan:
                trojan_preds = [p for p in preds if p["is_trojan"]]
                best = max(trojan_preds, key=lambda p: p["family_confidence"])
                fam, conf = best["family"], best["family_confidence"]
            else:
                best = max(preds, key=lambda p: p["rat_prob"])
                fam, conf = BENIGN, best["family_confidence"]
            fr = FileScanResult(
                path=fpath,
                n_sessions=len(sessions),
                is_trojan=n_trojan > 0,
                rat_prob=max(p["rat_prob"] for p in preds),
                family=fam,
                family_confidence=conf,
                family_scores=best["top_families"],
            )
            result.file_results.append(fr)
            result.total_sessions += len(sessions)
            result.trojan_sessions += n_trojan
            if progress_cb:
                progress_cb("file", {
                    "file": str(rel), "sessions": len(sessions),
                    "trojan_sessions": n_trojan,
                    "is_trojan": fr.is_trojan, "rat_prob": fr.rat_prob,
                    "family": fr.family, "confidence": fr.family_confidence,
                    "index": idx, "total": len(files), "skipped": False,
                })

        if progress_cb:
            progress_cb("done", {
                "n_files": len(files),
                "total_sessions": result.total_sessions,
                "trojan_sessions": result.trojan_sessions,
                "has_trojan": result.has_trojan,
                "families": result.detected_families,
            })
        return result

    # -- single buffer (for uploaded pcap) ---------------------------------
    def scan_bytes(self, buf: bytes) -> FileScanResult:
        sessions = extract_sessions_from_bytes(buf, n_tdp=N_TDP, kmax=K_MAX)
        fr = FileScanResult(path=Path("<upload>"), n_sessions=len(sessions))
        if not sessions:
            fr.error = "no complete 5-TDP sessions in upload"
            return fr
        preds = self.predict_sessions(sessions)
        n_trojan = sum(1 for p in preds if p["is_trojan"])
        best = max(preds, key=lambda p: p["rat_prob"])
        fr.is_trojan = n_trojan > 0
        fr.rat_prob = best["rat_prob"]
        fr.family_scores = best["top_families"]
        if n_trojan:
            best_t = max((p for p in preds if p["is_trojan"]),
                         key=lambda p: p["family_confidence"])
            fr.family = best_t["family"]
            fr.family_confidence = best_t["family_confidence"]
        else:
            fr.family = BENIGN
            fr.family_confidence = best["family_confidence"]
        return fr
