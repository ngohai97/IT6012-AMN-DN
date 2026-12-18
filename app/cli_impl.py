"""Implementation of the folder scan CLI (kept separate to avoid cycles)."""
from __future__ import annotations

import json
from pathlib import Path

from . import config as C
from .core import TrojanDetector, iter_capture_files


def run_cli(folder: str, model_dir: str | None = None, as_json: bool = False,
            max_files: int | None = None) -> int:
    folder_p = Path(folder)
    if not folder_p.is_dir():
        print(f"error: not a directory: {folder_p}")
        return 1

    try:
        det = TrojanDetector(model_dir or C.PACKAGE_DIR)
    except Exception as e:
        print(f"error: cannot load model: {e}")
        return 1

    files = iter_capture_files(folder_p)
    if max_files is not None:
        files = files[:max_files]

    def cb(event, payload):
        if as_json:
            return
        if event == "file":
            if payload.get("skipped"):
                print(f"[skip]  {payload['file']}: no 5-TDP session")
            elif payload["is_trojan"]:
                print(f"[TROJAN] {payload['file']}: "
                      f"family={payload['family']} "
                      f"conf={payload['confidence']:.2%} "
                      f"P(RAT)={payload['rat_prob']:.2%} "
                      f"({payload['trojan_sessions']}/{payload['sessions']})")
            else:
                print(f"[clean] {payload['file']}: "
                      f"{payload['sessions']} sessions "
                      f"P(RAT)={payload['rat_prob']:.2%}")
        elif event == "error":
            print(f"[error] {payload['file']}: {payload['message']}")

    result = det.scan_folder(folder_p, progress_cb=cb)

    if as_json:
        print(json.dumps({
            "folder": str(result.folder),
            "has_trojan": result.has_trojan,
            "detected_families": result.detected_families,
            "total_sessions": result.total_sessions,
            "trojan_sessions": result.trojan_sessions,
            "files": [
                {
                    "file": str(r.path),
                    "sessions": r.n_sessions,
                    "is_trojan": r.is_trojan,
                    "family": r.family,
                    "confidence": r.family_confidence,
                    "rat_prob": r.rat_prob,
                    "error": r.error,
                }
                for r in result.file_results
            ],
        }, indent=2))
    else:
        if result.has_trojan:
            best_fam, best_conf = result.top_family
            print(f"\nTROJAN DETECTED in {len(files)} file(s): "
                  f"{', '.join(result.detected_families) or 'unknown'} "
                  f"(top: {best_fam} {best_conf:.2%})")
            print(f"Trojan sessions: {result.trojan_sessions} / "
                  f"{result.total_sessions}")
        else:
            print(f"\nNo trojan detected "
                  f"({len(files)} files, {result.total_sessions} sessions)")

    return 2 if result.has_trojan else 0
