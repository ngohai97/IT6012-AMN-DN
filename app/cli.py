"""Command-line interface for the RAT scanner (no UI required)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import config as C
from .cli_impl import run_cli


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(
        prog="rat-scanner",
        description="Scan a folder of .pcap files for Remote Access Trojans "
                    "using the packaged RATID CNN.",
    )
    ap.add_argument("folder", nargs="?", help="folder containing capture files")
    ap.add_argument("--model-dir", default=str(C.PACKAGE_DIR),
                    help="packaged model directory")
    ap.add_argument("--json", action="store_true", help="emit JSON result")
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--upload", default=None,
                    help="scan a single capture file instead of a folder")
    args = ap.parse_args(argv)

    if args.upload:
        from .core import TrojanDetector
        det = TrojanDetector(args.model_dir)
        fr = det.scan_bytes(Path(args.upload).read_bytes())
        if args.json:
            print(json.dumps({
                "file": args.upload, "is_trojan": fr.is_trojan,
                "family": fr.family, "confidence": fr.family_confidence,
                "rat_prob": fr.rat_prob, "sessions": fr.n_sessions,
                "error": fr.error,
            }, indent=2))
        else:
            _print_file_result(fr)
        return 0 if not fr.is_trojan else 2

    if not args.folder:
        ap.error("provide a folder path (or --upload <file>)")
    return run_cli(args.folder, args.model_dir, args.json, args.max_files)


def _print_file_result(fr):
    if fr.error:
        print(f"[skip] {fr.path.name}: {fr.error}")
    elif fr.is_trojan:
        print(f"[TROJAN] {fr.path.name}: family={fr.family} "
              f"conf={fr.family_confidence:.2%} P(RAT)={fr.rat_prob:.2%}")
    else:
        print(f"[clean ] {fr.path.name}: {fr.n_sessions} sessions "
              f"P(RAT)={fr.rat_prob:.2%}")


if __name__ == "__main__":
    sys.exit(main())
