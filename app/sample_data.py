"""Generate sample .pcap files for testing the scanner.

We take a few real sessions from the lab dataset (``data/sessions.npz``),
wire them into valid Ethernet/IP/TCP packets/pcap files so the scanner's
``extract_sessions_from_file`` path can be exercised end-to-end without
running any malware.

Output layout (under ``app/sample_data/``):
    <family>/<family>_000.pcap      (one or more sessions per file)
    Benign/Benign_000.pcap
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

from . import config as C
from .dataset import load_sessions, known_families

# ---------------------------------------------------------------------------
# Minimal pcap writer (Ethernet + IPv4 + TCP, one packet per record)
# ---------------------------------------------------------------------------
_PCAP_LINK_ETHERNET = 1
_PCAP_MAGIC = 0xA1B2C3D4
_PCAP_SNAPLEN = 65535


def _checksum(data: bytes) -> int:
    if len(data) % 2:
        data += b"\x00"
    s = sum(struct.unpack(f"!{len(data)//2}H", data))
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    return (~s) & 0xFFFF


def _ipv4(src: int, dst: int, proto: int, payload: bytes) -> bytes:
    ver_ihl = 0x45
    total_len = 20 + len(payload)
    hdr = struct.pack("!BBHHHBBHII", ver_ihl, 0, total_len, 0, 0, 64,
                      proto, 0, src, dst)
    chk = _checksum(hdr)
    hdr = struct.pack("!BBHHHBBHII", ver_ihl, 0, total_len, 0, 0, 64,
                      proto, chk, src, dst)
    return hdr + payload


def _tcp(sport: int, dport: int, payload: bytes, seq: int = 1,
         ack: int = 1, flags: int = 0x18) -> bytes:
    doff = 5 << 4
    hdr = struct.pack("!HHIIBBHHH", sport, dport, seq, ack, doff, flags,
                      65535, 0, 0)
    pseudo = struct.pack("!IIBBH", 0x0A000000, 0x0A000001, 0, 6,
                         20 + len(payload))
    chk = _checksum(pseudo + hdr + payload)
    hdr = struct.pack("!HHIIBBHHH", sport, dport, seq, ack, doff, flags,
                      65535, chk, 0)
    return hdr + payload


def _eth(payload: bytes) -> bytes:
    dst = b"\x02\x00\x00\x00\x00\x01"
    src = b"\x02\x00\x00\x00\x00\x02"
    return dst + src + struct.pack("!H", 0x0800) + payload


def sessions_to_packets(sessions: list[np.ndarray]) -> list[bytes]:
    """Turn uint8 (n_tdp, kmax) sessions into Ethernet frames."""
    frames = []
    for si, m in enumerate(sessions):
        sport = 40000 + (si % 20000)
        dport = 443
        for ti, row in enumerate(m):
            # strip trailing zero padding to recover the original payload
            nz = np.nonzero(row)[0]
            end = int(nz[-1]) + 1 if len(nz) else 0
            payload = row[:end].tobytes()
            if not payload:
                continue
            ip = _ipv4(0x0A000000, 0x0A000001, 6,
                       _tcp(sport, dport, payload, seq=1 + ti * 1000))
            frames.append(_eth(ip))
    return frames


def _write_pcap(path: Path, frames: list[bytes]) -> None:
    with open(path, "wb") as f:
        f.write(struct.pack("<IHHiIII", _PCAP_MAGIC, 2, 4, 0, 0,
                            _PCAP_SNAPLEN, _PCAP_LINK_ETHERNET))
        for i, fr in enumerate(frames):
            sec, usec = 1700000000 + i // 1000, (i % 1000) * 1000
            f.write(struct.pack("<IIII", sec, usec, len(fr), len(fr)))
            f.write(fr)


def build_sample_pcaps(out_dir: str | Path | None = None,
                       families: list[str] | None = None,
                       sessions_per_file: int = 2,
                       files_per_family: int = 2) -> dict[str, list[str]]:
    out_dir = Path(out_dir or C.APP_DIR / "sample_data")
    out_dir.mkdir(parents=True, exist_ok=True)
    X, y = load_sessions()

    if families is None:
        families = ["njRat", "Quasar", C.BENIGN]
    families = [f for f in families if (y == f).any()]

    produced: dict[str, list[str]] = {}
    for fam in families:
        idxs = np.where(y == fam)[0]
        rng = np.random.default_rng(C.SEED)
        chosen = rng.choice(idxs,
                            size=min(len(idxs),
                                     files_per_family * sessions_per_file),
                            replace=False)
        fam_dir = out_dir / fam
        fam_dir.mkdir(parents=True, exist_ok=True)
        made = []
        k = 0
        for fi in range(files_per_family):
            grp = chosen[k:k + sessions_per_file]
            k += sessions_per_file
            if len(grp) == 0:
                break
            frames = sessions_to_packets(list(X[grp]))
            p = fam_dir / f"{fam}_{fi:03d}.pcap"
            _write_pcap(p, frames)
            made.append(str(p))
        produced[fam] = made
    return produced


def main():
    ap = argparse.ArgumentParser(description="Generate sample pcap files.")
    ap.add_argument("--out", default=None)
    ap.add_argument("--families", nargs="+", default=None)
    ap.add_argument("--sessions_per_file", type=int, default=2)
    ap.add_argument("--files_per_family", type=int, default=2)
    args = ap.parse_args()
    res = build_sample_pcaps(args.out, args.families,
                             args.sessions_per_file, args.files_per_family)
    for fam, files in res.items():
        print(f"{fam}: {len(files)} pcap(s) -> {files[0] if files else '-'}")


if __name__ == "__main__":
    main()
