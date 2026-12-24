"""Bước 1: chuyển các file .pcap/.pcapng của CIC-AndMal2017 thành ma trận phiên N_TDP x k.

Cấu trúc thư mục đầu vào (script tự duyệt mọi cấp thư mục con):
    data/raw/Benign/**/*.pcap
    data/raw/<Nhóm>/<Họ>/**/*.pcap       ví dụ data/raw/Adware/Dowgin/abc.pcap
Thư mục cấp 1 = nhóm (nhãn đa lớp), cấp 2 = họ (dùng cho thí nghiệm D).

Quy trình (Hình 2a trong bài báo, có điều chỉnh):
  - Gom gói TCP theo phiên hai chiều (cặp IP:cổng không phân biệt chiều).
  - Chỉ giữ gói có payload > 0 (TDP), theo thứ tự thời gian.
  - Bỏ phiên có ít hơn MIN_TDP TDP; bỏ phiên nền (Google/Android) theo
    BACKGROUND_PATTERNS / BACKGROUND_PORTS.
  - Lấy N_TDP gói đầu, mỗi gói KMAX byte đầu, thiếu thì đệm 0.
  - Mỗi file giữ tối đa MAX_SESSIONS_PER_FILE phiên.

Kết quả (data/sessions.npz):
  X      (n, N_TDP, KMAX) uint8   – chuẩn hoá /255 làm lúc huấn luyện
  y      nhãn nhóm (Benign / Adware / ...)
  fam    tên họ (Benign với lưu lượng bình thường)
  groups đường dẫn file pcap nguồn – để chia train/test theo file
  ntdp   số TDP thực có của phiên (tối đa N_TDP)

Log (mọi thứ in ra màn hình) được ghi vào data/sessions_log.txt (đổi bằng --log).

Cách chạy:
    python pcap_to_sessions.py --raw data/raw --out data/sessions.npz
    python pcap_to_sessions.py --raw data/raw --min_tdp 5 --no_bg_filter   # bám sát bài báo
"""
import argparse
import os
import socket
from collections import Counter, OrderedDict

import dpkt
import numpy as np
import pandas as pd

from logutil import start_log
from config import (BACKGROUND_PATTERNS, BACKGROUND_PORTS, BENIGN, KMAX,
                    MAX_SESSIONS_PER_FILE, MIN_TDP, N_TDP)

PCAP_EXT = (".pcap", ".pcapng", ".cap")


def open_reader(f):
    """Tự nhận dạng pcap hay pcapng."""
    magic = f.read(4)
    f.seek(0)
    if magic == b"\x0a\x0d\x0d\x0a":
        return dpkt.pcapng.Reader(f)
    return dpkt.pcap.Reader(f)


def to_ip(buf, dl):
    """Tách gói IP theo kiểu datalink của file (Ethernet, Linux SLL, raw IP)."""
    if dl == dpkt.pcap.DLT_LINUX_SLL:
        return dpkt.sll.SLL(buf).data
    if dl in (dpkt.pcap.DLT_RAW, 12, 14, 101):     # raw IP, ví dụ bắt qua VPN
        return dpkt.ip.IP(buf) if buf[0] >> 4 == 4 else dpkt.ip6.IP6(buf)
    if dl == dpkt.pcap.DLT_NULL:
        return dpkt.loopback.Loopback(buf).data
    return dpkt.ethernet.Ethernet(buf).data


def ip_to_str(raw):
    try:
        return socket.inet_ntop(socket.AF_INET, raw)
    except ValueError:
        return socket.inet_ntop(socket.AF_INET6, raw)


def is_background(payloads, ports):
    if ports & BACKGROUND_PORTS:
        return True
    head = b"".join(payloads[:2]).lower()          # Host header / SNI nằm ở 2 gói đầu
    return any(p in head for p in BACKGROUND_PATTERNS)


def extract_sessions(path, n_tdp, kmax, min_tdp, bg_filter, stats,
                     max_sessions=MAX_SESSIONS_PER_FILE, return_keys=False):
    """Trả về (danh sách ma trận (n_tdp, kmax) uint8, danh sách số TDP).
    return_keys=True: trả thêm danh sách khoá phiên ((ip, cổng), (ip, cổng))."""
    flows, ports = OrderedDict(), {}
    with open(path, "rb") as f:
        try:
            reader = open_reader(f)
            dl = reader.datalink()
        except Exception as e:                     # file hỏng hoặc không phải pcap
            print(f"  [bỏ qua] {path}: {e}")
            stats["file_loi"] += 1
            return ([], [], []) if return_keys else ([], [])
        try:
            for _ts, buf in reader:
                try:
                    ip = to_ip(buf, dl)
                    if not isinstance(ip, (dpkt.ip.IP, dpkt.ip6.IP6)):
                        continue
                    tcp = ip.data
                    if not isinstance(tcp, dpkt.tcp.TCP) or len(tcp.data) == 0:
                        continue                   # chỉ giữ TDP
                except Exception:
                    continue
                a = (ip_to_str(ip.src), tcp.sport)
                b = (ip_to_str(ip.dst), tcp.dport)
                key = (a, b) if a <= b else (b, a)     # phiên hai chiều
                lst = flows.setdefault(key, [])
                ports[key] = {tcp.sport, tcp.dport}
                if len(lst) < n_tdp:
                    lst.append(bytes(tcp.data))
        except Exception as e:
            print(f"  [cảnh báo] đọc dở {path}: {e}")

    sessions, ntdp, keys = [], [], []
    for key, payloads in flows.items():
        if len(payloads) < min_tdp:
            stats["qua_ngan"] += 1
            continue
        if bg_filter and is_background(payloads, ports[key]):
            stats["phien_nen"] += 1
            continue
        if max_sessions and len(sessions) >= max_sessions:
            stats["vuot_gioi_han_file"] += 1
            continue
        m = np.zeros((n_tdp, kmax), dtype=np.uint8)
        for i, p in enumerate(payloads[:n_tdp]):
            p = p[:kmax]                                       # cắt
            m[i, :len(p)] = np.frombuffer(p, dtype=np.uint8)   # đệm 0
        sessions.append(m)
        ntdp.append(len(payloads))
        keys.append(key)
    return (sessions, ntdp, keys) if return_keys else (sessions, ntdp)


def label_from_path(root, raw):
    """data/raw/<Nhóm>/<Họ>/... -> (nhóm, họ). Benign: họ = Benign."""
    rel = os.path.relpath(root, raw).split(os.sep)
    cat = rel[0]
    if cat == BENIGN:
        return cat, BENIGN
    fam = rel[1] if len(rel) > 1 else cat
    return cat, fam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/sessions.npz")
    ap.add_argument("--kmax", type=int, default=KMAX)
    ap.add_argument("--n_tdp", type=int, default=N_TDP)
    ap.add_argument("--min_tdp", type=int, default=MIN_TDP)
    ap.add_argument("--no_bg_filter", action="store_true",
                    help="không lọc phiên nền Google/Android")
    ap.add_argument("--log", default=None,
                    help="file log .txt (mặc định: cạnh file .npz, ví dụ data/sessions_log.txt)")
    args = ap.parse_args()
    start_log(args.log or os.path.splitext(args.out)[0] + "_log.txt")
    print(f"MIN_TDP={args.min_tdp}, N_TDP={args.n_tdp}, KMAX={args.kmax}, "
          f"lọc phiên nền={'tắt' if args.no_bg_filter else 'bật'}, "
          f"tối đa {MAX_SESSIONS_PER_FILE} phiên/file")

    if not os.path.isdir(args.raw):
        raise SystemExit(f"Không thấy thư mục {args.raw}")

    X, cat, fam, groups, ntdp = [], [], [], [], []
    stats_by_cat = {}
    n_files = Counter()
    for root, dirs, files in os.walk(args.raw):
        dirs.sort()
        if os.path.abspath(root) == os.path.abspath(args.raw):
            loose = [f for f in files if f.lower().endswith(PCAP_EXT)]
            if loose:
                print(f"[cảnh báo] {len(loose)} file pcap nằm ngay trong {args.raw} "
                      f"(không có thư mục nhãn) sẽ bị bỏ qua")
            continue
        c, fm = label_from_path(root, args.raw)
        stats = stats_by_cat.setdefault(c, Counter())
        for fn in sorted(files):
            if not fn.lower().endswith(PCAP_EXT):
                continue
            path = os.path.join(root, fn)
            s, n = extract_sessions(path, args.n_tdp, args.kmax, args.min_tdp,
                                    not args.no_bg_filter, stats)
            n_files[c] += 1
            X += s
            ntdp += n
            cat += [c] * len(s)
            fam += [fm] * len(s)
            groups += [os.path.relpath(path, args.raw)] * len(s)

    if not X:
        raise SystemExit("Không trích được phiên nào. Kiểm tra cấu trúc thư mục và bộ lọc.")

    X = np.stack(X)
    cat, fam, groups, ntdp = map(np.array, (cat, fam, groups, ntdp))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, X=X, y=cat, fam=fam, groups=groups, ntdp=ntdp,
                        min_tdp=args.min_tdp, bg_filter=not args.no_bg_filter)   # để train/predict dùng lại

    # ---------------- Thống kê ----------------
    df = pd.DataFrame({"y": cat, "fam": fam, "g": groups, "ntdp": ntdp,
                       "tls": X[:, 0, 0] == 0x16})
    table = pd.DataFrame({
        "số file": pd.Series(n_files),
        "số phiên": df.groupby("y").size(),
        "số họ": df.groupby("y")["fam"].nunique(),
        "tỉ lệ TLS": df.groupby("y")["tls"].mean().round(3),
        "bị lọc: quá ngắn": pd.Series({c: s["qua_ngan"] for c, s in stats_by_cat.items()}),
        "bị lọc: phiên nền": pd.Series({c: s["phien_nen"] for c, s in stats_by_cat.items()}),
        "bị lọc: vượt giới hạn/file": pd.Series({c: s["vuot_gioi_han_file"] for c, s in stats_by_cat.items()}),
    }).fillna(0)
    pd.set_option("display.width", 200)
    print("\n" + table.to_string())
    print("\nSố TDP mỗi phiên (đã giới hạn ở N_TDP):")
    print(df["ntdp"].value_counts().sort_index().to_string())
    print(f"\nĐã lưu {len(X)} phiên, shape={X.shape} -> {args.out}")


if __name__ == "__main__":
    main()
