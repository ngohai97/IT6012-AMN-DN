"""Bước 1 (dữ liệu thật): chuyển file .pcap/.pcapng thành ma trận phiên N_TDP x k.

Cấu trúc thư mục đầu vào:
    data/raw/Benign/*.pcap(ng)
    data/raw/njRat/*.pcap(ng)
    data/raw/<Tên họ RAT>/*.pcap(ng)
Tên thư mục con chính là nhãn.

Quy trình (Hình 2a trong bài báo):
    Session Filtering -> Byte Conversion -> (Normalization khi huấn luyện)
    -> Padding/Truncation
  - Gom gói TCP theo phiên hai chiều (5-tuple không phân biệt chiều).
  - Chỉ giữ gói có payload > 0 (TDP), theo thứ tự thời gian.
  - Bỏ phiên có ít hơn N_TDP gói TDP.
  - Lấy N_TDP gói đầu, mỗi gói k_max byte đầu, thiếu thì đệm 0.

Kết quả lưu dạng uint8 (0..255) trong data/sessions.npz; chuẩn hoá Min-Max
về [0, 1] (chia 255) được làm lúc huấn luyện, và có thể cắt xuống k nhỏ hơn.

Cách chạy:
    python pcap_to_sessions.py --raw data/raw --out data/sessions.npz --kmax 256
"""
import argparse
import os
import socket
from collections import OrderedDict

import dpkt
import numpy as np

from config import N_TDP


def open_reader(f):
    """Tự nhận dạng pcap hay pcapng."""
    magic = f.read(4)
    f.seek(0)
    if magic == b"\x0a\x0d\x0d\x0a":
        return dpkt.pcapng.Reader(f)
    return dpkt.pcap.Reader(f)


def ip_to_str(raw):
    try:
        return socket.inet_ntop(socket.AF_INET, raw)
    except ValueError:
        return socket.inet_ntop(socket.AF_INET6, raw)


def extract_sessions(path, n_tdp, kmax):
    """Trả về danh sách ma trận (n_tdp, kmax) uint8, một ma trận mỗi phiên."""
    flows = OrderedDict()  # key -> list payload (bytes)
    with open(path, "rb") as f:
        try:
            reader = open_reader(f)
        except Exception as e:  # file hỏng hoặc không phải pcap
            print(f"  [bỏ qua] {path}: {e}")
            return []
        try:
            for _ts, buf in reader:
                try:
                    eth = dpkt.ethernet.Ethernet(buf)
                    ip = eth.data
                    if not isinstance(ip, (dpkt.ip.IP, dpkt.ip6.IP6)):
                        continue
                    tcp = ip.data
                    if not isinstance(tcp, dpkt.tcp.TCP):
                        continue
                except Exception:
                    continue
                payload = bytes(tcp.data)
                if len(payload) == 0:      # chỉ giữ TDP
                    continue
                a = (ip_to_str(ip.src), tcp.sport)
                b = (ip_to_str(ip.dst), tcp.dport)
                key = (a, b) if a <= b else (b, a)   # phiên hai chiều
                lst = flows.setdefault(key, [])
                if len(lst) < n_tdp:
                    lst.append(payload)
        except Exception as e:
            print(f"  [cảnh báo] đọc dở {path}: {e}")

    sessions = []
    for payloads in flows.values():
        if len(payloads) < n_tdp:
            continue
        m = np.zeros((n_tdp, kmax), dtype=np.uint8)
        for i, p in enumerate(payloads[:n_tdp]):
            p = p[:kmax]                       # truncation
            m[i, :len(p)] = np.frombuffer(p, dtype=np.uint8)  # padding 0
        sessions.append(m)
    return sessions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/sessions.npz")
    ap.add_argument("--kmax", type=int, default=256)
    ap.add_argument("--n_tdp", type=int, default=N_TDP)
    args = ap.parse_args()

    X, y = [], []
    labels = sorted(d for d in os.listdir(args.raw)
                    if os.path.isdir(os.path.join(args.raw, d)))
    if not labels:
        raise SystemExit(f"Không thấy thư mục nhãn nào trong {args.raw}")
    for label in labels:
        folder = os.path.join(args.raw, label)
        count = 0
        for fn in sorted(os.listdir(folder)):
            if not fn.lower().endswith((".pcap", ".pcapng", ".cap")):
                continue
            s = extract_sessions(os.path.join(folder, fn), args.n_tdp, args.kmax)
            X.extend(s)
            y.extend([label] * len(s))
            count += len(s)
        print(f"{label:15s}: {count} phiên")

    X = np.stack(X)
    y = np.array(y)
    np.savez_compressed(args.out, X=X, y=y)
    print(f"Đã lưu {len(X)} phiên, shape={X.shape} -> {args.out}")


if __name__ == "__main__":
    main()
