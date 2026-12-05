"""Bước 1 (dữ liệu mô phỏng): sinh bộ dữ liệu giả lập có cấu trúc giống RATDST.

Dùng khi chưa có file pcap thật. Dữ liệu này HOÀN TOÀN NGẪU NHIÊN, không
chứa chữ ký hay giao thức của bất kỳ RAT thật nào. Nó chỉ mô phỏng các
tính chất mà bài báo mô tả để kiểm tra pipeline:
  - mỗi họ RAT có "kiểu bắt tay" riêng ở 5 TDP đầu (tiền tố cố định,
    trường độ dài, bảng chữ cái của phần thân);
  - 97% payload ngắn hơn 500 byte (Hình 1);
  - một số cặp họ gần giống nhau (Coringa/ct0s, L6-RAT/njRat) để mô phỏng
    các họ khó phân biệt trong Bảng 3;
  - 4 họ "chưa biết" được tạo bằng cách biến đổi họ đã biết hoặc mới hoàn
    toàn, để thử khả năng tổng quát hoá;
  - lưu lượng bình thường gồm kiểu HTTP, TLS, văn bản (mail/chat), nhị phân.

Cách chạy:
    python synth_data.py --out data/sessions.npz --scale 1.0
(--scale < 1 để giảm số mẫu cho máy yếu)
"""
import argparse

import numpy as np

from config import (ALL_RAT_FAMILIES, BENIGN, N_BENIGN, N_TDP,
                    SAMPLES_PER_FAMILY, SEED)

KMAX = 256
ALPHABETS = {
    "ascii": np.frombuffer(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                           b"0123456789 .,:;-_/=?&", dtype=np.uint8),
    "b64": np.frombuffer(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
                         b"0123456789+/=", dtype=np.uint8),
    "digits": np.frombuffer(b"0123456789|", dtype=np.uint8),
    "binary": np.arange(256, dtype=np.uint8),
    "lowbin": np.arange(0, 32, dtype=np.uint8),
}


def new_template(rng, n_tdp=N_TDP):
    """Một 'kiểu bắt tay' ngẫu nhiên: thông số cho từng TDP."""
    t = []
    for _ in range(n_tdp):
        t.append({
            "prefix": rng.integers(0, 256, rng.integers(3, 13)).astype(np.uint8),
            "mean_len": float(rng.choice([12, 24, 40, 70, 120, 200, 350])),
            "alphabet": str(rng.choice(list(ALPHABETS))),
            "keyword": rng.integers(0, 256, rng.integers(4, 9)).astype(np.uint8),
            "kw_pos": int(rng.integers(0, 32)),
            "jitter": int(rng.choice([0, 0, 0, 4, 12])),   # độ "không nhất quán"
        })
    return t


def mutate(rng, tmpl, strength):
    """Biến đổi một template: strength = xác suất thay mỗi thành phần."""
    out = []
    for p in tmpl:
        q = dict(p)
        q["prefix"] = p["prefix"].copy()
        flip = rng.random(len(q["prefix"])) < strength
        q["prefix"][flip] = rng.integers(0, 256, flip.sum())
        if rng.random() < strength:
            q["alphabet"] = str(rng.choice(list(ALPHABETS)))
        if rng.random() < strength:
            q["keyword"] = rng.integers(0, 256, len(p["keyword"])).astype(np.uint8)
        if rng.random() < strength:
            q["mean_len"] = float(rng.choice([12, 24, 40, 70, 120, 200, 350]))
        out.append(q)
    return out


def render_packet(rng, p):
    n = int(np.clip(rng.lognormal(np.log(p["mean_len"]), 0.35), 8, 1460))
    body = rng.choice(ALPHABETS[p["alphabet"]], n)
    pre = p["prefix"]
    pkt = np.concatenate([pre, np.array([n % 256, n // 256], np.uint8), body])
    off = p["kw_pos"] + (rng.integers(-p["jitter"], p["jitter"] + 1) if p["jitter"] else 0)
    off = int(np.clip(len(pre) + 2 + off, 0, max(0, len(pkt) - len(p["keyword"]))))
    pkt[off:off + len(p["keyword"])] = p["keyword"][:len(pkt) - off]
    # nhiễu: lật ngẫu nhiên 1% byte
    noise = rng.random(len(pkt)) < 0.01
    pkt[noise] = rng.integers(0, 256, noise.sum())
    return pkt


def render_session(rng, tmpl):
    m = np.zeros((N_TDP, KMAX), np.uint8)
    for i, p in enumerate(tmpl):
        pkt = render_packet(rng, p)[:KMAX]
        m[i, :len(pkt)] = pkt
    return m


def benign_session(rng, benign_templates):
    """Lưu lượng bình thường: trộn nhiều kiểu ứng dụng khác nhau."""
    style = rng.random()
    m = np.zeros((N_TDP, KMAX), np.uint8)
    if style < 0.3:  # kiểu HTTP: dòng lệnh + header văn bản
        for i in range(N_TDP):
            verb = rng.choice([b"GET /", b"POST /", b"HTTP/1.1 200 OK\r\n", b"Host: "])
            n = int(np.clip(rng.lognormal(np.log(180), 0.6), 20, 1460))
            body = rng.choice(ALPHABETS["ascii"], n)
            pkt = np.concatenate([np.frombuffer(verb, np.uint8), body])[:KMAX]
            m[i, :len(pkt)] = pkt
    elif style < 0.6:  # kiểu TLS: header bản ghi + dữ liệu entropy cao
        for i in range(N_TDP):
            ct = rng.choice([0x16, 0x14, 0x17])
            n = int(np.clip(rng.lognormal(np.log(300), 0.8), 30, 1460))
            hdr = np.array([ct, 3, rng.choice([1, 3]), n // 256, n % 256], np.uint8)
            pkt = np.concatenate([hdr, rng.integers(0, 256, n).astype(np.uint8)])[:KMAX]
            m[i, :len(pkt)] = pkt
    else:  # các giao thức ứng dụng khác (mail, chat, VoIP signalling, ...)
        tmpl = benign_templates[rng.integers(len(benign_templates))]
        tmpl = mutate(rng, tmpl, 0.15)
        m = render_session(rng, tmpl)
    return m


def build(scale=1.0, seed=SEED):
    rng = np.random.default_rng(seed)
    fam_tmpl = {f: new_template(rng) for f in ALL_RAT_FAMILIES}

    # Các cặp họ khó phân biệt (mô phỏng kết quả kém trong Bảng 3)
    fam_tmpl["ct0s"] = mutate(rng, fam_tmpl["Coringa"], 0.05)
    fam_tmpl["njRat"] = mutate(rng, fam_tmpl["L6-RAT"], 0.10)
    for f in ["Coringa", "ct0s", "L6-RAT", "njRat"]:
        for p in fam_tmpl[f]:
            p["jitter"] = 16

    # Họ "chưa biết": biến thể của họ đã biết hoặc hoàn toàn mới
    fam_tmpl["xRat"] = mutate(rng, fam_tmpl["Quasar"], 0.25)
    fam_tmpl["Vanguard"] = mutate(rng, fam_tmpl["Paradox"], 0.45)
    fam_tmpl["Warzone"] = new_template(rng)
    for p in fam_tmpl["Warzone"]:
        p["alphabet"] = "binary"            # giống lưu lượng mã hoá -> khó
    fam_tmpl["XWORM"] = new_template(rng)
    for p in fam_tmpl["XWORM"]:
        p["alphabet"] = "ascii"             # giống lưu lượng văn bản -> khó

    benign_templates = [new_template(rng) for _ in range(60)]

    X, y = [], []
    for f in ALL_RAT_FAMILIES:
        n = max(20, int(SAMPLES_PER_FAMILY[f] * scale))
        for _ in range(n):
            X.append(render_session(rng, fam_tmpl[f]))
            y.append(f)
    for _ in range(int(N_BENIGN * scale)):
        X.append(benign_session(rng, benign_templates))
        y.append(BENIGN)
    X = np.stack(X)
    y = np.array(y)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sessions.npz")
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()
    X, y = build(args.scale)
    np.savez_compressed(args.out, X=X, y=y)
    lens = (X > 0).sum(axis=2).ravel()
    print(f"Đã sinh {len(X)} phiên, shape={X.shape} -> {args.out}")
    print(f"Tỉ lệ TDP dài < 256 byte (đã cắt ở 256): {(lens < 256).mean():.1%}")


if __name__ == "__main__":
    main()
