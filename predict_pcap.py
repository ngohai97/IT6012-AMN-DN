"""Bước 5: dùng mô hình RATID đã huấn luyện (train.py) để kiểm tra file pcap mới.

Chuyển từ predict_pcap.py của RATID_lab_PyTorch, cách dùng giữ nguyên. Khác biệt:
  - Phiên được trích ĐÚNG như lúc huấn luyện trên CIC-AndMal2017: cùng MIN_TDP,
    cùng bộ lọc phiên nền (đọc tự động từ labels.json, đổi được bằng tham số).
  - Hỗ trợ mô hình đa lớp theo nhóm (5 lớp) hoặc theo họ (--label_level family
    lúc train): in kèm nhóm của họ dự đoán và 3 họ giống nhất.
  - Có thêm kết luận gộp theo file (trung bình xác suất các phiên), giống cách
    train.py tính "file_accuracy".

Cần có (do train.py tạo ra): <out>/bin_k*.pt, <out>/mc_k*.pt, <out>/labels.json.

Nếu biết IP/cổng máy chủ điều khiển (C&C) (thường có trong file IOC đi kèm
pcap), truyền vào --c2 để tính tỉ lệ phát hiện trên đúng các phiên đó. Nên ghi
chỉ IP nếu không chắc cổng.

Cách chạy:
    python predict_pcap.py --pcap test/app.pcap --model outputs/bin_k256.pt
    python predict_pcap.py --pcap test/ --model outputs_family/mc_k256.pt
    python predict_pcap.py --pcap test/app.pcap --model outputs/mc_k64.pt --c2 104.248.130.195
"""
import argparse
import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch

import config as C
from logutil import start_log
from model import build_ratid
from pcap_to_sessions import PCAP_EXT, extract_sessions


def load_model(path, n_tdp, device, k_arg=None):
    """Nạp state_dict. k lấy từ --k hoặc tên file (bin_k128.pt -> 128), rồi kiểm tra
    khớp với kích thước trọng số (vài k liền nhau cho cùng kích thước trọng số)."""
    state = torch.load(path, map_location=device, weights_only=True)
    n_classes = state["classifier.3.weight"].shape[0]
    n_flat = state["classifier.0.weight"].shape[1]
    fits = lambda kk: 128 * (n_tdp - 4) * ((((kk - 2) // 2) - 2) // 2) == n_flat
    k = k_arg
    if k is None:
        m = re.search(r"k(\d+)", os.path.basename(path))
        if not m:
            raise SystemExit("Không đọc được k từ tên file mô hình, hãy truyền --k (64/128/256)")
        k = int(m.group(1))
    if not fits(k):
        raise SystemExit(f"k={k} không khớp với trọng số trong {path}")
    model = build_ratid(k, n_classes, n_tdp)
    model.load_state_dict(state)
    return model.to(device).eval(), k, n_classes


def parse_c2(items):
    """'1.2.3.4' hoặc '1.2.3.4:443' -> danh sách (ip, cổng hoặc None)."""
    out = []
    for it in items or []:
        if it.count(":") == 1:
            ip, port = it.split(":")
            out.append((ip, int(port)))
        else:
            out.append((it, None))
    return out


def is_c2(key, c2):
    return any(host == ip and (port is None or p == port) for ip, port in c2 for host, p in key)


def list_pcaps(path):
    if os.path.isfile(path):
        return [path]
    files = []
    for root, _, names in os.walk(path):
        files += [os.path.join(root, n) for n in sorted(names) if n.lower().endswith(PCAP_EXT)]
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcap", required=True, help="file .pcap/.pcapng hoặc thư mục chứa chúng")
    ap.add_argument("--model", required=True, help="ví dụ outputs/bin_k256.pt hoặc outputs/mc_k256.pt")
    ap.add_argument("--labels", default=None, help="mặc định: labels.json cạnh file mô hình")
    ap.add_argument("--k", type=int, default=None, help="mặc định đọc từ tên file mô hình")
    ap.add_argument("--c2", nargs="*", default=[], help="IP hoặc IP:cổng của máy chủ C&C (nếu biết)")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="ngưỡng xác suất malware (= 1 - xác suất Benign)")
    ap.add_argument("--min_tdp", type=int, default=None, help="mặc định: như lúc huấn luyện (labels.json)")
    ap.add_argument("--bg_filter", choices=["on", "off"], default=None,
                    help="lọc phiên nền Google/Android; mặc định: như lúc huấn luyện")
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    start_log(os.path.join(args.out, "predict_log.txt"))
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))

    labels_path = args.labels or os.path.join(os.path.dirname(args.model) or ".", "labels.json")
    if not os.path.exists(labels_path):
        raise SystemExit(f"Không thấy {labels_path}. Hãy train lại bằng train.py mới (có ghi labels.json).")
    with open(labels_path, encoding="utf-8") as f:
        L = json.load(f)
    n_tdp = L.get("n_tdp", C.N_TDP)
    kmax = L.get("kmax", C.KMAX)
    min_tdp = args.min_tdp if args.min_tdp is not None else L.get("min_tdp", C.MIN_TDP)
    bg_filter = (args.bg_filter == "on") if args.bg_filter else L.get("bg_filter", True)

    model, k, n_classes = load_model(args.model, n_tdp, device, args.k)
    binary = n_classes == 2
    names = L["binary"] if binary else L["multiclass"]
    if len(names) != n_classes:
        raise SystemExit(f"Mô hình có {n_classes} lớp nhưng {labels_path} có {len(names)} nhãn")
    level = "nhị phân" if binary else f"{n_classes} lớp theo {'họ' if L.get('label_level') == 'family' else 'nhóm'}"
    fam_to_cat = L.get("family_to_category", {})
    by_family = (not binary) and L.get("label_level") == "family"
    c2 = parse_c2(args.c2)

    print(f"Mô hình: {args.model} ({level}, k={k}), thiết bị: {device}")
    print(f"Tiền xử lý: MIN_TDP={min_tdp}, lọc phiên nền={'bật' if bg_filter else 'tắt'}, "
          f"ngưỡng malware={args.threshold}, C&C={args.c2 or 'không khai báo'}")
    if args.min_tdp is not None and args.min_tdp != L.get("min_tdp", args.min_tdp):
        print(f"[lưu ý] Lúc huấn luyện dùng MIN_TDP={L.get('min_tdp')}; phiên ngắn hơn là dữ liệu mô hình chưa thấy.")
    if not binary:
        print("[lưu ý] Mô hình đa lớp chỉ biết các lớp malware Android trong CIC-AndMal2017; với malware "
              "khác (ví dụ trojan Windows) hãy dựa vào cột p_malware hơn là tên lớp.")

    files = list_pcaps(args.pcap)
    if not files:
        raise SystemExit(f"Không thấy file pcap nào trong {args.pcap}")

    rows, file_probs = [], {}
    for path in files:
        stats = Counter()
        sess, ntdp, keys = extract_sessions(path, n_tdp, kmax, min_tdp, bg_filter, stats,
                                            max_sessions=None, return_keys=True)
        print(f"\n{path}: {len(sess)} phiên được kiểm tra | bỏ qua: {stats['qua_ngan']} phiên "
              f"< {min_tdp} TDP, {stats['phien_nen']} phiên nền")
        if not sess:
            continue
        x = torch.from_numpy(np.stack(sess)[:, None, :, :k].astype(np.float32) / 255.0)
        with torch.no_grad():
            prob = torch.softmax(model(x.to(device)), dim=1).cpu().numpy()
        file_probs[os.path.basename(path)] = prob.mean(0)
        p_mal = 1 - prob[:, 0]                                    # lớp 0 luôn là Benign
        if binary:
            pred = (p_mal >= args.threshold).astype(int)
        else:                                                     # dưới ngưỡng -> Benign, trên -> lớp malware giống nhất
            pred = np.where(p_mal >= args.threshold, prob[:, 1:].argmax(1) + 1, 0)
        for i, ((a_ip, a_p), (b_ip, b_p)) in enumerate(keys):
            row = {"file": os.path.basename(path), "ip_a": a_ip, "port_a": a_p, "ip_b": b_ip, "port_b": b_p,
                   "n_tdp": ntdp[i], "tls": bool(sess[i][0, 0] == 0x16),
                   "du_doan": names[pred[i]], "p_malware": round(float(p_mal[i]), 4)}
            if by_family:
                row["nhom"] = fam_to_cat.get(names[pred[i]], names[pred[i]])
            if not binary:
                top = np.argsort(prob[i, 1:])[::-1][:3] + 1
                row["top3"] = ", ".join(f"{names[j]} {prob[i, j]:.2f}" for j in top)
            if c2:
                row["c2"] = is_c2(keys[i], c2)
            rows.append(row)

    if not rows:
        raise SystemExit("Không có phiên nào để kiểm tra (thử --min_tdp nhỏ hơn hoặc --bg_filter off).")
    df = pd.DataFrame(rows).sort_values("p_malware", ascending=False)
    df.to_csv(os.path.join(args.out, "predictions.csv"), index=False)
    pd.set_option("display.width", 240); pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_colwidth", 60)

    df["bao_malware"] = df["du_doan"] != names[0]
    print("\n===== Tóm tắt theo file =====")
    summ = df.groupby("file").agg(so_phien=("du_doan", "size"), so_phien_bao_malware=("bao_malware", "sum"),
                                  p_malware_cao_nhat=("p_malware", "max"))
    fp = pd.DataFrame(file_probs).T
    summ["ket_luan_ca_file"] = [names[int(np.argmax(fp.loc[f]))] for f in summ.index]
    if by_family:
        summ["nhom"] = [fam_to_cat.get(n, n) for n in summ["ket_luan_ca_file"]]
    print(summ.to_string())
    summ.to_csv(os.path.join(args.out, "file_summary.csv"))
    if not binary and df["bao_malware"].any():
        print("\nLớp được dự đoán (các phiên bị báo malware):")
        print(df[df["bao_malware"]]["du_doan"].value_counts().to_string())

    if c2:
        print("\n===== Theo IP/cổng C&C khai báo =====")
        for flag, title in [(True, "Phiên C&C"), (False, "Phiên khác")]:
            part = df[df["c2"] == flag]
            print(f"{title}: {len(part)} phiên" + (f", bị báo malware {part['bao_malware'].sum()} "
                                                   f"({part['bao_malware'].mean():.0%})" if len(part) else ""))
        if not df["c2"].any():
            print("[cảnh báo] Không có phiên nào khớp C&C: kiểm tra IP/cổng (thử chỉ ghi IP), hoặc phiên C&C "
                  f"không có dữ liệu / có ít hơn {min_tdp} TDP / bị lọc nền.")

    print("\n===== 15 phiên có xác suất malware cao nhất =====")
    print(df.drop(columns="bao_malware").head(15).to_string(index=False))
    print(f"\nĐã lưu {len(df)} phiên vào {os.path.join(args.out, 'predictions.csv')}, "
          f"tóm tắt theo file vào {os.path.join(args.out, 'file_summary.csv')}")


if __name__ == "__main__":
    main()
