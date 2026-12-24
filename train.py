"""Bước 2-4: huấn luyện và đánh giá RATID trên CIC-AndMal2017 (PyTorch).

Thí nghiệm (tương ứng mục 5 của bài báo):
  A. Nhị phân Benign / Malware, k = 64/128/256                       -> Bảng 2
  B. Đa lớp, k = 64/128/256                                          -> Bảng 3
       --label_level category : Benign + 4 nhóm (Adware, Ransomware, Scareware, SMSmalware)
       --label_level family   : Benign + từng họ malware (tối đa 42 họ)
  C. Thời gian xử lý một phiên                                       -> Bảng 4
  D. Phát hiện các họ malware chưa biết (UNKNOWN_FAMILIES, không dùng
     khi huấn luyện) bằng mô hình nhị phân k lớn nhất, so với RATMD
     (bản đơn giản hoá)                                              -> Hình 4
Hình 3 (validation loss theo epoch) được vẽ từ lịch sử huấn luyện A, B.

Khác bài báo:
  - chia train/test/validation THEO FILE pcap hoặc THEO THƯ MỤC (--group_by),
    để các phiên của cùng một app không nằm ở cả train lẫn test;
  - trọng số lớp "balanced" vì các lớp mất cân bằng;
  - báo cáo thêm macro-F1, top-3 accuracy, kết quả gộp theo file/app, và
    (với --label_level family) độ chính xác khi quy họ dự đoán về nhóm.

Kết quả để kiểm tra pcap mới (predict_pcap.py): <out>/bin_k*.pt, <out>/mc_k*.pt,
<out>/labels.json (thứ tự lớp, họ -> nhóm, tham số tiền xử lý).
Log: <out>/train_log.txt.

Cách chạy:
    python train.py --data data/sessions.npz --out outputs                          # 5 lớp (nhóm)
    python train.py --data data/sessions.npz --out outputs_family --label_level family
    python train.py --label_level family --unknown none --out outputs_family42       # đủ 42 họ, bỏ thí nghiệm D
    python train.py --epochs 5 --k 64 --skip_ratmd                                  # chạy thử nhanh
    python train.py --group_by folder      # chỉ khi MỖI APP có thư mục riêng chứa nhiều file pcap của nó
    python train.py --device cpu / --workers 4
"""
import argparse
import json
import os
import random
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

import config as C
from logutil import start_log
from model import MarkovDataset, build_ratid, build_ratmd

warnings.filterwarnings("ignore", message="The least populated class")

DEVICE = torch.device("cpu")         # gán lại trong main()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def to_input(X_uint8, k):
    """Cắt k byte đầu, chuẩn hoá Min-Max về [0,1] (byte/255) -> (n, 1, N_TDP, k)."""
    return X_uint8[:, None, :, :k].astype(np.float32) / 255.0


def group_split(y, groups, n_folds):
    """Tách 1 fold theo nhóm (file/app), phân tầng theo nhãn -> (idx phần lớn, idx phần nhỏ)."""
    n = min(n_folds, len(np.unique(groups)))
    if n < 2:
        raise SystemExit("Cần ít nhất 2 file pcap để chia train/test theo file.")
    sgkf = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=C.SEED)
    return next(sgkf.split(np.zeros(len(y)), y, groups=groups))


def class_weights(y, n_classes):
    """Trọng số "balanced"; lớp không có trong y nhận trọng số 1."""
    w = np.ones(n_classes, np.float32)
    classes = np.unique(y)
    w[classes] = compute_class_weight("balanced", classes=classes, y=y)
    return torch.tensor(w, device=DEVICE)


def make_loader(X, y, shuffle):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(np.asarray(y, np.int64)))
    return DataLoader(ds, batch_size=C.BATCH_SIZE, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(C.SEED),
                      pin_memory=DEVICE.type == "cuda")


def run_epoch(model, loader, weight=None, optimizer=None):
    """Một lượt qua dữ liệu. Có optimizer -> huấn luyện, không có -> đánh giá.
    Loss có trọng số tính như class_weight của Keras: trung bình (loss_i * w[y_i])."""
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            logits = model(xb)
            loss_each = F.cross_entropy(logits, yb, reduction="none")
            loss = (loss_each * weight[yb]).mean() if weight is not None else loss_each.mean()
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
    return total_loss / n, correct / n


def train_loop(model, train_loader, val_loader, epochs, weight):
    model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-7)   # mặc định của Keras
    hist = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    for ep in range(1, epochs + 1):
        t = time.time()
        loss, acc = run_epoch(model, train_loader, weight, opt)
        val_loss, val_acc = run_epoch(model, val_loader)
        for key, v in zip(hist, (loss, acc, val_loss, val_acc)):
            hist[key].append(v)
        print(f"Epoch {ep}/{epochs} - {time.time() - t:.1f}s - loss: {loss:.4f} - acc: {acc:.4f} "
              f"- val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}")
    return hist


def fit(model, Xtr, ytr, gtr, epochs, n_classes, out_prefix):
    a, v = group_split(ytr, gtr, C.VAL_FOLDS)          # validation cũng theo file/app
    hist = train_loop(model, make_loader(Xtr[a], ytr[a], True), make_loader(Xtr[v], ytr[v], False),
                      epochs, class_weights(ytr[a], n_classes))
    pd.DataFrame(hist).to_csv(out_prefix + "_history.csv", index=False)
    torch.save(model.state_dict(), out_prefix + ".pt")
    return hist


@torch.no_grad()
def predict_proba(model, loader):
    model.eval()
    return torch.cat([torch.softmax(model(xb.to(DEVICE)), 1).cpu() for xb, *_ in loader]).numpy()


def predict_array(model, X):
    return predict_proba(model, make_loader(X, np.zeros(len(X)), False))


def report_df(y_true, y_pred, names):
    r = classification_report(y_true, y_pred, labels=list(range(len(names))),
                              target_names=names, output_dict=True, zero_division=0)
    rows = {n: [r[n]["precision"], r[n]["recall"], r[n]["f1-score"], r[n]["support"]] for n in names}
    return pd.DataFrame(rows, index=["Precision", "Recall", "F1", "Support"]).T


def macro_f1(y_true, y_pred, n_classes):
    """Macro-F1 chỉ trên các lớp có mặt trong tập test (lớp vắng mặt không bị tính 0)."""
    present = np.unique(y_true)
    return f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)


def topk_acc(y_true, prob, k):
    k = min(k, prob.shape[1])
    return float((np.argsort(prob, 1)[:, -k:] == y_true[:, None]).any(1).mean())


def file_level(y_true, prob, groups):
    """Gộp theo file/app: trung bình xác suất các phiên -> argmax."""
    df = pd.DataFrame(prob)
    df["g"], df["y"] = groups, y_true
    agg = df.groupby("g").agg({**{c: "mean" for c in range(prob.shape[1])}, "y": "first"})
    return agg["y"].to_numpy(), agg[list(range(prob.shape[1]))].to_numpy().argmax(1)


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()            # GPU chạy bất đồng bộ: phải chờ xong mới bấm giờ


@torch.inference_mode()
def latency_ms(model, sample, n=300):
    model.eval()
    x = torch.from_numpy(sample[None]).to(DEVICE)
    for _ in range(20):
        model(x)
    sync()
    t = time.perf_counter()
    for _ in range(n):
        model(x)
    sync()
    return (time.perf_counter() - t) / n * 1000


def plot_losses(histories, title, path):
    plt.figure(figsize=(5.5, 3.6))
    colors = {64: "#d62728", 128: "#1f77b4", 256: "#2ca02c"}
    for k, h in histories.items():
        plt.plot(range(1, len(h["val_loss"]) + 1), h["val_loss"], label=f"{k} bytes", color=colors.get(k))
    plt.xlabel("Epoch"); plt.ylabel("Validation loss"); plt.title(title)
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(path, dpi=160); plt.close()


def plot_confusion(cm, names, path):
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    size = max(6, 0.28 * len(names) + 2)
    plt.figure(figsize=(size, size * 0.9))
    plt.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    fs = 8 if len(names) <= 12 else 6
    plt.xticks(range(len(names)), names, rotation=90, fontsize=fs)
    plt.yticks(range(len(names)), names, fontsize=fs)
    plt.xlabel("Dự đoán"); plt.ylabel("Thực tế"); plt.title("Ma trận nhầm lẫn (chuẩn hoá theo hàng)")
    plt.colorbar(fraction=0.046); plt.tight_layout(); plt.savefig(path, dpi=160); plt.close()


def unknown_metrics(yunk, prob, n_benign, yu):
    pred = (prob >= 0.5).astype(int)
    return {"accuracy": accuracy_score(yunk, pred),
            "weighted_f1": f1_score(yunk, pred, average="weighted"),
            "auc": roc_auc_score(yunk, prob) if len(np.unique(yunk)) == 2 else float("nan"),
            "detected_per_family": {f: float(pred[n_benign:][yu == f].mean())
                                    for f in C.UNKNOWN_FAMILIES if f in set(yu)}}


def main():
    global DEVICE
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sessions.npz")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--k", type=int, nargs="+", default=C.PAYLOAD_LENGTHS)
    ap.add_argument("--label_level", choices=["category", "family"], default="category",
                    help="nhãn đa lớp: 4 nhóm (category) hoặc từng họ (family)")
    ap.add_argument("--unknown", choices=["holdout", "none"], default="holdout",
                    help="holdout: để riêng UNKNOWN_FAMILIES cho thí nghiệm D; none: dùng tất cả các họ")
    ap.add_argument("--group_by", choices=["file", "folder"], default="file",
                    help="đơn vị chia train/test: từng file pcap, hoặc thư mục chứa file (1 app nhiều pcap)")
    ap.add_argument("--skip_ratmd", action="store_true")
    ap.add_argument("--ratmd_epochs", type=int, default=10)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--workers", type=int, default=0,
                    help="số tiến trình tính ma trận Markov cho RATMD (0 = tuần tự, an toàn trên Windows)")
    ap.add_argument("--log", default=None, help="file log .txt (mặc định: <out>/train_log.txt)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    start_log(args.log or os.path.join(args.out, "train_log.txt"))
    t_start = time.time()

    if args.device == "auto":
        DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("Không thấy GPU CUDA. Kiểm tra bản PyTorch đã cài và driver NVIDIA.")
        DEVICE = torch.device(args.device)
    gpu = f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""
    print(f"PyTorch {torch.__version__} - thiết bị: {DEVICE}{gpu}")
    set_seed(C.SEED)

    # ---------------- Dữ liệu ----------------
    d = np.load(args.data, allow_pickle=False)
    X, cat = d["X"], d["y"].astype(str)
    fam, files = d["fam"].astype(str), d["groups"].astype(str)
    prep = {"n_tdp": int(X.shape[1]), "kmax": int(X.shape[2]),
            "min_tdp": int(d["min_tdp"]) if "min_tdp" in d.files else C.MIN_TDP,
            "bg_filter": bool(d["bg_filter"]) if "bg_filter" in d.files else True}
    if max(args.k) > X.shape[2]:
        raise SystemExit(f"k={max(args.k)} lớn hơn KMAX={X.shape[2]} của file dữ liệu")
    unexpected = sorted(set(cat) - {C.BENIGN, *C.CATEGORIES})
    if unexpected:
        raise SystemExit(f"Nhãn {unexpected} không có trong config.CATEGORIES. Sửa tên thư mục hoặc config.py.")
    groups = files if args.group_by == "file" else np.array([os.path.dirname(f) for f in files])

    unknown_fams = C.UNKNOWN_FAMILIES if args.unknown == "holdout" else []
    missing = [f for f in unknown_fams if f not in set(fam)]
    if missing:
        print(f"[cảnh báo] Không thấy các họ chưa biết {missing} trong dữ liệu")
    fam_to_cat = {f: c for f, c in zip(fam, cat)}

    unknown = np.isin(fam, unknown_fams)
    Xk, catk, famk, gk = X[~unknown], cat[~unknown], fam[~unknown], groups[~unknown]
    Xu, yu = X[unknown], fam[unknown]

    if args.label_level == "category":
        mc_names = [C.BENIGN] + C.CATEGORIES
        lab_k = catk
    else:
        known_fams = sorted({f for f in famk if f != C.BENIGN},
                            key=lambda f: (C.CATEGORIES.index(fam_to_cat[f]) if fam_to_cat[f] in C.CATEGORIES else 99, f.lower()))
        mc_names = [C.BENIGN] + [str(f) for f in known_fams]
        lab_k = famk
    mc_index = {n: i for i, n in enumerate(mc_names)}

    tr, te = group_split(lab_k, gk, C.TEST_FOLDS)        # phân tầng theo đúng nhãn đa lớp
    Xtr, Xte, gtr, gte = Xk[tr], Xk[te], gk[tr], gk[te]
    ytr_mc = np.array([mc_index[v] for v in lab_k[tr]]); yte_mc = np.array([mc_index[v] for v in lab_k[te]])
    ytr_bin = (catk[tr] != C.BENIGN).astype(int);      yte_bin = (catk[te] != C.BENIGN).astype(int)
    cat_te = catk[te]
    assert not set(gtr) & set(gte), "Có file/app nằm ở cả train và test"

    print(f"Dữ liệu: {X.shape}, {len(np.unique(groups))} {'file' if args.group_by == 'file' else 'thư mục'}")
    print(f"Mức nhãn đa lớp: {args.label_level} -> {len(mc_names)} lớp "
          f"(Benign + {len(mc_names) - 1} {'nhóm' if args.label_level == 'category' else 'họ'})")
    print(f"Train: {len(Xtr)} phiên / {len(np.unique(gtr))} nhóm | Test: {len(Xte)} phiên / "
          f"{len(np.unique(gte))} nhóm | Họ chưa biết: {len(Xu)} phiên")
    cnt = pd.DataFrame({"train": pd.Series(lab_k[tr]).value_counts(), "test": pd.Series(lab_k[te]).value_counts(),
                        "file_train": pd.Series(gtr).groupby(lab_k[tr]).nunique(),
                        "file_test": pd.Series(gte).groupby(lab_k[te]).nunique()}).reindex(mc_names).fillna(0).astype(int)
    print("Số phiên / số file mỗi lớp:\n" + cnt.to_string())
    absent = [n for n in mc_names if cnt.loc[n, "test"] == 0]
    if absent:
        print(f"[cảnh báo] {len(absent)} lớp không có mẫu nào trong tập test: {absent}")
    absent_tr = [n for n in mc_names if cnt.loc[n, "train"] == 0]
    if absent_tr:
        print(f"[cảnh báo] {len(absent_tr)} lớp không có mẫu nào trong tập train (mô hình không học được): {absent_tr}")
    few = pd.Series(gk).groupby(lab_k).nunique()
    few = few[few < 2]; few.index = few.index.astype(str)
    if len(few):
        print(f"[cảnh báo] Các lớp chỉ có 1 {'file' if args.group_by == 'file' else 'thư mục'}, không thể có mặt ở "
              f"cả train lẫn test: {list(few.index)}"
              + (" -> --group_by folder chỉ dùng khi MỖI APP nằm trong một thư mục riêng." if args.group_by == "folder" else ""))

    with open(f"{args.out}/labels.json", "w", encoding="utf-8") as f:
        json.dump({"label_level": args.label_level, "binary": ["Benign", "Malware"],
                   "multiclass": mc_names, "categories": C.CATEGORIES,
                   "family_to_category": {k: v for k, v in sorted(fam_to_cat.items())},
                   "unknown_families": unknown_fams, "group_by": args.group_by, **prep},
                  f, indent=2, ensure_ascii=False)

    summary = {"framework": f"PyTorch {torch.__version__}", "device": str(DEVICE) + gpu,
               "label_level": args.label_level, "n_classes": len(mc_names), "group_by": args.group_by,
               "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
               "n_train_groups": int(len(np.unique(gtr))), "n_test_groups": int(len(np.unique(gte))),
               "n_unknown": int(len(Xu)), "epochs": args.epochs, "preprocessing": prep,
               "binary": {}, "multiclass": {}, "latency_ms": {}}
    bin_tables, mc_tables, hist_bin, hist_mc, bin_models = {}, {}, {}, {}, {}

    for k in args.k:
        Xtr_k, Xte_k = to_input(Xtr, k), to_input(Xte, k)

        # ---------- A. Nhị phân ----------
        print(f"\n=== A. Nhị phân, k={k} ===")
        set_seed(C.SEED)
        mb = build_ratid(k, 2)
        hist_bin[k] = fit(mb, Xtr_k, ytr_bin, gtr, args.epochs, 2, f"{args.out}/bin_k{k}")
        prob_b = predict_array(mb, Xte_k); pb = prob_b.argmax(1)
        bin_tables[k] = report_df(yte_bin, pb, ["Benign", "Malware"])
        fy, fp = file_level(yte_bin, prob_b, gte)
        summary["binary"][k] = {"accuracy": accuracy_score(yte_bin, pb),
                                "macro_f1": f1_score(yte_bin, pb, average="macro"),
                                "file_accuracy": accuracy_score(fy, fp),
                                "file_macro_f1": f1_score(fy, fp, average="macro")}
        pd.DataFrame({"group": gte, "true": np.array(["Benign", "Malware"])[yte_bin],
                      "pred": np.array(["Benign", "Malware"])[pb], "p_malware": prob_b[:, 1].round(4)}
                     ).to_csv(f"{args.out}/test_predictions_bin_k{k}.csv", index=False)
        bin_models[k] = mb

        # ---------- B. Đa lớp ----------
        print(f"\n=== B. Đa lớp ({len(mc_names)} lớp), k={k} ===")
        set_seed(C.SEED)
        mm = build_ratid(k, len(mc_names))
        hist_mc[k] = fit(mm, Xtr_k, ytr_mc, gtr, args.epochs, len(mc_names), f"{args.out}/mc_k{k}")
        prob_m = predict_array(mm, Xte_k); pm = prob_m.argmax(1)
        mc_tables[k] = report_df(yte_mc, pm, mc_names)
        fy, fp = file_level(yte_mc, prob_m, gte)
        res = {"accuracy": accuracy_score(yte_mc, pm),
               "macro_f1": macro_f1(yte_mc, pm, len(mc_names)),
               "top3_accuracy": topk_acc(yte_mc, prob_m, 3),
               "malware_vs_benign_accuracy": accuracy_score(yte_mc != 0, pm != 0),
               "file_accuracy": accuracy_score(fy, fp),
               "file_macro_f1": macro_f1(fy, fp, len(mc_names))}
        if args.label_level == "family":           # quy họ dự đoán về nhóm
            pred_cat = np.array([C.BENIGN if n == C.BENIGN else fam_to_cat[n] for n in np.array(mc_names)[pm]])
            res["category_accuracy_from_family"] = accuracy_score(cat_te, pred_cat)
            res["category_macro_f1_from_family"] = f1_score(cat_te, pred_cat, average="macro", zero_division=0)
        summary["multiclass"][k] = res
        top3 = np.argsort(prob_m, 1)[:, ::-1][:, :3]
        pd.DataFrame({"group": gte, "true": np.array(mc_names)[yte_mc], "pred": np.array(mc_names)[pm],
                      "p_pred": prob_m.max(1).round(4),
                      "top3": [", ".join(f"{mc_names[j]} {prob_m[i, j]:.2f}" for j in top3[i]) for i in range(len(pm))]}
                     ).to_csv(f"{args.out}/test_predictions_mc_k{k}.csv", index=False)
        if k == max(args.k):
            cm = confusion_matrix(yte_mc, pm, labels=range(len(mc_names)))
            pd.DataFrame(cm, index=mc_names, columns=mc_names).to_csv(f"{args.out}/confusion_k{k}.csv")
            plot_confusion(cm, mc_names, f"{args.out}/confusion_k{k}.png")
        print("Kết quả:", {m: round(v, 4) for m, v in res.items()})

        # ---------- C. Thời gian ----------
        summary["latency_ms"][k] = {"binary": latency_ms(mb, Xte_k[0]), "multiclass": latency_ms(mm, Xte_k[0])}
        print(f"Thời gian k={k} (ms/phiên): {summary['latency_ms'][k]}")

    pd.concat(bin_tables, axis=1).round(4).to_csv(f"{args.out}/table2_binary.csv")
    pd.concat(mc_tables, axis=1).round(4).to_csv(f"{args.out}/table3_multiclass.csv")
    pd.DataFrame(summary["latency_ms"]).T.round(2).to_csv(f"{args.out}/table4_latency.csv")
    plot_losses(hist_bin, "Validation loss - nhị phân", f"{args.out}/fig3a_val_loss_binary.png")
    plot_losses(hist_mc, "Validation loss - đa lớp", f"{args.out}/fig3b_val_loss_multiclass.png")

    # ---------- D. Họ malware chưa biết ----------
    benign_te = Xte[yte_bin == 0]
    if len(Xu) and len(benign_te):
        k = max(args.k)
        Xunk = np.concatenate([benign_te, Xu])
        yunk = np.concatenate([np.zeros(len(benign_te), int), np.ones(len(Xu), int)])
        prob = predict_array(bin_models[k], to_input(Xunk, k))[:, 1]
        res = {"RATID": unknown_metrics(yunk, prob, len(benign_te), yu)}
        curves = {"RATID": (roc_curve(yunk, prob), res["RATID"]["auc"])}
        if not args.skip_ratmd:
            print("\n=== RATMD (đơn giản hoá), nhị phân ===")
            set_seed(C.SEED)
            rm = build_ratmd(2)
            a, v = group_split(ytr_bin, gtr, C.VAL_FOLDS)
            kw = dict(batch_size=64, num_workers=args.workers, pin_memory=DEVICE.type == "cuda")
            train_loop(rm, DataLoader(MarkovDataset(Xtr[a], ytr_bin[a]), shuffle=True,
                                      generator=torch.Generator().manual_seed(C.SEED), **kw),
                       DataLoader(MarkovDataset(Xtr[v], ytr_bin[v]), shuffle=False, **kw),
                       args.ratmd_epochs, class_weights(ytr_bin[a], 2))
            probm = predict_proba(rm, DataLoader(MarkovDataset(Xunk, yunk), shuffle=False, **kw))[:, 1]
            res["RATMD_simplified"] = unknown_metrics(yunk, probm, len(benign_te), yu)
            curves["RATMD (đơn giản hoá)"] = (roc_curve(yunk, probm), res["RATMD_simplified"]["auc"])
        summary["unknown"] = res
        plt.figure(figsize=(4.6, 4.2))
        for (name, ((fpr, tpr, _), auc)), col in zip(curves.items(), ["#d62728", "#1f77b4"]):
            plt.plot(fpr, tpr, color=col, label=f"{name} (AUC={auc:.4f})")
        plt.plot([0, 1], [0, 1], "k--", lw=.7)
        plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
        plt.title("ROC - họ malware chưa biết"); plt.legend(loc="lower right")
        plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(f"{args.out}/fig4_roc_unknown.png", dpi=160); plt.close()
    elif args.unknown == "holdout":
        print("\n[bỏ qua thí nghiệm D] không có phiên của họ chưa biết hoặc không có Benign trong tập test")

    with open(f"{args.out}/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=float)
    print("\nTÓM TẮT:\n" + json.dumps(summary, indent=2, ensure_ascii=False, default=float))
    print("\nBảng 2 - nhị phân:\n" + pd.concat(bin_tables, axis=1).round(4).to_string())
    print("\nBảng 3 - đa lớp:\n" + pd.concat(mc_tables, axis=1).round(4).to_string())
    print("\nBảng 4 - thời gian (ms/phiên):\n" + pd.DataFrame(summary["latency_ms"]).T.round(2).to_string())
    print(f"\n# Kết thúc: {time.strftime('%Y-%m-%d %H:%M:%S')} - tổng thời gian {(time.time() - t_start) / 60:.1f} phút")


if __name__ == "__main__":         # bắt buộc trên Windows khi dùng --workers > 0
    main()
