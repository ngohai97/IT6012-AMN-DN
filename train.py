"""Bước 2-4: huấn luyện và đánh giá RATID như mục 5 của bài báo.

Thí nghiệm:
  A. Phân loại nhị phân (Benign / RAT) trên 19 họ đã biết, k = 64/128/256  -> Bảng 2
  B. Phân loại đa lớp (Benign + 19 họ), k = 64/128/256                   -> Bảng 3
  C. Thời gian xử lý một phiên                                          -> Bảng 4
  D. Phát hiện 4 họ chưa biết bằng mô hình nhị phân k=256,
     so sánh với RATMD (bản đơn giản hoá)                               -> Hình 4
Hình 3 (validation loss theo epoch) được vẽ từ lịch sử huấn luyện A, B.

Cách chạy:
    python train.py --data data/sessions.npz --out outputs
    python train.py --epochs 10 --skip_ratmd          # chạy nhanh để thử
"""
import argparse
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split

import config as C
from model import MarkovSequence, build_ratid, build_ratmd


def set_seed(seed):
    np.random.seed(seed)
    tf.random.set_seed(seed)


def to_input(X_uint8, k):
    """Cắt k byte đầu và chuẩn hoá Min-Max về [0,1] (byte/255)."""
    return (X_uint8[:, :, :k].astype(np.float32) / 255.0)[..., None]


def split(X, y):
    """Tách dữ liệu như mục 5.1: 19 họ + Benign chia 80/20, 4 họ chưa biết để riêng."""
    unknown = np.isin(y, C.UNKNOWN_FAMILIES)
    Xk, yk = X[~unknown], y[~unknown]
    Xu, yu = X[unknown], y[unknown]
    Xtr, Xte, ytr, yte = train_test_split(Xk, yk, test_size=C.TEST_SIZE,
                                          stratify=yk, random_state=C.SEED)
    return Xtr, Xte, ytr, yte, Xu, yu


def fit(model, Xtr, ytr, epochs, out_prefix):
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=C.VAL_SIZE,
                                      stratify=ytr, random_state=C.SEED)
    hist = model.fit(Xa, ya, validation_data=(Xv, yv), epochs=epochs,
                     batch_size=C.BATCH_SIZE, verbose=2)
    pd.DataFrame(hist.history).to_csv(out_prefix + "_history.csv", index=False)
    return hist.history


def report_df(y_true, y_pred, names):
    r = classification_report(y_true, y_pred, labels=list(range(len(names))),
                              target_names=names, output_dict=True,
                              zero_division=0)
    rows = {n: [r[n]["precision"], r[n]["recall"], r[n]["f1-score"]] for n in names}
    return pd.DataFrame(rows, index=["Precision", "Recall", "F1"]).T


def latency_ms(model, sample, n=300):
    """Thời gian suy luận trung bình cho 1 phiên (batch = 1)."""
    x = tf.constant(sample[None])
    for _ in range(20):
        model(x, training=False)
    t = time.perf_counter()
    for _ in range(n):
        model(x, training=False)
    return (time.perf_counter() - t) / n * 1000


def plot_losses(histories, title, path):
    plt.figure(figsize=(5.5, 3.6))
    colors = {64: "#d62728", 128: "#1f77b4", 256: "#2ca02c"}
    for k, h in histories.items():
        plt.plot(range(1, len(h["val_loss"]) + 1), h["val_loss"],
                 label=f"{k} bytes", color=colors.get(k))
    plt.xlabel("Epoch"); plt.ylabel("Validation loss"); plt.title(title)
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(path, dpi=160); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sessions.npz")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--k", type=int, nargs="+", default=C.PAYLOAD_LENGTHS)
    ap.add_argument("--skip_ratmd", action="store_true")
    ap.add_argument("--ratmd_epochs", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    set_seed(C.SEED)

    d = np.load(args.data, allow_pickle=False)
    X, y = d["X"], d["y"].astype(str)
    print(f"Dữ liệu: {X.shape}, {len(np.unique(y))} nhãn")
    Xtr, Xte, ytr, yte, Xu, yu = split(X, y)

    known = [f for f in C.KNOWN_FAMILIES if f in set(y)]
    mc_names = [C.BENIGN] + known
    mc_index = {n: i for i, n in enumerate(mc_names)}
    ytr_mc = np.array([mc_index[v] for v in ytr])
    yte_mc = np.array([mc_index[v] for v in yte])
    ytr_bin = (ytr != C.BENIGN).astype(int)
    yte_bin = (yte != C.BENIGN).astype(int)

    summary = {"n_train": int(len(Xtr)), "n_test": int(len(Xte)),
               "n_unknown": int(len(Xu)), "epochs": args.epochs,
               "binary": {}, "multiclass": {}, "latency_ms": {}}
    bin_tables, mc_tables = {}, {}
    hist_bin, hist_mc = {}, {}
    bin_models = {}

    for k in args.k:
        Xtr_k, Xte_k = to_input(Xtr, k), to_input(Xte, k)

        # ---------- A. Nhị phân ----------
        print(f"\n=== Nhị phân, k={k} ===")
        set_seed(C.SEED)
        mb = build_ratid(k, 2)
        hist_bin[k] = fit(mb, Xtr_k, ytr_bin, args.epochs, f"{args.out}/bin_k{k}")
        pb = mb.predict(Xte_k, verbose=0).argmax(1)
        bin_tables[k] = report_df(yte_bin, pb, ["Benign", "RAT"])
        summary["binary"][k] = {"accuracy": accuracy_score(yte_bin, pb),
                                "macro_f1": f1_score(yte_bin, pb, average="macro")}
        bin_models[k] = mb

        # ---------- B. Đa lớp ----------
        print(f"\n=== Đa lớp, k={k} ===")
        set_seed(C.SEED)
        mm = build_ratid(k, len(mc_names))
        hist_mc[k] = fit(mm, Xtr_k, ytr_mc, args.epochs, f"{args.out}/mc_k{k}")
        pm = mm.predict(Xte_k, verbose=0).argmax(1)
        mc_tables[k] = report_df(yte_mc, pm, mc_names)
        summary["multiclass"][k] = {
            "accuracy": accuracy_score(yte_mc, pm),
            "macro_f1": f1_score(yte_mc, pm, average="macro"),
            "families_f1_gt_0.97": int((mc_tables[k].loc[known, "F1"] > 0.97).sum()),
        }
        if k == max(args.k):
            cm = confusion_matrix(yte_mc, pm, labels=range(len(mc_names)))
            pd.DataFrame(cm, index=mc_names, columns=mc_names).to_csv(
                f"{args.out}/confusion_k{k}.csv")

        # ---------- C. Thời gian ----------
        summary["latency_ms"][k] = {"binary": latency_ms(mb, Xte_k[0]),
                                    "multiclass": latency_ms(mm, Xte_k[0])}
        print(f"Latency k={k}: {summary['latency_ms'][k]}")

    # Ghi Bảng 2, Bảng 3
    pd.concat(bin_tables, axis=1).round(4).to_csv(f"{args.out}/table2_binary.csv")
    pd.concat(mc_tables, axis=1).round(4).to_csv(f"{args.out}/table3_multiclass.csv")
    pd.DataFrame(summary["latency_ms"]).T.round(2).to_csv(f"{args.out}/table4_latency.csv")
    plot_losses(hist_bin, "Validation loss - nhị phân", f"{args.out}/fig3a_val_loss_binary.png")
    plot_losses(hist_mc, "Validation loss - đa lớp", f"{args.out}/fig3b_val_loss_multiclass.png")

    # ---------- D. RAT chưa biết ----------
    if len(Xu):
        k = max(args.k)
        benign_te = Xte[yte == C.BENIGN]
        Xunk = np.concatenate([benign_te, Xu])
        yunk = np.concatenate([np.zeros(len(benign_te), int), np.ones(len(Xu), int)])
        prob = bin_models[k].predict(to_input(Xunk, k), verbose=0)[:, 1]
        pred = (prob >= 0.5).astype(int)
        res = {"RATID": {
            "accuracy": accuracy_score(yunk, pred),
            "weighted_f1": f1_score(yunk, pred, average="weighted"),
            "auc": roc_auc_score(yunk, prob),
            "detected_per_family": {f: float(pred[len(benign_te):][yu == f].mean())
                                    for f in C.UNKNOWN_FAMILIES if f in set(yu)},
        }}
        curves = {"RATID": roc_curve(yunk, prob)}

        if not args.skip_ratmd:
            print("\n=== RATMD (đơn giản hoá), nhị phân ===")
            set_seed(C.SEED)
            rm = build_ratmd(2)
            Xa, Xv, ya, yv = train_test_split(Xtr, ytr_bin, test_size=C.VAL_SIZE,
                                              stratify=ytr_bin, random_state=C.SEED)
            rm.fit(MarkovSequence(Xa, ya), validation_data=MarkovSequence(Xv, yv, shuffle=False),
                   epochs=args.ratmd_epochs, verbose=2)
            probm = rm.predict(MarkovSequence(Xunk, yunk, shuffle=False), verbose=0)[:, 1]
            predm = (probm >= 0.5).astype(int)
            res["RATMD_simplified"] = {
                "accuracy": accuracy_score(yunk, predm),
                "weighted_f1": f1_score(yunk, predm, average="weighted"),
                "auc": roc_auc_score(yunk, probm),
                "detected_per_family": {f: float(predm[len(benign_te):][yu == f].mean())
                                        for f in C.UNKNOWN_FAMILIES if f in set(yu)},
            }
            curves["RATMD (đơn giản hoá)"] = roc_curve(yunk, probm)

        summary["unknown"] = res
        plt.figure(figsize=(4.6, 4.2))
        for (name, (fpr, tpr, _)), col in zip(curves.items(), ["#d62728", "#1f77b4"]):
            key = "RATID" if name == "RATID" else "RATMD_simplified"
            plt.plot(fpr, tpr, color=col, label=f"{name} (AUC={res[key]['auc']:.4f})")
        plt.plot([0, 1], [0, 1], "k--", lw=.7)
        plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
        plt.title("ROC - RAT chưa biết"); plt.legend(loc="lower right")
        plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(f"{args.out}/fig4_roc_unknown.png", dpi=160); plt.close()

    with open(f"{args.out}/summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=float)
    print("\nTÓM TẮT:\n" + json.dumps(summary, indent=2, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
