# RATID_Mischief_lab – phát hiện và phân loại RAT Android bằng RATID

Áp dụng kiến trúc của bài báo *"A Deep Learning Approach to Early Identification
of Remote Access Trojans"* (Tran et al., ĐH Bách khoa Hà Nội): mạng CNN đọc
payload của **5 gói TCP có dữ liệu (TDP) đầu tiên** trong một phiên, mỗi gói
**k byte đầu** (k = 64 / 128 / 256), để phát hiện sớm lưu lượng RAT.

Một lần chạy `train.py` cho ra **hai mô hình**:

| Mô hình | Lớp | File | Bảng |
|---|---|---|---|
| Nhị phân | Benign / RAT | `bin_k*.pt` | Bảng 2 |
| Đa lớp | Benign + 6 RAT (7 lớp) | `mc_k*.pt` | Bảng 3 |

Dữ liệu ghép từ hai bộ:

| Lớp | Nguồn |
|---|---|
| Benign | CIC-AndMal2017 (phần Benign) |
| AhMyth, AndroidTester, AndroRAT, DroidJack, Saefko, SpyMAX | Android Mischief Dataset (Stratosphere Lab) |

Ghi chú: bài báo dùng RAT Windows (bộ RATDST, 19.000 phiên), còn lab này dùng RAT Android với rất ít dữ liệu (63 phiên C&C).

---

## 1. Các file trong lab

| File | Vai trò |
|---|---|
| `config.py` | Toàn bộ tham số: tên lớp, số TDP, k, cách chia dữ liệu, bộ lọc phiên nền |
| `pcap_to_sessions.py` | Đọc pcap trong `data/raw`, trích ma trận 5 × 256 byte mỗi phiên -> `.npz` |
| `model.py` | Kiến trúc RATID (PyTorch) và RATMD đơn giản hoá |
| `train.py` | Huấn luyện, đánh giá, ghi bảng / hình / mô hình |
| `predict_pcap.py` | Dùng mô hình đã train để kiểm tra file pcap mới |
| `logutil.py` | Ghi mọi thứ in ra màn hình vào file log `.txt` |

---

## 2. Cài đặt

1. Cài các thư viện còn lại:

       pip install dpkt scikit-learn pandas matplotlib

2. Kiểm tra GPU (bằng đúng môi trường Python mà VS Code đang chọn):

       python -c "import torch; print(torch.cuda.is_available())"

3. Cài Wireshark (có kèm `tshark`) cho bước chuẩn bị dữ liệu.

---

## 3. Chuẩn bị dữ liệu

# Cấu trúc sữ liệu

```
data/raw/
├── AhMyth/          *.pcap   (mỗi file 1 phiên C&C)
├── AndroidTester/   *.pcap
├── AndroRAT/        *.pcap   (gồm cả cli_AndroRAT)
├── Benign/          *.pcap   (CIC-AndMal2017)
├── DroidJack/       *.pcap
├── Saefko/          *.pcap
└── SpyMAX/          *.pcap
```

Tên thư mục phải khớp `BENIGN` và `CATEGORIES` trong `config.py`, kể cả chữ
hoa / thường. 

---

## 4. Cấu hình (`config.py`)

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `CATEGORIES` | `["AhMyth", "AndroidTester", "AndroRAT", "DroidJack", "Saefko", "SpyMAX"]` | 6 lớp RAT = 6 thư mục trong `data/raw` |
| `UNKNOWN_FAMILIES` | `[]` | Không để riêng RAT nào (mọi RAT phải có ở cả train lẫn test) |
| `N_TDP`, `PAYLOAD_LENGTHS` | 5, [64, 128, 256] | Như bài báo |
| `MIN_TDP` | 3 | Giữ phiên ≥ 3 TDP, đệm 0 (đặt 5 sẽ mất 10/63 phiên C&C) |
| `MAX_SESSIONS_PER_FILE` | 5 | Giới hạn phiên mỗi file Benign để bớt mất cân bằng |
| `TEST_FOLDS` | 4 | ~25% làm test, bảo đảm cả 6 RAT có trong tập test (với 5 fold AndroRAT có thể vắng) |
| `VAL_FOLDS` | 5 | 20% phần train làm validation |
| `BACKGROUND_PATTERNS` | google, gstatic... | Lọc phiên nền Google/Android trong phần Benign |

---

## 5. Chạy

```powershell
# Bước 1: pcap -> ma trận phiên (in bảng thống kê; log: data\sessions_log.txt)
python pcap_to_sessions.py --raw data\raw --out data\sessions.npz

# Bước 2: huấn luyện và đánh giá (cả nhị phân lẫn 7 lớp)
python train.py --data data\sessions.npz --out outputs --unknown none --skip_ratmd

#   chạy thử nhanh:   --epochs 5 --k 64
#   ép chạy CPU:      --device cpu
#   chỉ một giá trị k: --k 256
```

Kiểm tra sau bước 1: bảng thống kê có 7 dòng; tổng phiên của 6 RAT khoảng 63
(AhMyth 12, AndroidTester 11, AndroRAT 4, DroidJack 14, Saefko 8, SpyMAX 14).

Kiểm tra sau bước 2 (đầu `outputs\train_log.txt`): bảng "Số phiên / số file mỗi
lớp" có cột `test` > 0 cho cả 6 RAT, và không có dòng `[cảnh báo]`.

### Kết quả (`outputs\`)

| File | Nội dung |
|---|---|
| `train_log.txt` | Toàn bộ quá trình chạy, Bảng 2/3/4, tổng thời gian |
| `table2_binary.csv` | Precision / Recall / F1 nhị phân theo k |
| `table3_multiclass.csv` | Precision / Recall / F1 / Support cho 7 lớp theo k |
| `table4_latency.csv` | Thời gian xử lý một phiên (ms) |
| `confusion_k*.csv`, `confusion_k*.png` | Ma trận nhầm lẫn 7 lớp |
| `fig3a/fig3b_val_loss_*.png` | Validation loss theo epoch |
| `test_predictions_bin_k*.csv`, `test_predictions_mc_k*.csv` | Dự đoán từng phiên của tập test (kèm top-3) |
| `summary.json` | Tóm tắt: accuracy, macro-F1, top-3, kết quả gộp theo file, thiết bị |
| `bin_k*.pt`, `mc_k*.pt`, `labels.json` | Mô hình và thông tin để kiểm tra pcap mới |

---

## 6. Kiểm tra một file pcap mới

```powershell
python predict_pcap.py --pcap test\RAT07_AhMyth.pcap --model outputs\bin_k256.pt --c2 147.32.83.230
python predict_pcap.py --pcap test\RAT07_AhMyth.pcap --model outputs\mc_k256.pt  --c2 147.32.83.230
```

- Có thể đưa file **chưa lọc**: script kiểm tra mọi phiên; `--c2` (IP hoặc
  IP:cổng; không chắc cổng thì chỉ ghi IP) tách riêng các phiên C&C để tính tỉ
  lệ phát hiện.
- Mô hình 7 lớp in thêm tên RAT dự đoán và top-3.
- Kết quả: `predictions\predictions.csv`, `predictions\file_summary.csv`,
  `predictions\predict_log.txt`.
- Các phiên C&C của 8 file Mischief đã được dùng để train/test; test lại trên
  chính chúng sẽ cho kết quả cao giả tạo. Kết quả có ý nghĩa cần pcap RAT
  **từ lần lây nhiễm khác**.

---

## 7. Giới hạn cần ghi trong báo cáo

1. **Dữ liệu RAT rất ít:** 63 phiên từ 6 RAT (bài báo: 19.000 phiên từ 23 họ).
   Mỗi RAT chỉ 1–3 phiên trong tập test: một phiên sai làm F1 của lớp đó dao
   động 30–50 điểm. Nên chạy lại với vài `SEED` khác nhau và báo cáo trung bình.
2. **Các phiên của cùng một RAT rất giống nhau** (cùng một lần bắt, cùng máy):
   điểm cao không chứng minh mô hình nhận ra RAT đó ở lần lây nhiễm khác.
3. **Hai bộ dữ liệu bắt khác nhau:** CIC qua Ethernet năm 2017; Mischief qua
   VPN với ứng dụng mới hơn. Mô hình chỉ đọc payload nên ít bị ảnh hưởng hơn
   dùng header, nhưng vẫn có thể học khác biệt giữa hai bộ.
4. **Máy chủ C&C được suy ra từ lưu lượng**; HawkShaw bị loại.
5. **Mất cân bằng lớp:** train dùng trọng số lớp "balanced" và báo cáo macro-F1.
6. **Chia ~75/25** thay vì 80/20 như bài báo, để mọi RAT có mặt trong tập test.

---

## 8. Chi tiết tự chọn (bài báo không nêu)

Pooling 1×2, ReLU ở lớp ẩn, dropout 0,5, Adam (lr = 0,001, eps = 1e-7),
batch 128, khởi tạo trọng số Glorot uniform (mặc định Keras), trọng số lớp
"balanced".
