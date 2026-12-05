# Lab: tái hiện RATID

Tái hiện bài báo "A Deep Learning Approach to Early Identification of Remote
Access Trojans" (Tran et al., ĐH Bách khoa Hà Nội): mạng CNN phát hiện và nhận
diện họ RAT từ payload của 5 gói TCP có dữ liệu đầu tiên trong một phiên.

## Cài đặt

    pip install tensorflow dpkt scikit-learn pandas matplotlib

## Chạy

    # Bước 1a: dữ liệu thật (pcap đặt trong data/raw/<nhãn>/)
    python pcap_to_sessions.py --raw data/raw --out data/sessions.npz

    # Bước 1b: hoặc dữ liệu mô phỏng
    python synth_data.py --out data/sessions.npz --scale 1.0

    # Bước 2: xem kiến trúc
    python model.py

    # Bước 3: 4 thí nghiệm (nhị phân, đa lớp, thời gian, RAT chưa biết)
    python train.py --data data/sessions.npz --out outputs
    # chạy thử nhanh:
    python train.py --epochs 5 --k 64 --skip_ratmd

## Kết quả

`outputs/` chứa kết quả mẫu chạy trên dữ liệu mô phỏng (50 epoch, CPU):
table2_binary.csv, table3_multiclass.csv, table4_latency.csv,
fig3a/fig3b (validation loss), fig4_roc_unknown.png, confusion_k256.csv,
summary.json, train_log.txt.

Dữ liệu mô phỏng là ngẫu nhiên, không chứa chữ ký RAT thật, nên số liệu
không so sánh trực tiếp được với bài báo. Lab không chạy bất kỳ mẫu mã độc nào.

## Chi tiết tự chọn (bài báo không nêu)

Pooling 1×2, ReLU ở lớp ẩn, dropout 0,5, Adam mặc định, batch 128,
10% validation. RATMD là bản đơn giản hoá, không phải mã gốc.
