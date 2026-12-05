"""Cấu hình chung cho lab tái hiện RATID (Tran et al.).

Các giá trị mặc định bám theo bài báo:
  - mỗi phiên = 5 gói TCP có dữ liệu (TDP) đầu tiên
  - mỗi TDP giữ k byte đầu (k = 64 / 128 / 256)
  - 50 epoch, Adam, sparse categorical cross-entropy
"""

# Số TDP biểu diễn một phiên (bài báo: 5, vì mọi họ RAT cần tối thiểu 5 TDP)
N_TDP = 5

# Các độ dài payload được thử nghiệm trong bài báo
PAYLOAD_LENGTHS = [64, 128, 256]

# 23 họ RAT trong RATDST (Bảng 1)
ALL_RAT_FAMILIES = [
    "Apocalypse", "Babylon", "BXRat", "CloudNet", "Coringa", "ct0s",
    "EagleMonitor", "Frutas", "Graeme", "jSpy", "L6-RAT", "MLRat", "njRat",
    "NovaLite", "Paradox", "Proton", "Quasar", "RemoteControl", "Revenge",
    "Vanguard", "Warzone", "xRat", "XWORM",
]

# 4 họ chỉ dùng để kiểm thử, đóng vai trò "RAT chưa biết" (mục 5.1)
UNKNOWN_FAMILIES = ["Vanguard", "Warzone", "xRat", "XWORM"]

# 19 họ dùng để huấn luyện
KNOWN_FAMILIES = [f for f in ALL_RAT_FAMILIES if f not in UNKNOWN_FAMILIES]

BENIGN = "Benign"

# Số mẫu mỗi họ theo Bảng 1 (dùng cho dữ liệu mô phỏng)
SAMPLES_PER_FAMILY = {
    "Apocalypse": 500, "Babylon": 980, "BXRat": 500, "CloudNet": 1000,
    "Coringa": 500, "ct0s": 630, "EagleMonitor": 500, "Frutas": 1000,
    "Graeme": 990, "jSpy": 1000, "L6-RAT": 1000, "MLRat": 1000,
    "njRat": 1000, "NovaLite": 1000, "Paradox": 1000, "Proton": 1000,
    "Quasar": 1000, "RemoteControl": 500, "Revenge": 1000, "Vanguard": 500,
    "Warzone": 500, "xRat": 1000, "XWORM": 900,
}
N_BENIGN = 24938

# Huấn luyện
EPOCHS = 50
BATCH_SIZE = 128
TEST_SIZE = 0.20          # 80% train/val, 20% test
VAL_SIZE = 0.10           # lấy 10% của phần train làm validation
DROPOUT = 0.5             # bài báo không nêu, chọn giá trị phổ biến
SEED = 42
