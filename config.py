"""Cấu hình chung: áp dụng kiến trúc RATID (Tran et al.) cho
Benign của CIC-AndMal2017 + RAT Android của Android Mischief Dataset.

Giữ nguyên theo bài báo:
  - mỗi phiên = 5 gói TCP có dữ liệu (TDP) đầu tiên
  - mỗi TDP giữ k byte đầu (k = 64 / 128 / 256)
  - 50 epoch, Adam, sparse categorical cross-entropy
Thay đổi cho bộ dữ liệu ghép này:
  - chỉ 2 lớp: Benign / RAT (mỗi RAT chỉ có 1 file pcap, không đủ để phân loại theo họ)
  - file RAT phải được LỌC TRƯỚC, chỉ giữ phiên tới máy chủ C&C (xem README / hướng dẫn),
    vì ~96% số phiên trong file RAT là lưu lượng bình thường của điện thoại
  - chia train/test theo FILE pcap: RAT ở tập test là RAT mô hình chưa từng thấy
  - lọc phiên nền của hệ điều hành, chấp nhận phiên ngắn hơn 5 TDP (đệm 0)
"""

# ---------------------------------------------------------------------------
# Biểu diễn phiên
# ---------------------------------------------------------------------------
N_TDP = 5                      # số TDP biểu diễn một phiên (bài báo: 5)
PAYLOAD_LENGTHS = [64, 128, 256]
KMAX = 256                     # số byte tối đa lưu cho mỗi TDP trong file .npz

MIN_TDP = 3                    # giữ phiên có >= MIN_TDP TDP; thiếu so với N_TDP thì đệm 0
                               # (đặt = 5 sẽ mất 10/63 phiên C&C)
MAX_SESSIONS_PER_FILE = 1     # mỗi file RAT chỉ có 1 phiên; giới hạn phiên Benign mỗi file để bớt mất cân bằng (63 phiên RAT chia cho 6 lớp)
# ---------------------------------------------------------------------------
# Nhãn – tên thư mục CẤP 1 trong data/raw chính là tên lớp (khớp cả chữ hoa/thường)
#   data/raw/Benign/**/*.pcap            (pcap benign của CIC-AndMal2017)
#   data/raw/AhMyth/*.pcap               (mỗi file = 1 phiên C&C)
#   data/raw/AndroidTester/*.pcap
#   data/raw/AndroRAT/*.pcap             (gồm cả các phiên của cli_AndroRAT)
#   data/raw/DroidJack/*.pcap
#   data/raw/Saefko/*.pcap
#   data/raw/SpyMAX/*.pcap
# ---------------------------------------------------------------------------
BENIGN = "Benign"
CATEGORIES = ["AhMyth", "AndroidTester", "AndroRAT", "DroidJack", "Saefko", "SpyMAX"]           
# Không để riêng RAT nào: mọi RAT phải có mặt ở cả train lẫn test để phân loại đa lớp.
UNKNOWN_FAMILIES = []

# ---------------------------------------------------------------------------
# Lọc phiên nền (dịch vụ Google / Android chạy ngầm trên điện thoại).
# Vẫn cần cho phần Benign của CIC. File RAT đã lọc C&C nên không bị ảnh hưởng.
# ---------------------------------------------------------------------------
BACKGROUND_PATTERNS = [b"google", b"gstatic", b"googleapis", b"gvt1",
                       b"android.com", b"crashlytics"]
BACKGROUND_PORTS = {5228}      # Firebase Cloud Messaging

# ---------------------------------------------------------------------------
# Huấn luyện
# ---------------------------------------------------------------------------
EPOCHS = 50
BATCH_SIZE = 128
TEST_FOLDS = 4            # 4 fold -> ~25% làm test: bảo đảm cả 6 RAT (kể cả AndroRAT chỉ có 4 phiên)
                          # đều có phiên trong tập test (bài báo: 20%; với 5 fold AndroRAT có thể vắng mặt)
VAL_FOLDS = 5             # 20% phần train làm validation, để mỗi RAT có phiên validation
DROPOUT = 0.5             # bài báo không nêu, chọn giá trị phổ biến
SEED = 42
