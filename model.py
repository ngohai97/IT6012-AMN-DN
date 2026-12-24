"""Kiến trúc RATID (Hình 2b) và một bản RATMD đơn giản hoá – viết bằng PyTorch.

RATID:
  Input (1, 5, k)                              [PyTorch: kênh đứng trước]
  -> Conv2d 64 bộ lọc 3x3      -> (64, 3, k-2)           [Công thức 1]
  -> MaxPool (1, 2)            -> giảm một nửa chiều rộng [Công thức 2]
  -> Conv2d 128 bộ lọc 3x3     -> (128, 1, ...)
  -> MaxPool (1, 2)
  -> Flatten -> Linear 256 -> Dropout -> Linear n_classes
  Adam + cross-entropy.

Khác bản Keras:
  - Lớp cuối KHÔNG có softmax: nn.CrossEntropyLoss đã gồm log-softmax.
    Khi dự đoán, gọi torch.softmax trên đầu ra (logits) để có xác suất.
  - Khởi tạo trọng số theo mặc định của Keras (Glorot uniform, bias = 0)
    để kết quả sát với bản TensorFlow.

Những chi tiết bài báo KHÔNG nêu (tự chọn, có thể thay đổi):
  kích thước pooling (1x2, suy ra từ "halving the width"), hàm kích hoạt
  ReLU ở các lớp ẩn, tỉ lệ dropout 0.5, learning rate mặc định của Adam.
"""
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from config import DROPOUT, N_TDP


def keras_init(module):
    """Khởi tạo giống Keras: Glorot uniform cho trọng số, 0 cho bias."""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.xavier_uniform_(module.weight)
        nn.init.zeros_(module.bias)


class RATID(nn.Module):
    def __init__(self, k, n_classes, n_tdp=N_TDP, dropout=DROPOUT):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3),        # conv1
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),                    # pool1
            nn.Conv2d(64, 128, kernel_size=3),      # conv2
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),                    # pool2
            nn.Flatten(),
        )
        with torch.no_grad():                        # tính số đặc trưng sau Flatten
            n_flat = self.features(torch.zeros(1, 1, n_tdp, k)).shape[1]
        self.classifier = nn.Sequential(
            nn.Linear(n_flat, 256),                  # dense
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, n_classes),               # output (logits, chưa softmax)
        )
        self.name = f"RATID_k{k}"
        self.apply(keras_init)

    def forward(self, x):                            # x: (batch, 1, n_tdp, k)
        return self.classifier(self.features(x))


def build_ratid(k, n_classes, n_tdp=N_TDP, dropout=DROPOUT):
    return RATID(k, n_classes, n_tdp, dropout)


# ---------------------------------------------------------------------------
# RATMD (Pi et al., 2024) - bản đơn giản hoá cho lab
#   Nối payload của 5 TDP, đếm chuyển tiếp byte a->b, chuẩn hoá theo hàng
#   thành ma trận xác suất Markov 256x256, rồi đưa vào một CNN nhỏ.
#   Đây KHÔNG phải mã gốc của tác giả RATMD, chỉ để minh hoạ so sánh.
# ---------------------------------------------------------------------------
def markov_matrix(session):
    """session: (n_tdp, k) uint8 -> (256, 256) float32."""
    m = np.zeros((256, 256), np.float32)
    for row in session:
        nz = np.nonzero(row)[0]
        if len(nz) == 0:
            continue
        seq = row[: nz[-1] + 1].astype(np.int64)   # bỏ phần đệm 0 ở cuối
        if len(seq) > 1:
            np.add.at(m, (seq[:-1], seq[1:]), 1.0)
    s = m.sum(axis=1, keepdims=True)
    np.divide(m, s, out=m, where=s > 0)
    return m


class MarkovDataset(Dataset):
    """Tính ma trận Markov khi lấy từng mẫu (tiết kiệm RAM).
    Dùng với DataLoader(num_workers > 0) để tính song song trên nhiều nhân CPU."""

    def __init__(self, X, y):
        self.X, self.y = X, y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        m = torch.from_numpy(markov_matrix(self.X[i]))[None]     # (1, 256, 256)
        return m, int(self.y[i])


class RATMD(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.net(torch.zeros(1, 1, 256, 256)).shape[1]
        self.head = nn.Sequential(nn.Linear(n_flat, 128), nn.ReLU(), nn.Dropout(0.5),
                                  nn.Linear(128, n_classes))
        self.name = "RATMD_simplified"
        self.apply(keras_init)

    def forward(self, x):
        return self.head(self.net(x))


def build_ratmd(n_classes):
    return RATMD(n_classes)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def summary(model, input_shape):
    """In kích thước đầu ra từng lớp (tương tự model.summary() của Keras)."""
    x = torch.zeros(1, *input_shape)
    print(f"Model: {model.name}")
    print(f"{'Lớp':<28}{'Output shape':<26}{'Tham số':>12}")
    for block in model.children():
        for layer in block:
            x = layer(x)
            n = sum(p.numel() for p in layer.parameters())
            print(f"{layer.__class__.__name__:<28}{str(tuple(x.shape)):<26}{n:>12,}")
    print(f"Tổng số tham số: {count_params(model):,}")


if __name__ == "__main__":
    from config import CATEGORIES
    n_classes = 1 + len(CATEGORIES)          # Benign + 4 nhóm malware
    for k in (64, 128, 256):
        m = build_ratid(k, n_classes)
        conv1 = m.features[0](torch.zeros(1, 1, N_TDP, k))
        print(f"k={k}: {count_params(m):,} tham số, output conv1={tuple(conv1.shape)}")
    summary(build_ratid(256, n_classes), (1, N_TDP, 256))
