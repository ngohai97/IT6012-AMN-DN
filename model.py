"""Kiến trúc RATID (Hình 2b) và một bản RATMD đơn giản hoá để so sánh.

RATID:
  Input (5, k, 1)
  -> Conv2D 64 bộ lọc 3x3      -> (3, k-2, 64)           [Công thức 1]
  -> MaxPooling (1, 2)         -> giảm một nửa chiều rộng [Công thức 2]
  -> Conv2D 128 bộ lọc 3x3     -> (1, ..., 128)
  -> MaxPooling (1, 2)
  -> Flatten -> Dense 256 -> Dropout -> Dense n_classes (Softmax)
  Adam + sparse categorical cross-entropy.

Những chi tiết bài báo KHÔNG nêu (tự chọn, có thể thay đổi):
  kích thước pooling (1x2, suy ra từ "halving the width"), hàm kích hoạt
  ReLU ở các lớp ẩn, tỉ lệ dropout 0.5, learning rate mặc định của Adam.
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from config import DROPOUT, N_TDP


def build_ratid(k, n_classes, n_tdp=N_TDP, dropout=DROPOUT):
    model = keras.Sequential([
        layers.Input(shape=(n_tdp, k, 1)),
        layers.Conv2D(64, (3, 3), activation="relu", name="conv1"),
        layers.MaxPooling2D((1, 2), name="pool1"),
        layers.Conv2D(128, (3, 3), activation="relu", name="conv2"),
        layers.MaxPooling2D((1, 2), name="pool2"),
        layers.Flatten(name="flatten"),
        layers.Dense(256, activation="relu", name="dense"),
        layers.Dropout(dropout, name="dropout"),
        layers.Dense(n_classes, activation="softmax", name="output"),
    ], name=f"RATID_k{k}")
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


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


class MarkovSequence(keras.utils.Sequence):
    """Tính ma trận Markov theo từng batch để tiết kiệm RAM."""

    def __init__(self, X, y, batch_size=64, shuffle=True, seed=0):
        super().__init__()
        self.X, self.y = X, y
        self.bs, self.shuffle = batch_size, shuffle
        self.rng = np.random.default_rng(seed)
        self.idx = np.arange(len(X))
        if shuffle:
            self.rng.shuffle(self.idx)

    def __len__(self):
        return int(np.ceil(len(self.X) / self.bs))

    def __getitem__(self, i):
        b = self.idx[i * self.bs:(i + 1) * self.bs]
        M = np.stack([markov_matrix(self.X[j]) for j in b])[..., None]
        return M, self.y[b]

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.idx)


def build_ratmd(n_classes):
    model = keras.Sequential([
        layers.Input(shape=(256, 256, 1)),
        layers.Conv2D(32, (5, 5), strides=2, activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(n_classes, activation="softmax"),
    ], name="RATMD_simplified")
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


if __name__ == "__main__":
    for k in (64, 128, 256):
        m = build_ratid(k, 20)
        print(f"k={k}: {m.count_params():,} tham số, "
              f"output conv1={m.get_layer('conv1').output.shape}")
    build_ratid(256, 20).summary()
