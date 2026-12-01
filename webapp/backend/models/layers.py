"""Các lớp tự định nghĩa của chuỗi EfficientNet-B0 — chép nguyên từ notebook bước 8 phần 3
(`8-efficientnetb0-aug-es-focal-msa-agcnn-16-mil3`, cell 15-16 và cell 23). KHÔNG đổi tên lớp/thứ tự tạo lớp:
file .h5 (save_weights) được nạp theo đúng thứ tự các lớp có trọng số.
Đầu gộp của bước 8 (kernel, bias, attention) được đọc thẳng bằng h5py trong efficientnet_agcnn.py, không cần lớp Keras.

Module này import tensorflow -> chỉ import sau khi đã đặt TF_USE_LEGACY_KERAS=1.
"""
import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import tensorflow as tf  # noqa: E402

KL = tf.keras.layers

# Siêu tham số lớp dense MSA (MSA-Net, Chen et al., 2026) đúng như notebook
MSA_CH = 64
MSA_REDUCTION = 4
MSA_SA_KERNEL = 7


class MSAModule(KL.Layer):
    """Nhận [F1, F2] cùng kích thước (N, H, W, C); trả về ghép kênh (N, H, W, 2C)."""

    def __init__(self, reduction=4, sa_kernel=7, **kwargs):
        super().__init__(**kwargs)
        self.reduction, self.sa_kernel = reduction, sa_kernel

    def build(self, input_shape):
        c = int(input_shape[0][-1])
        assert all(int(s[-1]) == c for s in input_shape), input_shape
        hid = max(1, c // self.reduction)
        self.mlp1 = [KL.Dense(hid, activation="relu", name=f"msa_ca{i}_fc1") for i in (1, 2)]
        self.mlp2 = [KL.Dense(c, name=f"msa_ca{i}_fc2") for i in (1, 2)]
        self.sa = [KL.Conv2D(1, self.sa_kernel, padding="same", name=f"msa_sa{i}_conv") for i in (1, 2)]
        super().build(input_shape)

    def call(self, inputs):
        f = [tf.cast(t, self.compute_dtype) for t in inputs]
        v = [tf.sigmoid(self.mlp2[i](self.mlp1[i](tf.reduce_mean(f[i], axis=[1, 2])))
                        + self.mlp2[i](self.mlp1[i](tf.reduce_max(f[i], axis=[1, 2])))) for i in range(2)]
        v = tf.nn.softmax(tf.stack(v, axis=0), axis=0)
        f = [f[i] * v[i][:, None, None, :] for i in range(2)]
        m = [tf.sigmoid(self.sa[i](tf.concat([tf.reduce_mean(f[i], axis=3, keepdims=True),
                                              tf.reduce_max(f[i], axis=3, keepdims=True)], axis=3))) for i in range(2)]
        m = tf.nn.softmax(tf.stack(m, axis=0), axis=0)
        return tf.concat([f[0] * m[0], f[1] * m[1]], axis=-1)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"reduction": self.reduction, "sa_kernel": self.sa_kernel})
        return cfg


def conv_bn_relu(t, ch, k, name):
    t = KL.Conv2D(ch, k, padding="same", use_bias=False, name=f"{name}_conv")(t)
    t = KL.BatchNormalization(name=f"{name}_bn")(t)
    return KL.Activation("relu", name=f"{name}_relu")(t)


def build_msa_branches(top, ch):
    f1 = conv_bn_relu(conv_bn_relu(top, 4 * ch, 1, "msa_p1_1x1"), ch, 3, "msa_p1_3x3")
    f2 = conv_bn_relu(conv_bn_relu(top, 4 * ch, 1, "msa_p2_1x1"), 2 * ch, 3, "msa_p2_3x3a")
    f2 = conv_bn_relu(f2, ch, 3, "msa_p2_3x3b")
    return f1, f2


def build_b0_msa(n_classes, name):
    """EfficientNet-B0 (không top) + lớp dense MSA + GAP + Dense sigmoid — cùng cấu trúc bước 6b / nhánh cục bộ.
    weights=None: trọng số (kể cả mean/variance của lớp Normalization đã gộp 1/sqrt(std)) nạp từ file .h5."""
    from tensorflow.keras.applications.efficientnet import EfficientNetB0

    inp = KL.Input(shape=(224, 224, 3))
    base = EfficientNetB0(include_top=False, input_tensor=inp, input_shape=(224, 224, 3), pooling=None, weights=None)
    top = base.output
    assert tuple(top.shape[1:]) == (7, 7, 1280), top.shape
    f1, f2 = build_msa_branches(top, MSA_CH)
    msa = MSAModule(reduction=MSA_REDUCTION, sa_kernel=MSA_SA_KERNEL, name="msa")([f1, f2])
    xc = KL.Concatenate(name="msa_concat")([top, msa])
    x = KL.GlobalAveragePooling2D(name="avg_pool")(xc)
    out = KL.Dense(n_classes, activation="sigmoid", name="predictions")(x)
    return tf.keras.Model(inp, out, name=name)
