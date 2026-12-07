"""
Linear classifier on image embeddings. Kept free of model imports so that
tools can train and evaluate it from the stored bank alone.
"""
import hashlib

import numpy as np

HELD_OUT_SHARE = 0.2


def is_held_out(slide):
    """Fixed per slide, independent of the rest of the bank, so adding or
    removing other images never moves a slide between training and test and
    accuracy figures stay comparable over time."""
    h = int(hashlib.md5(slide.encode("utf-8")).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < HELD_OUT_SHARE


def _softmax_rows(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def slide_id(file_name):
    """Patches cut from one slide share the series id in their name."""
    if file_name.startswith(("gtex_", "tcga_")):
        return file_name.split("_")[1]
    if file_name.startswith("adp_"):
        return file_name.split("_")[1]  # ADPv2 patch id; slide unknown
    return file_name


class LinearProbe:
    """Multinomial logistic regression on image embeddings (class-balanced)."""

    SCALE = 10.0

    def __init__(self, labels):
        self.labels = labels
        self.W = None
        self.b = None

    def fit(self, X, y, iters=400, lr=1.0, l2=1e-4):
        n, d = X.shape
        c = len(self.labels)
        X = X * self.SCALE
        Y = np.eye(c)[y]
        counts = np.bincount(y, minlength=c).astype(float)
        sample_w = (n / (c * np.maximum(counts, 1)))[y][:, None]
        W, b = np.zeros((d, c)), np.zeros(c)
        for _ in range(iters):
            G = (_softmax_rows(X @ W + b) - Y) * sample_w / n
            W -= lr * (X.T @ G + l2 * W)
            b -= lr * G.sum(axis=0)
        self.W, self.b = W, b
        return self

    def predict_proba(self, X):
        return _softmax_rows((np.atleast_2d(X) * self.SCALE) @ self.W + self.b)


