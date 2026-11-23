"""Module 8 - histogram calculations (pure numbers, no plotting)."""
from __future__ import annotations

import cv2
import numpy as np

from .utils import to_bgr, to_gray


def gray_histogram(img: np.ndarray) -> np.ndarray:
    """256-bin intensity histogram of the luminance image."""
    return cv2.calcHist([to_gray(img)], [0], None, [256], [0, 256]).ravel()


def channel_histograms(img: np.ndarray) -> dict[str, np.ndarray]:
    """Per-channel histograms keyed by 'B', 'G', 'R'."""
    bgr = to_bgr(img)
    return {
        name: cv2.calcHist([bgr], [i], None, [256], [0, 256]).ravel()
        for i, name in enumerate("BGR")
    }


def cdf(hist: np.ndarray) -> np.ndarray:
    """Normalised cumulative distribution (0..1)."""
    total = hist.sum()
    return np.cumsum(hist) / total if total else np.zeros_like(hist)


def stats(img: np.ndarray) -> dict[str, float]:
    """Summary numbers of the luminance distribution."""
    gray = to_gray(img)
    hist = gray_histogram(gray)
    p = hist / max(hist.sum(), 1)
    nz = p[p > 0]
    return {
        "mean": float(gray.mean()),
        "std": float(gray.std()),
        "min": int(gray.min()),
        "max": int(gray.max()),
        "entropy": float(-(nz * np.log2(nz)).sum()),
    }
