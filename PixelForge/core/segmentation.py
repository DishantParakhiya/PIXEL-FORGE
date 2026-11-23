"""Module 6 - thresholding and segmentation."""
from __future__ import annotations

import cv2
import numpy as np

from .utils import odd, to_bgr, to_gray

_MODES = {
    "Binary": cv2.THRESH_BINARY,
    "Binary inverse": cv2.THRESH_BINARY_INV,
    "Truncate": cv2.THRESH_TRUNC,
    "To zero": cv2.THRESH_TOZERO,
}


def threshold(img: np.ndarray, thresh: int = 127, mode: str = "Binary"):
    """Global thresholding. Returns ``(image, note)``; the note reports auto T."""
    gray = to_gray(img)
    if mode == "Otsu (auto)":
        t, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return out, f"Otsu T = {t:.0f}"
    if mode == "Triangle (auto)":
        t, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
        return out, f"Triangle T = {t:.0f}"
    t, out = cv2.threshold(gray, float(thresh), 255, _MODES[mode])
    return out, f"T = {int(t)}"


def adaptive_threshold(img: np.ndarray, method: str = "Gaussian", block: int = 11,
                       c: int = 2, invert: bool = False) -> np.ndarray:
    """Threshold each pixel against its local neighbourhood (mean or Gaussian)."""
    gray = to_gray(img)
    flag = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if method == "Gaussian" else cv2.ADAPTIVE_THRESH_MEAN_C
    kind = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    return cv2.adaptiveThreshold(gray, 255, flag, kind, odd(block, 3), int(c))


def kmeans_segment(img: np.ndarray, k: int = 4):
    """Colour segmentation: cluster pixels into k colours (fit on a sample)."""
    bgr = to_bgr(img)
    h, w = bgr.shape[:2]
    pix = bgr.reshape(-1, 3).astype(np.float32)
    n = len(pix)
    k = int(max(2, min(k, 16, n)))
    rng = np.random.default_rng(42)
    sample = pix if n <= 120_000 else pix[rng.choice(n, 120_000, replace=False)]
    cv2.setRNGSeed(42)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, _, centers = cv2.kmeans(sample, k, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    labels = np.empty(n, np.int32)
    for s in range(0, n, 200_000):                       # assign in chunks: low memory
        chunk = pix[s:s + 200_000]
        dist = ((chunk[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels[s:s + 200_000] = dist.argmin(axis=1)
    out = np.clip(centers, 0, 255).astype(np.uint8)[labels].reshape(h, w, 3)
    return out, f"{k} clusters"
