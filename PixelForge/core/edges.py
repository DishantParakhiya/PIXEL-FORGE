"""Module 5 - edge detection (Canny, Sobel, Laplacian)."""
from __future__ import annotations

import cv2
import numpy as np

from .utils import odd, to_gray


def _to_uint8(response: np.ndarray) -> np.ndarray:
    """Scale an absolute float gradient response into 0..255 for display."""
    return cv2.normalize(np.abs(response), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def canny(img: np.ndarray, low: int = 80, high: int = 160, blur: bool = True) -> np.ndarray:
    """Canny needs an 8-bit single-channel image; thresholds are auto-ordered."""
    gray = to_gray(img)
    if blur:
        gray = cv2.GaussianBlur(gray, (5, 5), 1.4)
    lo, hi = sorted((int(low), int(high)))
    return cv2.Canny(gray, lo, hi)


def sobel(img: np.ndarray, ksize: int = 3, direction: str = "Both") -> np.ndarray:
    """Run in float64 so negative gradients are not clipped, then take |.|."""
    gray = to_gray(img)
    k = min(odd(ksize), 7)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
    if direction.startswith("X"):
        return _to_uint8(gx)
    if direction.startswith("Y"):
        return _to_uint8(gy)
    return _to_uint8(np.hypot(gx, gy))


def laplacian(img: np.ndarray, ksize: int = 3, blur: bool = True) -> np.ndarray:
    gray = to_gray(img)
    if blur:
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
    k = min(odd(ksize), 7)
    return _to_uint8(cv2.Laplacian(gray, cv2.CV_64F, ksize=k))
