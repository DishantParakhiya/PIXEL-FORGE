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


def scharr(img: np.ndarray, direction: str = "Both") -> np.ndarray:
    """Sobel's better-behaved cousin: a fixed 3x3 with lower angular error.

    Sobel's 3x3 weights are a rough approximation of a derivative. Scharr's
    [-3, 0, 3; -10, 0, 10; -3, 0, 3] is optimised for rotational symmetry,
    so diagonal edges come out at the strength they deserve.
    """
    gray = to_gray(img)
    gx = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
    gy = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
    if direction.startswith("X"):
        return _to_uint8(gx)
    if direction.startswith("Y"):
        return _to_uint8(gy)
    return _to_uint8(np.hypot(gx, gy))


def difference_of_gaussians(img: np.ndarray, sigma: float = 1.0, ratio: float = 1.6,
                            boost: float = 1.0) -> np.ndarray:
    """Subtract two blurs of different widths: a band-pass that finds blobs.

    It approximates the Laplacian of a Gaussian, which is what SIFT searches
    across scales to find keypoints. The ratio sets which feature size wins.
    """
    gray = to_gray(img).astype(np.float64)
    s1 = max(float(sigma), 0.1)
    s2 = s1 * max(float(ratio), 1.05)
    narrow = cv2.GaussianBlur(gray, (0, 0), s1)
    wide = cv2.GaussianBlur(gray, (0, 0), s2)
    return _to_uint8((narrow - wide) * float(boost))
