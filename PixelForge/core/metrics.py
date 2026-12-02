"""Full-reference quality metrics: how close is a result to a reference?

Used by the Lab scorecard and by the Arena to rank competing algorithms.
SSIM is implemented here rather than pulled from scikit-image so the
dependency list stays at five packages.
"""
from __future__ import annotations

import cv2
import numpy as np

from .utils import to_gray

_C1 = (0.01 * 255) ** 2
_C2 = (0.03 * 255) ** 2


def align(reference: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Resize ``other`` onto ``reference``'s grid so the two can be compared."""
    rh, rw = reference.shape[:2]
    if other.shape[:2] == (rh, rw):
        return other
    return cv2.resize(other, (rw, rh), interpolation=cv2.INTER_AREA)


def mse(reference: np.ndarray, other: np.ndarray) -> float:
    a = to_gray(reference).astype(np.float64)
    b = to_gray(align(reference, other)).astype(np.float64)
    return float(np.mean((a - b) ** 2))


def psnr(reference: np.ndarray, other: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB. Infinite when the images are identical."""
    error = mse(reference, other)
    if error <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10(255.0 ** 2 / error))


def ssim(reference: np.ndarray, other: np.ndarray) -> float:
    """Structural similarity (Wang et al. 2004) over an 11x11 Gaussian window.

    Compares local luminance, contrast and structure instead of raw pixel
    error, so it tracks perceived quality far better than PSNR. 1.0 is a
    perfect match.
    """
    x = to_gray(reference).astype(np.float64)
    y = to_gray(align(reference, other)).astype(np.float64)
    win, sigma = (11, 11), 1.5
    mu_x = cv2.GaussianBlur(x, win, sigma)
    mu_y = cv2.GaussianBlur(y, win, sigma)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    var_x = cv2.GaussianBlur(x * x, win, sigma) - mu_x2
    var_y = cv2.GaussianBlur(y * y, win, sigma) - mu_y2
    cov = cv2.GaussianBlur(x * y, win, sigma) - mu_xy
    numerator = (2 * mu_xy + _C1) * (2 * cov + _C2)
    denominator = (mu_x2 + mu_y2 + _C1) * (var_x + var_y + _C2)
    return float(np.mean(numerator / denominator))


def sharpness(img: np.ndarray) -> float:
    """Variance of the Laplacian: the standard cheap focus/blur measure."""
    return float(cv2.Laplacian(to_gray(img), cv2.CV_64F).var())


def hist_correlation(reference: np.ndarray, other: np.ndarray) -> float:
    """Correlation of the two intensity histograms, in -1..1."""
    ha = cv2.calcHist([to_gray(reference)], [0], None, [256], [0, 256])
    hb = cv2.calcHist([to_gray(align(reference, other))], [0], None, [256], [0, 256])
    return float(cv2.compareHist(ha, hb, cv2.HISTCMP_CORREL))


def changed_fraction(reference: np.ndarray, other: np.ndarray, tolerance: int = 2) -> float:
    """Percentage of pixels whose intensity moved by more than ``tolerance``."""
    a = to_gray(reference)
    b = to_gray(align(reference, other))
    return float((cv2.absdiff(a, b) > tolerance).mean() * 100.0)


def scorecard(reference: np.ndarray, other: np.ndarray) -> dict[str, float]:
    """Every metric at once, for the Lab readout."""
    return {
        "psnr": psnr(reference, other),
        "ssim": ssim(reference, other),
        "mse": mse(reference, other),
        "changed": changed_fraction(reference, other),
        "sharpness_in": sharpness(reference),
        "sharpness_out": sharpness(other),
        "hist_correlation": hist_correlation(reference, other),
    }


def format_psnr(value: float) -> str:
    return "identical" if np.isinf(value) else f"{value:.1f} dB"
