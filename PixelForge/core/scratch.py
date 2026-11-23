"""From-scratch NumPy implementations (no cv2 calls) for viva demonstrations.

Each function is written to be readable first. The app compares them against
OpenCV's output to prove they compute the same thing.
"""
from __future__ import annotations

import numpy as np

KERNEL_NAMES = ("Gaussian", "Box blur", "Sharpen", "Sobel X", "Laplacian", "Emboss")


def gaussian_kernel(ksize: int = 5, sigma: float = 1.2) -> np.ndarray:
    """2-D Gaussian G(x,y) = exp(-(x^2 + y^2) / 2 sigma^2), normalised to sum 1."""
    ax = np.arange(ksize) - ksize // 2
    g = np.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    kernel = np.outer(g, g)
    return kernel / kernel.sum()


def named_kernel(name: str, ksize: int = 5, sigma: float = 1.2) -> np.ndarray:
    if name == "Gaussian":
        return gaussian_kernel(ksize, sigma)
    if name == "Box blur":
        return np.full((ksize, ksize), 1.0 / ksize ** 2)
    table = {
        "Sharpen": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
        "Sobel X": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        "Laplacian": [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
        "Emboss": [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]],
    }
    return np.array(table[name], dtype=np.float64)


def conv2d(gray: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Sliding-window weighted sum (correlation, as cv2.filter2D computes it).

    Border pixels use reflection (OpenCV's BORDER_REFLECT_101). The loop runs
    over kernel entries rather than pixels, so each step is one vectorised
    multiply-add over the whole image.
    """
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    h, w = gray.shape
    padded = np.pad(gray.astype(np.float64), ((ph, ph), (pw, pw)), mode="reflect")
    out = np.zeros((h, w), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            out += kernel[i, j] * padded[i:i + h, j:j + w]
    return out


def to_display(response: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Turn a float filter response into a displayable uint8 image."""
    if abs(kernel.sum() - 1.0) < 1e-6:                       # intensity-preserving kernel
        return np.clip(np.rint(response), 0, 255).astype(np.uint8)
    mag = np.abs(response)                                   # derivative-style kernel
    peak = mag.max()
    return (mag / peak * 255).astype(np.uint8) if peak > 0 else mag.astype(np.uint8)


def equalize_lut(gray: np.ndarray) -> np.ndarray:
    """Equalization mapping: s_k = round(255 * (cdf(k) - cdf_min) / (N - cdf_min))."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    cdf = np.cumsum(hist)
    nonzero = np.nonzero(hist)[0]
    cdf_min = hist[nonzero[0]]                                # pixel count of the darkest used level
    total = gray.size
    if total == cdf_min:                                      # flat image: nothing to do
        return np.arange(256, dtype=np.uint8)
    lut = np.rint((cdf - cdf_min) / (total - cdf_min) * 255.0)
    return np.clip(lut, 0, 255).astype(np.uint8)


def equalize(gray: np.ndarray) -> np.ndarray:
    return equalize_lut(gray)[gray]


def otsu_threshold(gray: np.ndarray):
    """Pick T maximising between-class variance. Returns ``(T, sigma_b_curve)``.

    sigma_b^2(t) = (mu_T * w0(t) - mu(t))^2 / (w0(t) * (1 - w0(t)))
    """
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    levels = np.arange(256)
    w0 = np.cumsum(p)
    mu = np.cumsum(p * levels)
    mu_total = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_total * w0 - mu) ** 2 / (w0 * (1.0 - w0))
    sigma_b = np.nan_to_num(sigma_b, nan=0.0, posinf=0.0, neginf=0.0)
    return int(np.argmax(sigma_b)), sigma_b


def threshold(gray: np.ndarray, t: int) -> np.ndarray:
    """Binary threshold: 255 where pixel > t, else 0."""
    return np.where(gray > t, 255, 0).astype(np.uint8)
