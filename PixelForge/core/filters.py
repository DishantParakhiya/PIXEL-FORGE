"""Module 4 - filtering and noise removal (plus a noise generator for demos)."""
from __future__ import annotations

import cv2
import numpy as np

from .utils import odd


def gaussian_blur(img: np.ndarray, ksize: int = 5, sigma: float = 0.0) -> np.ndarray:
    k = odd(ksize)
    return cv2.GaussianBlur(img, (k, k), float(sigma))


def median_blur(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    return cv2.medianBlur(img, odd(ksize, 3))


def bilateral(img: np.ndarray, d: int = 9, sigma_color: float = 75, sigma_space: float = 75) -> np.ndarray:
    return cv2.bilateralFilter(img, int(d), float(sigma_color), float(sigma_space))


def average_blur(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    k = odd(ksize)
    return cv2.blur(img, (k, k))


def nlm_denoise(img: np.ndarray, strength: float = 10.0, template: int = 7,
                search: int = 21) -> np.ndarray:
    """Non-local means: average pixels whose *neighbourhoods* look alike.

    Unlike a blur, the averaged pixels do not have to be nearby, so repeated
    texture is reinforced rather than smeared. It is the slowest filter here.
    """
    h = float(strength)
    t, s = odd(template, 3), odd(search, 7)
    if img.ndim == 2:
        return cv2.fastNlMeansDenoising(img, None, h, t, s)
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, t, s)


def motion_blur(img: np.ndarray, size: int = 15, angle: int = 0) -> np.ndarray:
    """Convolve with a line kernel: what a moving camera records."""
    k = odd(size, 3)
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0
    rotation = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(angle), 1.0)
    kernel = cv2.warpAffine(kernel, rotation, (k, k))
    total = kernel.sum()
    return cv2.filter2D(img, -1, kernel / total if total > 0 else kernel)


def add_noise(img: np.ndarray, kind: str = "Salt & pepper", amount: float = 5.0, seed: int = 0) -> np.ndarray:
    """Deterministic noise so filter comparisons are reproducible."""
    rng = np.random.default_rng(seed)
    if kind == "Gaussian":
        noisy = img.astype(np.float32) + rng.normal(0, float(amount) * 2.5, img.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    if kind == "Speckle":
        base = img.astype(np.float32)
        return np.clip(base + base * rng.normal(0, float(amount) / 100.0, img.shape), 0, 255).astype(np.uint8)
    if kind == "Poisson":
        scale = max(float(amount), 0.5)
        base = img.astype(np.float32) / 255.0 * (255.0 / scale)
        return np.clip(rng.poisson(base) * scale, 0, 255).astype(np.uint8)
    frac = float(amount) / 100.0
    out = img.copy()
    mask = rng.random(img.shape[:2])
    out[mask < frac / 2] = 0
    out[mask > 1 - frac / 2] = 255
    return out
