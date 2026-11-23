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


def add_noise(img: np.ndarray, kind: str = "Salt & pepper", amount: float = 5.0, seed: int = 0) -> np.ndarray:
    """Deterministic noise so filter comparisons are reproducible."""
    rng = np.random.default_rng(seed)
    if kind == "Gaussian":
        noisy = img.astype(np.float32) + rng.normal(0, float(amount) * 2.5, img.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    frac = float(amount) / 100.0
    out = img.copy()
    mask = rng.random(img.shape[:2])
    out[mask < frac / 2] = 0
    out[mask > 1 - frac / 2] = 255
    return out
