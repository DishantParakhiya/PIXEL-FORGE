"""Module 3 - image enhancement."""
from __future__ import annotations

import cv2
import numpy as np

from .utils import to_bgr


def brightness_contrast(img: np.ndarray, brightness: int = 0, contrast: float = 1.0) -> np.ndarray:
    """g(x) = alpha * f(x) + beta, saturated to [0, 255]."""
    return cv2.convertScaleAbs(img, alpha=float(contrast), beta=float(brightness))


def equalize(img: np.ndarray) -> np.ndarray:
    """Histogram equalization. Colour images are equalized on luminance only."""
    if img.ndim == 2:
        return cv2.equalizeHist(img)
    ycrcb = cv2.cvtColor(to_bgr(img), cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def clahe(img: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalization (on L of LAB for colour)."""
    op = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile), int(tile)))
    if img.ndim == 2:
        return op.apply(img)
    lab = cv2.cvtColor(to_bgr(img), cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = op.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def gamma(img: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Power-law transform s = 255 * (r/255) ** (1/gamma) via a lookup table."""
    g = max(float(gamma), 1e-3)
    lut = (np.arange(256) / 255.0) ** (1.0 / g) * 255.0
    return cv2.LUT(img, np.clip(lut, 0, 255).astype(np.uint8))
