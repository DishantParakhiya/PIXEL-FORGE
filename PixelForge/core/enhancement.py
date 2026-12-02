"""Module 3 - image enhancement."""
from __future__ import annotations

import cv2
import numpy as np

from .utils import odd, to_bgr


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


def unsharp_mask(img: np.ndarray, radius: int = 5, amount: float = 1.0,
                 threshold: int = 0) -> np.ndarray:
    """Sharpen by subtracting a blurred copy: the darkroom technique, in code.

    ``threshold`` protects flat areas, so film grain and sensor noise are not
    amplified along with the real detail.
    """
    k = odd(radius, 3)
    blurred = cv2.GaussianBlur(img, (k, k), 0)
    sharp = cv2.addWeighted(img, 1.0 + float(amount), blurred, -float(amount), 0)
    if int(threshold) > 0:
        weak = cv2.absdiff(img, blurred) < int(threshold)
        sharp = np.where(weak, img, sharp)
    return sharp.astype(np.uint8)


def sharpen(img: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Convolution with a centre-weighted Laplacian-style kernel."""
    s = float(strength)
    kernel = np.array([[0, -s, 0], [-s, 1 + 4 * s, -s], [0, -s, 0]], dtype=np.float32)
    return cv2.filter2D(img, -1, kernel)


def white_balance(img: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Gray-world assumption: on average, a scene is neutral.

    Each channel is scaled so its mean matches the overall mean, which pulls
    out the colour cast of tungsten bulbs or deep shade.
    """
    bgr = to_bgr(img).astype(np.float32)
    means = bgr.reshape(-1, 3).mean(axis=0)
    target = means.mean()
    gains = 1.0 + float(strength) * (target / np.maximum(means, 1e-6) - 1.0)
    return np.clip(bgr * gains, 0, 255).astype(np.uint8)


def saturation(img: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Scale the S channel in HSV; 0 is grayscale, above 1 is punchier."""
    hsv = cv2.cvtColor(to_bgr(img), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(scale), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
