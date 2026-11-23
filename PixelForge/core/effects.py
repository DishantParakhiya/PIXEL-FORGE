"""Module 9 - classical (non-AI) artistic effects."""
from __future__ import annotations

import cv2
import numpy as np

from .utils import odd, to_bgr, to_gray

_SEPIA = np.array([[0.272, 0.534, 0.131],
                   [0.349, 0.686, 0.168],
                   [0.393, 0.769, 0.189]], dtype=np.float32)   # rows/cols in BGR order


def pencil_sketch(img: np.ndarray, blur: int = 21, tinted: bool = False) -> np.ndarray:
    """Gray -> invert -> Gaussian blur -> colour-dodge blend."""
    bgr = to_bgr(img)
    gray = to_gray(bgr)
    blurred = cv2.GaussianBlur(255 - gray, (odd(blur), odd(blur)), 0)
    divisor = np.clip(255 - blurred, 1, 255).astype(np.uint8)   # avoid divide-by-zero
    sketch = cv2.divide(gray, divisor, scale=256)
    if tinted:
        return (bgr.astype(np.float32) * (sketch[..., None] / 255.0)).astype(np.uint8)
    return sketch


def cartoon(img: np.ndarray, levels: int = 8, edge_block: int = 9) -> np.ndarray:
    """Bilateral smoothing + colour quantization + adaptive-threshold edges."""
    bgr = to_bgr(img)
    smooth = bgr
    for _ in range(2):
        smooth = cv2.bilateralFilter(smooth, 9, 75, 75)
    step = max(1, 256 // max(2, int(levels)))
    quant = (smooth.astype(np.int16) // step) * step + step // 2
    quant = np.clip(quant, 0, 255).astype(np.uint8)
    gray = cv2.medianBlur(to_gray(bgr), 7)
    edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY, odd(edge_block, 3), 9)
    return cv2.bitwise_and(quant, to_bgr(edges))


def sepia(img: np.ndarray) -> np.ndarray:
    return cv2.transform(to_bgr(img), _SEPIA)


def negative(img: np.ndarray) -> np.ndarray:
    return 255 - img


def outline(img: np.ndarray, block: int = 9) -> np.ndarray:
    """Black-and-white line drawing from an adaptive threshold."""
    gray = cv2.medianBlur(to_gray(img), 5)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY, odd(block, 3), 7)
