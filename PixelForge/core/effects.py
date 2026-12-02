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


def vignette(img: np.ndarray, strength: float = 0.7, radius: float = 0.7) -> np.ndarray:
    """Darken towards the corners, the way a wide lens does."""
    bgr = to_bgr(img)
    h, w = bgr.shape[:2]
    y = (np.arange(h, dtype=np.float32)[:, None] - h / 2) / (h / 2)
    x = (np.arange(w, dtype=np.float32)[None, :] - w / 2) / (w / 2)
    distance = np.sqrt(x * x + y * y)
    edge = max(float(radius), 0.05)
    falloff = np.clip((distance - edge) / max(1.5 - edge, 1e-3), 0.0, 1.0)
    mask = 1.0 - float(strength) * falloff ** 1.5
    return np.clip(bgr.astype(np.float32) * mask[..., None], 0, 255).astype(np.uint8)


def pixelate(img: np.ndarray, block: int = 12) -> np.ndarray:
    """Shrink then blow back up with nearest-neighbour: visible sampling grid."""
    h, w = img.shape[:2]
    b = max(2, int(block))
    small = cv2.resize(img, (max(1, w // b), max(1, h // b)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def posterize(img: np.ndarray, levels: int = 5) -> np.ndarray:
    """Quantize each channel to a few levels, via a lookup table."""
    n = max(2, int(levels))
    step = 255.0 / (n - 1)
    lut = np.clip(np.round(np.arange(256) / step) * step, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def solarize(img: np.ndarray, threshold: int = 128) -> np.ndarray:
    """Invert only the bright half: the Sabattier darkroom accident."""
    levels = np.arange(256, dtype=np.int16)
    lut = np.where(levels < int(threshold), levels, 255 - levels).astype(np.uint8)
    return cv2.LUT(img, lut)


def emboss(img: np.ndarray, direction: str = "Top-left", depth: float = 1.0) -> np.ndarray:
    """Directional derivative plus a mid-gray offset: a stamped-metal look."""
    base = {
        "Top-left": [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]],
        "Top-right": [[0, -1, -2], [1, 1, -1], [2, 1, 0]],
        "Bottom-left": [[0, 1, 2], [-1, 1, 1], [-2, -1, 0]],
        "Bottom-right": [[2, 1, 0], [1, 1, -1], [0, -1, -2]],
    }[direction]
    kernel = np.array(base, dtype=np.float32) * float(depth)
    kernel[1, 1] = 1.0
    return cv2.filter2D(to_gray(img), -1, kernel, delta=128)


def oil_paint(img: np.ndarray, radius: int = 4, levels: int = 12) -> np.ndarray:
    """Replace each pixel with the mean colour of its most common intensity bucket.

    The textbook version loops over every pixel. This one loops over the
    *buckets* instead and lets box filters do the counting, so the whole
    image is handled in a dozen vectorised passes.
    """
    bgr = to_bgr(img).astype(np.float32)
    gray = to_gray(img)
    n = max(2, int(levels))
    k = max(3, 2 * int(radius) + 1)
    bucket = np.minimum((gray.astype(np.int32) * n) // 256, n - 1)
    best_count = np.zeros(gray.shape, np.float32)
    out = bgr.copy()
    for level in range(n):
        member = (bucket == level).astype(np.float32)
        count = cv2.boxFilter(member, -1, (k, k), normalize=False)
        totals = cv2.boxFilter(bgr * member[..., None], -1, (k, k), normalize=False)
        wins = count > best_count
        out[wins] = (totals / np.maximum(count, 1.0)[..., None])[wins]
        best_count = np.where(wins, count, best_count)
    return np.clip(out, 0, 255).astype(np.uint8)


def halftone(img: np.ndarray, dot: int = 6, invert: bool = False) -> np.ndarray:
    """Newsprint simulation: one ink dot per cell, sized by that cell's darkness."""
    gray = to_gray(img)
    h, w = gray.shape
    step = max(3, int(dot))
    cells = cv2.resize(gray, (max(1, w // step), max(1, h // step)), interpolation=cv2.INTER_AREA)
    ink, paper = (255, 0) if invert else (0, 255)
    canvas = np.full((h, w), paper, np.uint8)
    radius = cells.astype(np.float32) / 255.0
    if not invert:
        radius = 1.0 - radius
    radius = radius * (step / 2.0) * 1.35
    for j in range(cells.shape[0]):
        for i in range(cells.shape[1]):
            r = int(round(radius[j, i]))
            if r > 0:
                cv2.circle(canvas, (i * step + step // 2, j * step + step // 2), r,
                           ink, -1, cv2.LINE_AA)
    return canvas


def stylize(img: np.ndarray, sigma_s: float = 60.0, sigma_r: float = 0.45) -> np.ndarray:
    """Edge-preserving abstraction from OpenCV's non-photorealistic rendering."""
    return cv2.stylization(to_bgr(img), sigma_s=float(sigma_s), sigma_r=float(sigma_r))


def detail_enhance(img: np.ndarray, sigma_s: float = 10.0, sigma_r: float = 0.15) -> np.ndarray:
    """Boost local texture without the halos an unsharp mask would leave."""
    return cv2.detailEnhance(to_bgr(img), sigma_s=float(sigma_s), sigma_r=float(sigma_r))
