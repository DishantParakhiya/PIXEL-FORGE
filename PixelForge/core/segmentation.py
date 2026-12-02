"""Module 6 - thresholding and segmentation."""
from __future__ import annotations

import cv2
import numpy as np

from .utils import odd, to_bgr, to_gray

_MODES = {
    "Binary": cv2.THRESH_BINARY,
    "Binary inverse": cv2.THRESH_BINARY_INV,
    "Truncate": cv2.THRESH_TRUNC,
    "To zero": cv2.THRESH_TOZERO,
}


def threshold(img: np.ndarray, thresh: int = 127, mode: str = "Binary"):
    """Global thresholding. Returns ``(image, note)``; the note reports auto T."""
    gray = to_gray(img)
    if mode == "Otsu (auto)":
        t, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return out, f"Otsu T = {t:.0f}"
    if mode == "Triangle (auto)":
        t, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
        return out, f"Triangle T = {t:.0f}"
    t, out = cv2.threshold(gray, float(thresh), 255, _MODES[mode])
    return out, f"T = {int(t)}"


def adaptive_threshold(img: np.ndarray, method: str = "Gaussian", block: int = 11,
                       c: int = 2, invert: bool = False) -> np.ndarray:
    """Threshold each pixel against its local neighbourhood (mean or Gaussian)."""
    gray = to_gray(img)
    flag = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if method == "Gaussian" else cv2.ADAPTIVE_THRESH_MEAN_C
    kind = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    return cv2.adaptiveThreshold(gray, 255, flag, kind, odd(block, 3), int(c))


HUES = {"Red": 0, "Orange": 15, "Yellow": 27, "Green": 60, "Cyan": 90, "Blue": 115, "Purple": 140, "Magenta": 165}
MASK_VIEWS = ("Keep colour", "Mask only", "Gray background")


def color_mask(img: np.ndarray, hue: str = "Blue", tolerance: int = 20, min_sat: int = 60,
               min_val: int = 40, view: str = "Keep colour"):
    """Select a colour range in HSV, the way a chroma key does.

    Hue is separated from brightness in HSV, so one range survives shadow and
    highlight on the same object. OpenCV packs hue into 0-179, and red
    straddles the wrap-around, which is why the range is built in two halves.
    """
    bgr = to_bgr(img)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    centre, tol = HUES[hue], int(tolerance)
    lo_sv = np.array([0, int(min_sat), int(min_val)], np.uint8)
    hi_sv = np.array([0, 255, 255], np.uint8)
    low, high = centre - tol, centre + tol
    spans = [(max(low, 0), min(high, 179))]
    if low < 0:
        spans.append((180 + low, 179))
    if high > 179:
        spans.append((0, high - 180))
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for start, end in spans:
        lo_sv[0], hi_sv[0] = start, end
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lo_sv, hi_sv))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    coverage = float(mask.mean() / 255 * 100)
    note = f"{hue} covers {coverage:.1f}% of the frame"
    if view == "Mask only":
        return mask, note
    if view == "Gray background":
        gray = cv2.cvtColor(to_gray(bgr), cv2.COLOR_GRAY2BGR)
        return np.where(mask[..., None] > 0, bgr, gray), note
    return cv2.bitwise_and(bgr, bgr, mask=mask), note


GRABCUT_WIDTH = 360          # the graph cut is solved at this width, then upscaled


def remove_background(img: np.ndarray, margin: int = 8, iterations: int = 3, soften: bool = True):
    """GrabCut from a rectangle inset from the border.

    The rectangle is a hint, not an answer: GrabCut fits a colour model to
    what is inside and outside it, then refines the boundary with a graph cut.

    The cut is solved on a copy no wider than ``GRABCUT_WIDTH`` and the mask
    is scaled back up. Solving it at full size costs tens of seconds and
    moves the boundary by a pixel or two, which is not a trade worth making
    for a slider you are dragging.
    """
    bgr = to_bgr(img)
    h, w = bgr.shape[:2]
    scale = min(1.0, GRABCUT_WIDTH / max(w, 1))
    small = bgr if scale >= 1.0 else cv2.resize(bgr, (max(16, round(w * scale)), max(16, round(h * scale))),
                                                interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    inset_x = min(max(1, int(sw * int(margin) / 100)), (sw - 2) // 2)
    inset_y = min(max(1, int(sh * int(margin) / 100)), (sh - 2) // 2)
    rect = (inset_x, inset_y, sw - 2 * inset_x, sh - 2 * inset_y)
    mask = np.zeros((sh, sw), np.uint8)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(small, mask, rect, bg_model, fg_model, max(1, int(iterations)), cv2.GC_INIT_WITH_RECT)
    keep = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    keep = cv2.resize(keep, (w, h), interpolation=cv2.INTER_LINEAR)
    if soften:
        keep = cv2.GaussianBlur(keep, (9, 9), 0)
    alpha = (keep.astype(np.float32) / 255.0)[..., None]
    out = bgr.astype(np.float32) * alpha + 255.0 * (1 - alpha)
    return out.astype(np.uint8), f"kept {alpha.mean() * 100:.0f}% as foreground"


def kmeans_segment(img: np.ndarray, k: int = 4):
    """Colour segmentation: cluster pixels into k colours (fit on a sample)."""
    bgr = to_bgr(img)
    h, w = bgr.shape[:2]
    pix = bgr.reshape(-1, 3).astype(np.float32)
    n = len(pix)
    k = int(max(2, min(k, 16, n)))
    rng = np.random.default_rng(42)
    sample = pix if n <= 120_000 else pix[rng.choice(n, 120_000, replace=False)]
    cv2.setRNGSeed(42)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, _, centers = cv2.kmeans(sample, k, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    labels = np.empty(n, np.int32)
    for s in range(0, n, 200_000):                       # assign in chunks: low memory
        chunk = pix[s:s + 200_000]
        dist = ((chunk[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels[s:s + 200_000] = dist.argmin(axis=1)
    out = np.clip(centers, 0, 255).astype(np.uint8)[labels].reshape(h, w, 3)
    return out, f"{k} clusters"
