"""Module 7 - morphological operations (with a built-in binarization step)."""
from __future__ import annotations

import cv2
import numpy as np

from .utils import odd, to_gray

_SHAPES = {"Rectangle": cv2.MORPH_RECT, "Ellipse": cv2.MORPH_ELLIPSE, "Cross": cv2.MORPH_CROSS}
_OPS = {
    "Erosion": cv2.MORPH_ERODE,
    "Dilation": cv2.MORPH_DILATE,
    "Opening": cv2.MORPH_OPEN,
    "Closing": cv2.MORPH_CLOSE,
    "Gradient": cv2.MORPH_GRADIENT,
    "Top-hat": cv2.MORPH_TOPHAT,
    "Black-hat": cv2.MORPH_BLACKHAT,
}


def morph(img: np.ndarray, operation: str = "Opening", ksize: int = 3, shape: str = "Rectangle",
          iterations: int = 1, binarize: str = "Otsu", thresh: int = 127, invert: bool = False):
    """Binarize (Otsu / fixed / none) then apply a morphological operation.

    The built-in binarization gives the two-stage "threshold -> morphology"
    demo without needing the full chain. White pixels are the foreground.
    """
    gray = to_gray(img)
    note = ""
    if binarize == "Otsu":
        kind = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        t, base = cv2.threshold(gray, 0, 255, kind + cv2.THRESH_OTSU)
        note = f"Otsu T = {t:.0f}"
    elif binarize == "Fixed":
        kind = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        _, base = cv2.threshold(gray, float(thresh), 255, kind)
        note = f"T = {int(thresh)}"
    else:
        base = 255 - gray if invert else gray
    k = odd(ksize)
    kernel = cv2.getStructuringElement(_SHAPES[shape], (k, k))
    out = cv2.morphologyEx(base, _OPS[operation], kernel, iterations=max(1, int(iterations)))
    return out, note
