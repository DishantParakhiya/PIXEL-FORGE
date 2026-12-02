"""Module 2 - basic geometric and colour-space operations."""
from __future__ import annotations

import cv2
import numpy as np

from .utils import to_bgr, to_gray

_INTERP = {
    "Nearest": cv2.INTER_NEAREST,
    "Linear": cv2.INTER_LINEAR,
    "Cubic": cv2.INTER_CUBIC,
    "Area": cv2.INTER_AREA,
}

_SPACES = {
    "HSV": (cv2.COLOR_BGR2HSV, ("H", "S", "V")),
    "LAB": (cv2.COLOR_BGR2LAB, ("L", "a", "b")),
    "YCrCb": (cv2.COLOR_BGR2YCrCb, ("Y", "Cr", "Cb")),
    "RGB": (cv2.COLOR_BGR2RGB, ("R", "G", "B")),
}


def grayscale(img: np.ndarray) -> np.ndarray:
    return to_gray(img)


def resize(img: np.ndarray, width: int = 640, keep_aspect: bool = True,
           height: int = 480, interpolation: str = "Auto") -> np.ndarray:
    h, w = img.shape[:2]
    width = max(1, int(width))
    height = max(1, round(h * width / w)) if keep_aspect else max(1, int(height))
    if interpolation == "Auto":
        flag = cv2.INTER_AREA if width * height < w * h else cv2.INTER_CUBIC
    else:
        flag = _INTERP[interpolation]
    return cv2.resize(img, (width, height), interpolation=flag)


def rotate(img: np.ndarray, angle: str = "90") -> np.ndarray:
    code = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    return cv2.rotate(img, code[int(angle)])


def rotate_free(img: np.ndarray, angle: float = 15.0, scale: float = 1.0,
                expand: bool = True) -> np.ndarray:
    """Affine rotation about the centre, optionally growing the canvas to fit.

    Unlike the 90-degree case this interpolates, so repeated use softens the
    image. Corners that rotate in from outside are filled with white.
    """
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), max(float(scale), 0.05))
    out_w, out_h = w, h
    if expand:
        cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
        out_w, out_h = int(h * sin + w * cos), int(h * cos + w * sin)
        matrix[0, 2] += out_w / 2 - w / 2
        matrix[1, 2] += out_h / 2 - h / 2
    border = 255 if img.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(img, matrix, (max(1, out_w), max(1, out_h)),
                          flags=cv2.INTER_CUBIC, borderValue=border)


def flip(img: np.ndarray, mode: str = "Horizontal") -> np.ndarray:
    return cv2.flip(img, {"Horizontal": 1, "Vertical": 0, "Both": -1}[mode])


def crop(img: np.ndarray, x: int = 10, y: int = 10, w: int = 80, h: int = 80) -> np.ndarray:
    """Crop using percentages of the image size (always yields a non-empty crop)."""
    H, W = img.shape[:2]
    x0 = min(int(W * x / 100), W - 1)
    y0 = min(int(H * y / 100), H - 1)
    x1 = min(W, x0 + max(1, int(W * w / 100)))
    y1 = min(H, y0 + max(1, int(H * h / 100)))
    return img[y0:y1, x0:x1].copy()


def color_space(img: np.ndarray, space: str = "HSV") -> np.ndarray:
    """Show the three channels of a colour space side by side (as gray tiles)."""
    code, names = _SPACES[space]
    converted = cv2.cvtColor(to_bgr(img), code)
    tiles = []
    for i, name in enumerate(names):
        tile = cv2.cvtColor(np.ascontiguousarray(converted[:, :, i]), cv2.COLOR_GRAY2BGR)
        cv2.putText(tile, f"{space}:{name}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    return np.hstack(tiles)
