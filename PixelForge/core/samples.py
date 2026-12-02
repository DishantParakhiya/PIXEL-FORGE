"""Built-in sample images, drawn in code rather than shipped as files.

Every sample is generated from NumPy and OpenCV primitives, so the repository
stays text-only, the app works with no assets and no network, and each image
is designed to make one family of algorithms obviously succeed or fail.
"""
from __future__ import annotations

import re

import cv2
import numpy as np

from .utils import demo_image


def _grain(img: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def studio_scene() -> np.ndarray:
    """The original demo: gradients, hard edges, text and light noise."""
    return demo_image()


def coins(width: int = 720, height: int = 480, seed: int = 11) -> np.ndarray:
    """Discs on felt, several of them touching.

    Touching objects are the point: plain contour finding merges them into one
    blob, and watershed is what pulls them apart again.
    """
    rng = np.random.default_rng(seed)
    img = np.full((height, width, 3), 54, np.uint8)
    img = _grain(img, 9, seed)
    placed: list[tuple[int, int, int]] = []
    targets = [(150, 150, 54), (232, 176, 48), (300, 128, 44), (430, 200, 58),
               (500, 150, 40), (560, 300, 62), (180, 330, 50), (268, 372, 42),
               (390, 330, 46), (640, 220, 38), (120, 230, 34), (610, 400, 44)]
    for cx, cy, r in targets:
        tone = int(rng.integers(150, 215))
        cv2.circle(img, (cx, cy), r, (tone - 35, tone - 18, tone), -1, cv2.LINE_AA)
        cv2.circle(img, (cx - r // 4, cy - r // 4), int(r * 0.62),
                   (tone - 10, tone + 6, min(255, tone + 24)), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r, (70, 85, 110), 2, cv2.LINE_AA)
        placed.append((cx, cy, r))
    return _grain(img, 4, seed + 1)


def document(width: int = 720, height: int = 500, seed: int = 3) -> np.ndarray:
    """A printed page under a lamp, with one corner in shadow.

    A single global threshold cannot win here: whatever level separates ink
    from paper in the lit corner swallows the page in the shadowed one.
    """
    img = np.full((height, width, 3), 246, np.uint8)
    rng = np.random.default_rng(seed)
    cv2.putText(img, "PIXELFORGE", (56, 74), cv2.FONT_HERSHEY_DUPLEX, 1.3, (38, 38, 42), 2, cv2.LINE_AA)
    cv2.line(img, (56, 92), (width - 56, 92), (70, 70, 74), 2)
    y = 128
    while y < height - 50:
        x = 56
        limit = width - 56 - int(rng.integers(0, 150))
        while x < limit:
            word = int(rng.integers(22, 72))
            cv2.rectangle(img, (x, y), (min(x + word, limit), y + 9), (46, 46, 52), -1)
            x += word + 11
        y += 26
    # smooth illumination falloff towards the bottom-right, plus a soft shadow edge
    yy = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    xx = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    light = 1.0 - 0.55 * np.clip((xx * 0.7 + yy * 0.8 - 0.35), 0, 1) ** 1.4
    light -= 0.22 * np.clip((xx - 0.62) * 3.0, 0, 1) * np.clip((yy - 0.45) * 3.0, 0, 1)
    shaded = img.astype(np.float32) * np.clip(light, 0.12, 1.0)[..., None]
    return _grain(np.clip(shaded, 0, 255).astype(np.uint8), 3, seed)


def night_street(width: int = 720, height: int = 480, seed: int = 21) -> np.ndarray:
    """Underexposed and grainy: the case for CLAHE, gamma and denoising."""
    rng = np.random.default_rng(seed)
    sky = np.linspace(26, 4, height, dtype=np.float32)[:, None]
    img = np.dstack([np.repeat(sky + 10, width, 1), np.repeat(sky + 4, width, 1),
                     np.repeat(sky, width, 1)]).astype(np.uint8)
    for x, bh, tone in ((30, 230, 16), (140, 310, 12), (250, 190, 20), (330, 270, 14),
                        (460, 350, 10), (570, 210, 18), (650, 290, 13)):
        cv2.rectangle(img, (x, height - bh), (x + 92, height), (tone, tone, tone + 4), -1)
        for wy in range(height - bh + 18, height - 24, 34):
            for wx in (x + 16, x + 46, x + 72):
                if rng.random() < 0.45:
                    glow = int(rng.integers(55, 120))
                    cv2.rectangle(img, (wx, wy), (wx + 16, wy + 18), (glow // 3, glow, glow), -1)
    cv2.circle(img, (596, 108), 30, (46, 52, 60), -1, cv2.LINE_AA)
    cv2.rectangle(img, (0, height - 70), (width, height), (14, 14, 17), -1)
    for lx in range(24, width, 110):
        cv2.rectangle(img, (lx, height - 40), (lx + 54, height - 34), (70, 74, 80), -1)
    return _grain(img, 11, seed)


def colour_shapes(width: int = 720, height: int = 480, seed: int = 5) -> np.ndarray:
    """Saturated shapes on neutral paper: for colour masking and k-means."""
    img = np.full((height, width, 3), 228, np.uint8)
    cv2.rectangle(img, (60, 70), (210, 220), (58, 58, 214), -1, cv2.LINE_AA)
    cv2.circle(img, (330, 148), 82, (72, 170, 60), -1, cv2.LINE_AA)
    cv2.drawContours(img, [np.array([[500, 70], [600, 228], [400, 228]])], 0, (218, 140, 48), -1, cv2.LINE_AA)
    cv2.ellipse(img, (160, 360), (96, 58), 18, 0, 360, (44, 190, 226), -1, cv2.LINE_AA)
    cv2.drawContours(img, [np.array([[340, 290], [430, 330], [410, 430], [290, 430], [262, 332]])],
                     0, (176, 70, 170), -1, cv2.LINE_AA)
    cv2.rectangle(img, (490, 300), (660, 420), (60, 210, 240), -1, cv2.LINE_AA)
    cv2.circle(img, (575, 360), 38, (228, 228, 228), -1, cv2.LINE_AA)
    return _grain(img, 3, seed)


def interference(width: int = 720, height: int = 480, seed: int = 17) -> np.ndarray:
    """A clean scene ruined by a repeating diagonal ripple.

    Periodic noise is a tight pair of bright dots in the Fourier plane. No
    blur removes it without destroying the picture, but a band-stop ring that
    crosses those dots removes it almost perfectly.
    """
    base = cv2.resize(demo_image(), (width, height), interpolation=cv2.INTER_AREA)
    y = np.arange(height, dtype=np.float32)[:, None]
    x = np.arange(width, dtype=np.float32)[None, :]
    ripple = 34.0 * np.sin(2 * np.pi * (x * 0.118 + y * 0.052))
    return np.clip(base.astype(np.float32) + ripple[..., None], 0, 255).astype(np.uint8)


def xray_hand(width: int = 640, height: int = 480, seed: int = 29) -> np.ndarray:
    """Low-contrast medical-style plate: the classic histogram-equalization case."""
    img = np.full((height, width), 36, np.float32)
    cv2.ellipse(img, (320, 330), (130, 150), 0, 0, 360, 96, -1, cv2.LINE_AA)
    for angle, length in ((-74, 190), (-52, 215), (-30, 222), (-8, 205), (26, 150)):
        rad = np.deg2rad(angle)
        tip = (int(320 + length * np.sin(rad)), int(300 - length * np.cos(rad)))
        cv2.line(img, (320, 316), tip, 108, 26, cv2.LINE_AA)
        cv2.circle(img, tip, 13, 116, -1, cv2.LINE_AA)
    cv2.rectangle(img, (268, 420), (372, height), 92, -1)
    img = cv2.GaussianBlur(img, (9, 9), 0)
    out = np.clip(img, 0, 255).astype(np.uint8)
    return _grain(cv2.cvtColor(out, cv2.COLOR_GRAY2BGR), 4, seed)


SAMPLES: dict[str, dict] = {
    "Studio scene": {
        "fn": studio_scene,
        "hint": "Gradients, hard edges and text. A good all-rounder.",
        "try": "Canny, Sobel, K-Means",
    },
    "Coins": {
        "fn": coins,
        "hint": "Discs on felt, several of them touching.",
        "try": "Hough Circles, Watershed, Contours",
    },
    "Lit document": {
        "fn": document,
        "hint": "A printed page with one corner in shadow.",
        "try": "Adaptive Threshold, Otsu, Morphology",
    },
    "Night street": {
        "fn": night_street,
        "hint": "Underexposed and grainy.",
        "try": "CLAHE, Gamma, Non-local Means",
    },
    "Colour shapes": {
        "fn": colour_shapes,
        "hint": "Saturated shapes on neutral paper.",
        "try": "Colour Mask, K-Means, Contours",
    },
    "Interference": {
        "fn": interference,
        "hint": "A repeating diagonal ripple over a photo.",
        "try": "Fourier band-stop",
    },
    "X-ray plate": {
        "fn": xray_hand,
        "hint": "Low contrast, everything crushed into the dark end.",
        "try": "Histogram Equalization, CLAHE",
    },
}

SAMPLE_NAMES = list(SAMPLES)


def load(name: str) -> np.ndarray:
    return SAMPLES[name]["fn"]()


def key(name: str) -> str:
    """Stable identifier for widget keys and file names."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def filename(name: str) -> str:
    return key(name) + ".png"
