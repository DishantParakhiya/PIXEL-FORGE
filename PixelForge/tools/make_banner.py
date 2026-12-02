"""Render the README banner using PixelForge's own operations.

The repository ships no photographs: the banner is drawn from the procedural
samples and the real algorithms, so it is reproducible and always shows what
the current code actually does.

    python tools/make_banner.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import samples, utils                                    # noqa: E402
from core.registry import OPS, apply_op                            # noqa: E402

# The studio-lightbox palette from ui/theme.py, in BGR.
PAPER = (238, 243, 246)       # #f6f3ee  the page
INK = (15, 21, 23)            # #17150f  type, and the film mount
MUTED = (86, 100, 108)        # #6c6456
ACCENT = (42, 80, 226)        # #e2502a
ACCENT_D = (31, 67, 184)      # #b8431f
SPROCKET = (212, 226, 233)    # #e9e2d4
ON_MOUNT = (231, 241, 246)    # #f6f1e7
ON_MOUNT_AMBER = (74, 176, 240)   # #f0b04a

WIDTH, HEIGHT = 1280, 560
PANEL_W, PANEL_H, GAP = 210, 140, 20          # 3:2, the aspect every sample is drawn at


def _spectrum(name: str) -> np.ndarray:
    """The magnitude spectrum reads as 'Fourier' at a glance; a cleaned photo does not."""
    from core import frequency
    return frequency.log_magnitude(frequency.forward(utils.to_gray(samples.load(name))))


PANELS = [
    ("Original", lambda: samples.load("Studio scene")),
    ("Canny edges", lambda: apply_op(OPS["Canny"], samples.load("Studio scene"),
                                     {"low": 40, "high": 120})[0]),
    ("Cartoon", lambda: apply_op(OPS["Cartoon"], samples.load("Colour shapes"),
                                 {"levels": 6, "edge_block": 9})[0]),
    ("Fourier spectrum", lambda: _spectrum("Interference")),
    ("Contours", lambda: apply_op(OPS["Contours"], samples.load("Coins"),
                                  {"method": "Otsu", "min_area": 0.3,
                                   "draw": "Bounding boxes", "label": False})[0]),
]


def _mix(fade: float) -> tuple[int, int, int]:
    """Ink laid over paper at ``fade`` strength."""
    return tuple(int(p * (1 - fade) + i * fade) for p, i in zip(PAPER, INK))


def _mark(canvas: np.ndarray, x: int, y: int, cell: int = 13, gap: int = 4) -> None:
    """The nine-square logo, with the centre square in the accent."""
    fades = [1.0, 0.55, 1.0, 0.3, 1.0, 0.72, 1.0, 0.42, 1.0]
    for i, fade in enumerate(fades):
        cx, cy = x + (i % 3) * (cell + gap), y + (i // 3) * (cell + gap)
        colour = ACCENT if i == 4 else _mix(fade)
        cv2.rectangle(canvas, (cx, cy), (cx + cell, cy + cell), colour, -1)


def _shadow(canvas: np.ndarray, box: tuple[int, int, int, int], depth: int = 22) -> np.ndarray:
    """A soft drop shadow under ``box``, so the strip sits on the page rather than in it."""
    x0, y0, x1, y1 = box
    mask = np.zeros(canvas.shape[:2], np.float32)
    cv2.rectangle(mask, (x0 + 6, y0 + depth // 2), (x1 - 6, y1 + depth // 2), 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), depth)[..., None] * 0.28
    return (canvas.astype(np.float32) * (1 - mask) + np.array(INK, np.float32) * mask).astype(np.uint8)


def build() -> np.ndarray:
    canvas = np.full((HEIGHT, WIDTH, 3), PAPER, np.uint8)

    cv2.line(canvas, (66, 52), (96, 52), ACCENT, 2, cv2.LINE_AA)
    cv2.putText(canvas, "CLASSICAL COMPUTER VISION  -  NO NEURAL NETWORKS", (108, 57),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, ACCENT_D, 1, cv2.LINE_AA)
    _mark(canvas, 64, 88)
    cv2.putText(canvas, "PixelForge", (140, 134), cv2.FONT_HERSHEY_TRIPLEX, 2.1, INK, 3, cv2.LINE_AA)
    cv2.putText(canvas, f"Develop images like film:  {len(OPS)} algorithms, six modes, every result scored.",
                (66, 186), cv2.FONT_HERSHEY_SIMPLEX, 0.72, MUTED, 1, cv2.LINE_AA)

    total = len(PANELS) * PANEL_W + (len(PANELS) - 1) * GAP
    left = (WIDTH - total) // 2
    top = 262
    label_band = 46
    strip = (left - 18, top - 32, left + total + 18, top + PANEL_H + label_band + 30)

    canvas = _shadow(canvas, strip)
    x0, y0, x1, y1 = strip
    cv2.rectangle(canvas, (x0, y0), (x1, y1), INK, -1)
    for sprocket in range(x0 + 10, x1 - 12, 22):              # perforations along both edges
        cv2.rectangle(canvas, (sprocket, y0 + 9), (sprocket + 10, y0 + 17), SPROCKET, -1)
        cv2.rectangle(canvas, (sprocket, y1 - 17), (sprocket + 10, y1 - 9), SPROCKET, -1)

    for i, (label, render) in enumerate(PANELS):
        tile = cv2.resize(utils.to_bgr(render()), (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)
        x = left + i * (PANEL_W + GAP)
        canvas[top:top + PANEL_H, x:x + PANEL_W] = tile
        baseline = top + PANEL_H + 26
        cv2.putText(canvas, f"{i + 1:02d}A", (x, baseline), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, ON_MOUNT_AMBER, 1, cv2.LINE_AA)
        cv2.putText(canvas, label, (x + 40, baseline), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, ON_MOUNT, 1, cv2.LINE_AA)

    cv2.line(canvas, (66, HEIGHT - 58), (WIDTH - 66, HEIGHT - 58), _mix(0.12), 1)
    cv2.putText(canvas, "Lab  /  Forge Chain  /  Arena  /  Fourier  /  From Scratch  /  Codex",
                (66, HEIGHT - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, MUTED, 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    target = Path(__file__).resolve().parents[1] / "docs" / "banner.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), build())
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
