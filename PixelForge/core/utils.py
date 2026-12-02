"""Shared helpers: decoding/validation, colour handling, preview and export.

Convention used everywhere in PixelForge: an image is a NumPy ``uint8`` array
in OpenCV's BGR order (H x W x 3) or single-channel (H x W). Conversion to RGB
only happens at the display boundary (``to_display_rgb``).

Nothing in ``core/`` imports Streamlit, so every function can be unit-tested.
"""
from __future__ import annotations

import base64
import io

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG", "PNG"}
MAX_PIXELS = 60_000_000          # reject anything bigger than 60 megapixels
PREVIEW_WIDTH = 860              # live preview is processed at this width

Image.MAX_IMAGE_PIXELS = MAX_PIXELS * 2   # Pillow's own decompression-bomb guard


# --------------------------------------------------------------------------- #
# Decoding / validation
# --------------------------------------------------------------------------- #
def decode_image(data: bytes) -> np.ndarray:
    """Decode uploaded bytes into a BGR uint8 array.

    Raises ``ValueError`` with a human-readable message for empty, unsupported,
    corrupted or oversized files.
    """
    if not data:
        raise ValueError("The file is empty.")
    try:
        pil = Image.open(io.BytesIO(data))
        fmt = pil.format
        if fmt not in ALLOWED_FORMATS:
            raise ValueError(f"Unsupported format ({fmt}). Use a JPG or PNG file.")
        width, height = pil.size
        if width * height > MAX_PIXELS:
            raise ValueError(
                f"Image is {width * height / 1e6:.0f} MP; the limit is {MAX_PIXELS // 1_000_000} MP."
            )
        pil.load()
        pil = ImageOps.exif_transpose(pil)          # phone photos stay upright
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("This file is not a valid, readable image.") from exc

    if pil.mode in ("RGBA", "LA", "PA") or "transparency" in pil.info:
        rgba = pil.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        pil = Image.alpha_composite(canvas, rgba)    # flatten transparency onto white
    rgb = np.array(pil.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


# --------------------------------------------------------------------------- #
# Colour handling
# --------------------------------------------------------------------------- #
def to_gray(img: np.ndarray) -> np.ndarray:
    """Return a single-channel view of ``img`` (no-op if already gray)."""
    if img.ndim == 2:
        return img
    if img.shape[2] == 1:
        return img[:, :, 0]
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def to_bgr(img: np.ndarray) -> np.ndarray:
    """Return a 3-channel BGR image (replicates gray into 3 channels)."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 1:
        return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
    return img


def to_display_rgb(img: np.ndarray) -> np.ndarray:
    """BGR/gray -> RGB, the only place BGR is swapped for display."""
    return cv2.cvtColor(to_bgr(img), cv2.COLOR_BGR2RGB)


def is_color(img: np.ndarray) -> bool:
    return img.ndim == 3 and img.shape[2] == 3


def odd(k: int, minimum: int = 1) -> int:
    """Force a kernel size to be an odd integer >= ``minimum``."""
    k = max(int(k), int(minimum))
    return k if k % 2 == 1 else k + 1


# --------------------------------------------------------------------------- #
# Preview / export
# --------------------------------------------------------------------------- #
def make_preview(img: np.ndarray, max_width: int = PREVIEW_WIDTH) -> np.ndarray:
    """Downscale to ``max_width`` (never upscales). The original is untouched."""
    h, w = img.shape[:2]
    if w <= max_width:
        return img.copy()
    scale = max_width / w
    return cv2.resize(img, (max_width, max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Could not encode the image as PNG.")
    return buf.tobytes()


FORMATS = {
    "PNG": (".png", "image/png", []),
    "JPEG": (".jpg", "image/jpeg", [cv2.IMWRITE_JPEG_QUALITY, 95]),
    "WebP": (".webp", "image/webp", [cv2.IMWRITE_WEBP_QUALITY, 95]),
}


def encode_image(img: np.ndarray, fmt: str = "PNG") -> tuple[bytes, str, str]:
    """Encode for download. Returns ``(bytes, file_extension, mime_type)``."""
    extension, mime, flags = FORMATS[fmt]
    ok, buf = cv2.imencode(extension, to_bgr(img) if fmt != "PNG" else img, flags)
    if not ok:
        raise ValueError(f"Could not encode the image as {fmt}.")
    return buf.tobytes(), extension, mime


def to_data_uri(img: np.ndarray, quality: int = 90) -> str:
    """JPEG data-URI used to embed thumbnails in HTML."""
    ok, buf = cv2.imencode(".jpg", to_bgr(img), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Could not encode the image for display.")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def image_info(img: np.ndarray, name: str = "") -> dict:
    h, w = img.shape[:2]
    channels = 1 if img.ndim == 2 else img.shape[2]
    return {
        "name": name or "untitled",
        "width": w,
        "height": h,
        "megapixels": round(w * h / 1e6, 2),
        "channels": channels,
        "dtype": str(img.dtype),
    }


# --------------------------------------------------------------------------- #
# Built-in demo image (so the app is usable offline with zero assets)
# --------------------------------------------------------------------------- #
def demo_image(width: int = 720, height: int = 480, seed: int = 7) -> np.ndarray:
    """Procedurally generated test scene: gradients, hard edges, text, noise."""
    rng = np.random.default_rng(seed)
    top = np.array([70, 25, 20], np.float32)
    bottom = np.array([210, 150, 70], np.float32)
    t = np.linspace(0, 1, height, dtype=np.float32)[:, None, None]
    img = np.repeat(top * (1 - t) + bottom * t, width, axis=1).astype(np.uint8)

    sun = (int(width * 0.74), int(height * 0.30))
    cv2.circle(img, sun, 62, (60, 170, 255), -1, cv2.LINE_AA)
    cv2.circle(img, sun, 62, (130, 215, 255), 3, cv2.LINE_AA)

    far = np.array([[0, .68], [.18, .46], [.34, .62], [.52, .40], [.74, .64], [1, .50], [1, 1], [0, 1]])
    near = np.array([[0, .86], [.22, .66], [.45, .82], [.70, .70], [1, .84], [1, 1], [0, 1]])
    for poly, colour in ((far, (95, 70, 80)), (near, (55, 42, 48))):
        pts = (poly * [width, height]).astype(np.int32)
        cv2.fillPoly(img, [pts], colour, cv2.LINE_AA)

    for x, bh in ((40, 110), (120, 160), (210, 90), (300, 140)):
        cv2.rectangle(img, (x, height - bh), (x + 60, height), (30, 30, 34), -1)
        for wy in range(height - bh + 12, height - 10, 24):
            for wx in (x + 10, x + 34):
                cv2.rectangle(img, (wx, wy), (wx + 14, wy + 10), (80, 220, 255), -1)

    cv2.rectangle(img, (430, 330), (640, 440), (235, 235, 235), 3)
    cv2.ellipse(img, (535, 385), (70, 36), 0, 0, 360, (80, 200, 120), -1, cv2.LINE_AA)
    cv2.putText(img, "PIXELFORGE", (60, 70), cv2.FONT_HERSHEY_DUPLEX, 1.6, (245, 245, 245), 3, cv2.LINE_AA)
    cv2.putText(img, "computer vision lab", (64, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 220, 255), 1, cv2.LINE_AA)

    noisy = img.astype(np.float32) + rng.normal(0, 7, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)
