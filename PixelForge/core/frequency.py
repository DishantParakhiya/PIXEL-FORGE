"""Module 10 - the frequency domain.

Every image is also a sum of 2-D sine waves. This module takes the discrete
Fourier transform, lets a mask decide which of those waves survive, and
transforms back. Blurring and sharpening both become a single multiplication
once you are in this domain, which is the whole point of teaching it.

Convention: spectra are always *shifted* so that DC (zero frequency) sits at
the centre of the array, because that is how every textbook draws them.
"""
from __future__ import annotations

import cv2
import numpy as np

from .utils import to_bgr, to_gray

PROFILES = ("Ideal", "Gaussian", "Butterworth")
BANDS = ("Low-pass", "High-pass", "Band-pass", "Band-stop")


# --------------------------------------------------------------------------- #
# Transform
# --------------------------------------------------------------------------- #
def forward(gray: np.ndarray) -> np.ndarray:
    """Centred complex spectrum of a single-channel image."""
    return np.fft.fftshift(np.fft.fft2(gray.astype(np.float64)))


def inverse(spectrum: np.ndarray) -> np.ndarray:
    """Back to an 8-bit image. The imaginary part is discarded as rounding dust."""
    spatial = np.fft.ifft2(np.fft.ifftshift(spectrum)).real
    return np.clip(spatial, 0, 255).astype(np.uint8)


def log_magnitude(spectrum: np.ndarray) -> np.ndarray:
    """The picture everyone recognises: log(1 + |F|), normalised to 0-255.

    The log is essential. DC is typically millions of times larger than the
    high frequencies, so a linear scale shows one white dot and nothing else.
    """
    magnitude = np.log1p(np.abs(spectrum))
    return cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def phase_image(spectrum: np.ndarray) -> np.ndarray:
    """Phase angle mapped to 0-255. Holds the structure; magnitude holds the texture."""
    return cv2.normalize(np.angle(spectrum), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Masks
# --------------------------------------------------------------------------- #
def _radius(shape: tuple[int, int]) -> np.ndarray:
    """Distance of every cell from the centre of the (shifted) spectrum."""
    h, w = shape
    y = np.arange(h, dtype=np.float64)[:, None] - h / 2.0
    x = np.arange(w, dtype=np.float64)[None, :] - w / 2.0
    return np.sqrt(x * x + y * y)


def _lowpass(distance: np.ndarray, cutoff: float, profile: str, order: int) -> np.ndarray:
    cutoff = max(float(cutoff), 1e-6)
    if profile == "Ideal":
        return (distance <= cutoff).astype(np.float64)
    if profile == "Gaussian":
        return np.exp(-(distance ** 2) / (2.0 * cutoff ** 2))
    return 1.0 / (1.0 + (distance / cutoff) ** (2 * max(1, int(order))))


def mask(shape: tuple[int, int], band: str = "Low-pass", profile: str = "Gaussian",
         cutoff: float = 20.0, width: float = 10.0, order: int = 2) -> np.ndarray:
    """Build a 0-1 transfer function H(u, v).

    ``cutoff`` and ``width`` are percentages of the short side's half-length,
    so the same settings behave the same way on any image size.
    """
    h, w = shape
    scale = min(h, w) / 2.0
    distance = _radius(shape)
    d0 = max(cutoff, 0.1) / 100.0 * scale
    if band == "Low-pass":
        return _lowpass(distance, d0, profile, order)
    if band == "High-pass":
        return 1.0 - _lowpass(distance, d0, profile, order)
    half = max(width, 0.1) / 100.0 * scale / 2.0
    inner = _lowpass(distance, max(d0 - half, 0.5), profile, order)
    outer = _lowpass(distance, d0 + half, profile, order)
    ring = np.clip(outer - inner, 0.0, 1.0)
    return ring if band == "Band-pass" else 1.0 - ring


def mask_image(transfer: np.ndarray) -> np.ndarray:
    return np.clip(transfer * 255.0, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Filtering
# --------------------------------------------------------------------------- #
def filter_channel(gray: np.ndarray, transfer: np.ndarray) -> np.ndarray:
    return inverse(forward(gray) * transfer)


def fourier_filter(img: np.ndarray, band: str = "Low-pass", profile: str = "Gaussian",
                   cutoff: float = 20.0, width: float = 10.0, order: int = 2):
    """Filter in the frequency domain and return ``(image, note)``.

    Colour images are filtered on luminance only (Y of YCrCb). Filtering the
    three BGR channels separately shifts hues wherever the channels disagree.
    """
    gray = to_gray(img)
    transfer = mask(gray.shape, band, profile, cutoff, width, order)
    energy = float(transfer.mean() * 100)
    note = f"{profile} {band.lower()}, keeps {energy:.0f}% of the plane"
    if img.ndim == 2:
        return filter_channel(gray, transfer), note
    ycrcb = cv2.cvtColor(to_bgr(img), cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = filter_channel(ycrcb[:, :, 0], transfer)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR), note


def analyse(img: np.ndarray, band: str = "Low-pass", profile: str = "Gaussian",
            cutoff: float = 20.0, width: float = 10.0, order: int = 2) -> dict:
    """Everything the Fourier mode needs to draw in one pass."""
    gray = to_gray(img)
    spectrum = forward(gray)
    transfer = mask(gray.shape, band, profile, cutoff, width, order)
    filtered, note = fourier_filter(img, band, profile, cutoff, width, order)
    kept = float((np.abs(spectrum) ** 2 * transfer).sum() / max((np.abs(spectrum) ** 2).sum(), 1e-9))
    return {
        "spectrum": log_magnitude(spectrum),
        "phase": phase_image(spectrum),
        "mask": mask_image(transfer),
        "filtered_spectrum": log_magnitude(spectrum * transfer),
        "result": filtered,
        "energy_kept": kept * 100.0,
        "note": note,
    }


def roundtrip_error(gray: np.ndarray) -> float:
    """Max error of DFT followed by inverse DFT: proof the transform is lossless."""
    rebuilt = np.fft.ifft2(np.fft.ifftshift(forward(gray))).real
    return float(np.abs(rebuilt - gray.astype(np.float64)).max())
