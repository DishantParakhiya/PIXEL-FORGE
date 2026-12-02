"""Shootouts: rival algorithms on the same image, measured.

Each shootout declares its own controls with the registry's parameter
helpers, so any interface can draw them without knowing what they mean, and
returns plain numbers next to every picture so the result can be charted.
"""
from __future__ import annotations

import time

import numpy as np

from . import metrics, utils
from .registry import B, F, I, OPS, S, apply_op
from .share import coerce


def _run(name: str, img: np.ndarray, params: dict):
    start = time.perf_counter()
    out, note = apply_op(OPS[name], img, params)
    return out, note, (time.perf_counter() - start) * 1000


def _item(label, image, sub, value=None, value_label=""):
    return {"label": label, "image": image, "sub": sub, "value": value, "value_label": value_label}


def _filters(src, p):
    noisy = (apply_op(OPS["Add Noise"], src, {"kind": p["noise"], "amount": p["amount"]})[0]
             if p["inject"] else src)
    k = p["k"]
    runs = [("Gaussian", "Gaussian Blur", {"ksize": k, "sigma": 0.0}),
            ("Median", "Median Blur", {"ksize": k}),
            ("Bilateral", "Bilateral Filter", {"d": k, "sigma_color": 75, "sigma_space": 75}),
            ("Average", "Average Blur", {"ksize": k}),
            ("Non-local means", "Non-local Means", {"strength": 10.0, "template": 7, "search": 21})]
    items = [_item("Noisy input" if p["inject"] else "Clean source", noisy,
                   f"{p['noise']} {p['amount']:g}" if p["inject"] else "no noise added")]
    scores = []
    for label, name, params in runs:
        out, _, ms = _run(name, noisy, params)
        psnr = metrics.psnr(src, out)
        shown = 99.0 if np.isinf(psnr) else psnr
        scores.append(shown)
        items.append(_item(label, out, f"{ms:.0f} ms  ·  SSIM {metrics.ssim(src, out):.3f}",
                           shown, f"PSNR {metrics.format_psnr(psnr)}"))
    return items, 1 + int(np.argmax(scores)), "Highest PSNR"


def _edges(src, p):
    runs = [("Canny", "Canny", {"low": p["low"], "high": p["high"]}),
            ("Sobel", "Sobel", {"ksize": p["sobel"]}),
            ("Scharr", "Scharr", {"direction": "Both"}),
            ("Laplacian", "Laplacian", {"ksize": p["lap"]}),
            ("Difference of Gaussians", "Difference of Gaussians",
             {"sigma": 1.0, "ratio": 1.6, "boost": 2.0})]
    items = [_item("Original", src, "input")]
    for label, name, params in runs:
        out, _, ms = _run(name, src, params)
        share = float((out > 64).mean() * 100)
        items.append(_item(label, out, f"{ms:.0f} ms", share, f"{share:.1f}% edge pixels"))
    return items, None, ""


def _thresholds(src, p):
    runs = [("Binary", "Threshold", {"thresh": p["t"], "mode": "Binary"}),
            ("Otsu", "Threshold", {"mode": "Otsu (auto)"}),
            ("Triangle", "Threshold", {"mode": "Triangle (auto)"}),
            ("Adaptive mean", "Adaptive Threshold", {"method": "Mean", "block": p["block"], "c": p["c"]}),
            ("Adaptive Gaussian", "Adaptive Threshold",
             {"method": "Gaussian", "block": p["block"], "c": p["c"]})]
    items = [_item("Original", src, "input")]
    for label, name, params in runs:
        out, note, ms = _run(name, src, params)
        white = float((out == 255).mean() * 100)
        items.append(_item(label, out, f"{ms:.0f} ms" + (f"  ·  {note}" if note else ""),
                           white, f"{white:.0f}% white"))
    return items, None, ""


def _morphology(src, p):
    base = apply_op(OPS["Threshold"], src, {"mode": "Otsu (auto)"})[0]
    items = [_item("Binary base (Otsu)", base, "input")]
    for name in ("Erosion", "Dilation", "Opening", "Closing", "Gradient"):
        out, _, ms = _run("Morphology", base, {"operation": name, "ksize": p["k"], "shape": p["shape"],
                                               "binarize": "None"})
        white = float((out == 255).mean() * 100)
        items.append(_item(name, out, f"{ms:.0f} ms", white, f"{white:.0f}% white"))
    return items, None, ""


def _enhancement(src, p):
    runs = [("Histogram equalization", "Histogram Equalization", {}),
            ("CLAHE", "CLAHE", {"clip_limit": p["clip"], "tile": 8}),
            ("Gamma", "Gamma Correction", {"gamma": p["gamma"]}),
            ("Auto contrast", "Brightness & Contrast", {"brightness": 20, "contrast": 1.4}),
            ("White balance", "White Balance", {"strength": 1.0})]
    gray = utils.to_gray(src)
    items = [_item("Original", src, f"mean {gray.mean():.0f}", float(gray.std()), f"contrast σ {gray.std():.0f}")]
    for label, name, params in runs:
        out, _, ms = _run(name, src, params)
        g = utils.to_gray(out)
        items.append(_item(label, out, f"{ms:.0f} ms  ·  mean {g.mean():.0f}",
                           float(g.std()), f"contrast σ {g.std():.0f}"))
    return items, None, ""


SHOOTOUTS = {
    "Filters": {
        "blurb": "Five denoisers against injected noise, scored against the clean source.",
        "controls": (B("inject", "Inject noise", True),
                     S("noise", "Noise type", ("Salt & pepper", "Gaussian", "Speckle", "Poisson")),
                     F("amount", "Noise amount", 6.0, 1.0, 30.0, 0.5),
                     I("k", "Kernel size", 5, 3, 15, 2)),
        "caption": ("PSNR compares each result with the clean source: higher means closer. Median wins "
                    "salt-and-pepper outright, because an outlier pixel can never be the median. Switch to "
                    "Gaussian, speckle or Poisson noise and the edge-aware filters take over: bilateral and "
                    "non-local means trade the lead, and non-local means costs about a hundred times longer."),
        "run": _filters,
    },
    "Edges": {
        "blurb": "Five edge detectors on the same frame.",
        "controls": (I("low", "Canny lower", 70, 0, 300), I("high", "Canny upper", 150, 0, 400),
                     I("sobel", "Sobel kernel", 3, 1, 7, 2), I("lap", "Laplacian kernel", 3, 1, 7, 2)),
        "caption": ("Canny gives thin, connected edges because it alone adds non-maximum suppression and "
                    "hysteresis. Sobel and Scharr show raw gradient strength, thick and soft. Laplacian is sharp "
                    "but picks up noise. Difference of Gaussians keeps one band of feature sizes."),
        "run": _edges,
    },
    "Thresholds": {
        "blurb": "Global against local thresholding.",
        "controls": (I("t", "Global threshold", 127, 0, 255), I("block", "Adaptive block size", 21, 3, 51, 2),
                     I("c", "Adaptive constant C", 5, -10, 20)),
        "caption": ("Global thresholds struggle with uneven lighting; adaptive methods decide per "
                    "neighbourhood. Open the Lit document sample to watch a global threshold lose outright."),
        "run": _thresholds,
    },
    "Morphology": {
        "blurb": "Every morphological operation on one binary image.",
        "controls": (I("k", "Structuring element size", 5, 3, 21, 2),
                     S("shape", "Shape", ("Rectangle", "Ellipse", "Cross"))),
        "caption": ("Opening removes small white specks, closing fills small holes, and the gradient "
                    "outlines shapes."),
        "run": _morphology,
    },
    "Enhancement": {
        "blurb": "Five ways to lift contrast.",
        "controls": (F("clip", "CLAHE clip limit", 3.0, 1.0, 10.0, 0.5), F("gamma", "Gamma", 1.6, 0.2, 3.0, 0.05)),
        "caption": ("Standard deviation is a rough stand-in for contrast. Global equalization maximises it but "
                    "often wrecks skies and skin; CLAHE limits how far any one tile can stretch, which is why it "
                    "is the one used in practice. Try the Night street or X-ray plate sample."),
        "run": _enhancement,
    },
}


def run(kind: str, img: np.ndarray, params: dict | None = None) -> dict:
    """Run one shootout. Unknown or out-of-range params fall back to their defaults."""
    spec = SHOOTOUTS[kind]
    values = {}
    for p in spec["controls"]:
        values[p.key] = coerce(p, (params or {}).get(p.key, p.default))
    items, best, best_label = spec["run"](img, values)
    return {"items": items, "best": best, "best_label": best_label, "caption": spec["caption"]}
