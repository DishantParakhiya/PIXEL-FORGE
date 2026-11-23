"""Operation registry: one declarative table drives the Lab, the Chain, the
Codex and the tests. Add an algorithm here and it appears everywhere.

Every op is a pure function ``fn(img, **params) -> img`` or ``-> (img, note)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from . import basic, edges, effects, enhancement, filters, morphology, segmentation

CATEGORIES = [
    ("Basic", "🧱"), ("Enhance", "☀️"), ("Filters", "🌫️"), ("Edges", "⚡"),
    ("Segment", "🧩"), ("Morphology", "🔬"), ("Effects", "🎨"),
]


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    kind: str                      # "int" | "float" | "select" | "bool"
    default: Any
    min: Any = None
    max: Any = None
    step: Any = None
    options: tuple = ()
    help: str = ""


@dataclass(frozen=True)
class Op:
    name: str
    category: str
    fn: Callable
    params: tuple
    blurb: str
    theory: str


def I(key, label, default, lo, hi, step=1, help=""):
    return Param(key, label, "int", default, lo, hi, step, (), help)


def F(key, label, default, lo, hi, step=0.1, help=""):
    return Param(key, label, "float", default, lo, hi, step, (), help)


def S(key, label, options, default=None, help=""):
    return Param(key, label, "select", default or options[0], options=tuple(options), help=help)


def B(key, label, default=False, help=""):
    return Param(key, label, "bool", default, help=help)


_OPS = [
    # ------------------------------------------------------------------ Basic
    Op("Grayscale", "Basic", basic.grayscale, (),
       "Collapse colour into a single luminance channel.",
       "Luminance is a weighted sum that follows the eye's sensitivity:\n\n"
       "$$Y = 0.299\\,R + 0.587\\,G + 0.114\\,B$$\n\n"
       "Green dominates because human vision is most sensitive to it."),
    Op("Resize", "Basic", basic.resize,
       (I("width", "Target width (px)", 640, 50, 2000, 10),
        B("keep_aspect", "Keep aspect ratio", True),
        I("height", "Target height (px)", 480, 50, 2000, 10, "Used only when aspect ratio is not kept"),
        S("interpolation", "Interpolation", ("Auto", "Nearest", "Linear", "Cubic", "Area"))),
       "Change the pixel grid. Interpolation decides how new pixels are estimated.",
       "Resizing maps each output pixel back to a (non-integer) source position.\n\n"
       "- **Nearest**: copy the closest pixel (blocky, fastest)\n"
       "- **Linear**: weighted average of 4 neighbours\n"
       "- **Cubic**: 4x4 neighbourhood, sharper\n"
       "- **Area**: averages covered pixels, best for shrinking"),
    Op("Rotate", "Basic", basic.rotate, (S("angle", "Clockwise angle", ("90", "180", "270")),),
       "Rotate by a multiple of 90 degrees without interpolation loss.",
       "A 90 degree rotation is an index permutation: pixel $(x, y)$ moves to $(H-1-y, x)$. "
       "No interpolation is needed, so the rotation is lossless."),
    Op("Flip", "Basic", basic.flip, (S("mode", "Axis", ("Horizontal", "Vertical", "Both")),),
       "Mirror the image.",
       "Horizontal flip: $I'(x, y) = I(W-1-x,\\; y)$. Vertical flip mirrors the rows instead."),
    Op("Crop", "Basic", basic.crop,
       (I("x", "Left (%)", 10, 0, 95), I("y", "Top (%)", 10, 0, 95),
        I("w", "Width (%)", 80, 5, 100), I("h", "Height (%)", 80, 5, 100)),
       "Keep a rectangular region of interest.",
       "Cropping is NumPy slicing: `img[y0:y1, x0:x1]`. Coordinates are clamped to the image bounds."),
    Op("Color Spaces", "Basic", basic.color_space, (S("space", "Colour space", ("HSV", "LAB", "YCrCb", "RGB")),),
       "See each channel of a colour space as its own gray image.",
       "Different spaces separate different information:\n\n"
       "- **HSV**: hue (colour), saturation (purity), value (brightness). OpenCV stores H in 0-179.\n"
       "- **LAB**: lightness $L$ plus two colour-opponent axes $a$, $b$.\n"
       "- **YCrCb**: luma $Y$ plus red/blue chroma differences."),
    # ---------------------------------------------------------------- Enhance
    Op("Brightness & Contrast", "Enhance", enhancement.brightness_contrast,
       (I("brightness", "Brightness (beta)", 0, -100, 100), F("contrast", "Contrast (alpha)", 1.0, 0.2, 3.0, 0.05)),
       "Shift intensities and stretch their spread.",
       "A point operation applied to every pixel:\n\n$$g(x,y) = \\alpha\\, f(x,y) + \\beta$$\n\n"
       "$\\alpha$ scales the spread (contrast), $\\beta$ shifts the mean (brightness). Results saturate at 0 and 255."),
    Op("Histogram Equalization", "Enhance", enhancement.equalize, (),
       "Spread intensities so the histogram becomes flatter.",
       "Map each level through the cumulative distribution:\n\n"
       "$$s_k = \\text{round}\\!\\left(255\\,\\frac{\\text{cdf}(k) - \\text{cdf}_{min}}{N - \\text{cdf}_{min}}\\right)$$\n\n"
       "For colour images only the luminance channel (Y of YCrCb) is equalized, which avoids colour shifts."),
    Op("CLAHE", "Enhance", enhancement.clahe,
       (F("clip_limit", "Clip limit", 2.0, 1.0, 10.0, 0.5), I("tile", "Tile grid size", 8, 2, 16)),
       "Equalize locally in tiles, with a limit on noise amplification.",
       "The image is cut into tiles; each tile is equalized separately. Histogram bins above the clip limit are "
       "redistributed, which stops flat regions from exploding into noise. Tile borders are blended bilinearly."),
    Op("Gamma Correction", "Enhance", enhancement.gamma, (F("gamma", "Gamma", 1.0, 0.2, 3.0, 0.05),),
       "Brighten shadows (gamma > 1) or darken them (gamma < 1).",
       "$$s = 255\\left(\\frac{r}{255}\\right)^{1/\\gamma}$$\n\nImplemented with a 256-entry lookup table, so it costs one array lookup per pixel."),
    # ---------------------------------------------------------------- Filters
    Op("Gaussian Blur", "Filters", filters.gaussian_blur,
       (I("ksize", "Kernel size", 5, 3, 31, 2), F("sigma", "Sigma (0 = auto)", 0.0, 0.0, 10.0, 0.1)),
       "Smooth with a Gaussian-weighted neighbourhood.",
       "Convolution with\n\n$$G(x,y) = \\frac{1}{2\\pi\\sigma^2}\\, e^{-\\frac{x^2 + y^2}{2\\sigma^2}}$$\n\n"
       "Nearby pixels count more than distant ones. It is separable (two 1-D passes) and removes high-frequency noise."),
    Op("Median Blur", "Filters", filters.median_blur, (I("ksize", "Kernel size", 5, 3, 31, 2),),
       "Replace each pixel with the median of its neighbourhood.",
       "A non-linear, rank-order filter. Extreme outliers (salt-and-pepper pixels) never become the median, "
       "so they vanish while edges stay sharp."),
    Op("Bilateral Filter", "Filters", filters.bilateral,
       (I("d", "Diameter", 9, 3, 15, 2), I("sigma_color", "Sigma colour", 75, 10, 200),
        I("sigma_space", "Sigma space", 75, 10, 200)),
       "Smooth flat areas while preserving strong edges.",
       "Each neighbour is weighted by spatial closeness **and** intensity similarity:\n\n"
       "$$w = e^{-\\frac{\\|p-q\\|^2}{2\\sigma_s^2}}\\; e^{-\\frac{|I_p-I_q|^2}{2\\sigma_r^2}}$$\n\n"
       "Pixels across an edge differ strongly in intensity, so they receive almost no weight."),
    Op("Average Blur", "Filters", filters.average_blur, (I("ksize", "Kernel size", 5, 3, 31, 2),),
       "Box filter: every neighbour counts equally.",
       "Convolution with a $k \\times k$ matrix of $1/k^2$. Fast but blurs edges as much as noise."),
    Op("Add Noise", "Filters", filters.add_noise,
       (S("kind", "Noise type", ("Salt & pepper", "Gaussian")), F("amount", "Amount", 5.0, 0.5, 30.0, 0.5)),
       "Inject reproducible noise to test the filters on.",
       "Salt-and-pepper sets random pixels to 0 or 255 (amount = % of pixels). Gaussian noise adds "
       "$\\mathcal{N}(0, \\sigma^2)$ to every pixel. The seed is fixed so comparisons are repeatable."),
    # ------------------------------------------------------------------ Edges
    Op("Canny", "Edges", edges.canny,
       (I("low", "Lower threshold", 80, 0, 500), I("high", "Upper threshold", 160, 0, 500),
        B("blur", "Pre-blur (5x5 Gaussian)", True)),
       "Thin, connected edges via the four-stage Canny pipeline.",
       "1. **Smooth** with a Gaussian\n2. **Gradient** magnitude and direction (Sobel)\n"
       "3. **Non-maximum suppression**: keep only local ridge pixels\n"
       "4. **Hysteresis**: pixels above the upper threshold are edges; those between the thresholds survive only "
       "if connected to a strong edge."),
    Op("Sobel", "Edges", edges.sobel,
       (I("ksize", "Kernel size", 3, 1, 7, 2), S("direction", "Gradient", ("Both", "X (vertical edges)", "Y (horizontal edges)"))),
       "First-derivative gradient along x, y or both.",
       "$$G_x = \\begin{bmatrix}-1&0&1\\\\-2&0&2\\\\-1&0&1\\end{bmatrix} * I,\\qquad |G| = \\sqrt{G_x^2 + G_y^2}$$\n\n"
       "Computed in 64-bit float so negative gradients are not clipped, then the absolute value is scaled to 0-255."),
    Op("Laplacian", "Edges", edges.laplacian, (I("ksize", "Kernel size", 3, 1, 7, 2), B("blur", "Pre-blur", True)),
       "Second-derivative edge detector.",
       "$$\\nabla^2 I = \\frac{\\partial^2 I}{\\partial x^2} + \\frac{\\partial^2 I}{\\partial y^2}$$\n\n"
       "Responds where the gradient changes quickly. Very noise-sensitive, so a light blur is applied first."),
    # ---------------------------------------------------------------- Segment
    Op("Threshold", "Segment", segmentation.threshold,
       (I("thresh", "Threshold", 127, 0, 255),
        S("mode", "Mode", ("Binary", "Binary inverse", "Truncate", "To zero", "Otsu (auto)", "Triangle (auto)"))),
       "Split foreground from background by intensity.",
       "Binary: $dst = 255$ if $src > T$ else $0$.\n\n"
       "**Otsu** chooses $T$ automatically by maximising between-class variance:\n\n"
       "$$\\sigma_b^2(t) = w_0(t)\\,w_1(t)\\,[\\mu_0(t) - \\mu_1(t)]^2$$\n\n"
       "which is equivalent to minimising within-class variance."),
    Op("Adaptive Threshold", "Segment", segmentation.adaptive_threshold,
       (S("method", "Local statistic", ("Gaussian", "Mean")), I("block", "Block size", 11, 3, 51, 2),
        I("c", "Constant C", 2, -10, 20), B("invert", "Invert", False)),
       "Threshold against each pixel's own neighbourhood.",
       "$T(x,y)$ is the mean (or Gaussian-weighted mean) of a block around the pixel, minus $C$. "
       "It copes with uneven lighting where one global threshold fails."),
    Op("K-Means Segmentation", "Segment", segmentation.kmeans_segment, (I("k", "Clusters (k)", 4, 2, 10),),
       "Group pixels into k dominant colours.",
       "Iterate: assign every pixel to its nearest colour centre, then move each centre to the mean of its pixels. "
       "Minimises $\\sum \\|x_i - \\mu_{c(i)}\\|^2$. Each pixel is finally painted with its cluster colour."),
    # ------------------------------------------------------------- Morphology
    Op("Morphology", "Morphology", morphology.morph,
       (S("operation", "Operation", ("Erosion", "Dilation", "Opening", "Closing", "Gradient", "Top-hat", "Black-hat"), "Opening"),
        I("ksize", "Kernel size", 3, 3, 21, 2), S("shape", "Structuring element", ("Rectangle", "Ellipse", "Cross")),
        I("iterations", "Iterations", 1, 1, 10),
        S("binarize", "Binarize first", ("Otsu", "Fixed", "None")), I("thresh", "Fixed threshold", 127, 0, 255),
        B("invert", "Invert foreground", False)),
       "Reshape white regions with a structuring element (binarizes first).",
       "- **Erosion** $A \\ominus B$: keep pixels where $B$ fits entirely inside the foreground\n"
       "- **Dilation** $A \\oplus B$: keep pixels where $B$ touches the foreground\n"
       "- **Opening** = erosion then dilation (removes small specks)\n"
       "- **Closing** = dilation then erosion (fills small holes)\n"
       "- **Gradient** = dilation $-$ erosion (outlines)"),
    # ---------------------------------------------------------------- Effects
    Op("Pencil Sketch", "Effects", effects.pencil_sketch, (I("blur", "Blur size", 21, 3, 61, 2), B("tinted", "Keep colour", False)),
       "Graphite drawing from gray, invert, blur and colour dodge.",
       "Colour dodge divides the gray image by the inverted blur:\n\n$$S = \\min\\!\\left(255,\\; \\frac{256\\, G}{255 - B}\\right)$$\n\n"
       "Flat areas become white paper; edges stay dark like pencil strokes."),
    Op("Cartoon", "Effects", effects.cartoon, (I("levels", "Colour levels", 8, 2, 16), I("edge_block", "Edge block size", 9, 3, 21, 2)),
       "Flat colour regions with bold outlines.",
       "Bilateral smoothing flattens regions, colour quantization reduces each channel to a few levels, "
       "and an adaptive-threshold edge map is multiplied on top as the ink outline."),
    Op("Sepia", "Effects", effects.sepia, (), "Warm vintage tone.",
       "A 3x3 colour matrix mixes the channels so every output colour is a weighted blend of the input "
       "R, G, B, giving the brown tint."),
    Op("Negative", "Effects", effects.negative, (), "Invert every intensity.", "$$s = 255 - r$$"),
    Op("Outline", "Effects", effects.outline, (I("block", "Block size", 9, 3, 21, 2),),
       "Black-and-white line drawing.", "Median blur removes speckle, then an adaptive mean threshold keeps only locally dark lines."),
]

OPS: dict[str, Op] = {op.name: op for op in _OPS}
LABEL_TO_OP = {f"{op.category}  /  {op.name}": op.name for op in _OPS}
ALL_OP_LABELS = list(LABEL_TO_OP)
OP_NUMBER = {op.name: i + 1 for i, op in enumerate(_OPS)}


def ops_in(category: str) -> list[Op]:
    return [op for op in _OPS if op.category == category]


def apply_op(op: Op, img: np.ndarray, params: dict | None = None):
    """Run ``op`` with defaults overridden by ``params``. Returns ``(image, note)``."""
    values = {p.key: p.default for p in op.params}
    values.update(params or {})
    result = op.fn(img, **values)
    note = ""
    if isinstance(result, tuple):
        result, note = result
    return result, note


def params_summary(op: Op, params: dict) -> str:
    if not op.params:
        return "no parameters"
    parts = []
    for p in op.params:
        v = params.get(p.key, p.default)
        parts.append(f"{p.key}={v}" if p.kind != "bool" else f"{p.key}={'on' if v else 'off'}")
    return "  ".join(parts)


PRESETS: dict[str, list[tuple[str, dict]]] = {
    "Noise cleaner": [
        ("Add Noise", {"kind": "Salt & pepper", "amount": 6.0}),
        ("Median Blur", {"ksize": 5}),
        ("CLAHE", {"clip_limit": 2.0, "tile": 8}),
    ],
    "Edge hunter": [
        ("Grayscale", {}),
        ("Gaussian Blur", {"ksize": 5, "sigma": 1.4}),
        ("Canny", {"low": 60, "high": 150, "blur": False}),
    ],
    "Document scanner": [
        ("Grayscale", {}),
        ("Adaptive Threshold", {"method": "Gaussian", "block": 25, "c": 10, "invert": False}),
        ("Morphology", {"operation": "Opening", "ksize": 3, "binarize": "None"}),
    ],
    "Blob cleaner": [
        ("Grayscale", {}),
        ("Threshold", {"mode": "Otsu (auto)"}),
        ("Morphology", {"operation": "Opening", "ksize": 5, "binarize": "None"}),
    ],
    "Retro cartoon": [
        ("Bilateral Filter", {"d": 9, "sigma_color": 75, "sigma_space": 75}),
        ("Cartoon", {"levels": 6, "edge_block": 9}),
        ("Sepia", {}),
    ],
}
