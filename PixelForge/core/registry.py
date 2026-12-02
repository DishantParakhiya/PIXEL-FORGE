"""Operation registry: one declarative table drives the Lab, the Chain, the
Codex and the tests. Add an algorithm here and it appears everywhere.

Every op is a pure function ``fn(img, **params) -> img`` or ``-> (img, note)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from . import (basic, detection, edges, effects, enhancement, filters, frequency, morphology,
               segmentation)

CATEGORIES = [
    ("Basic", "🧱"), ("Enhance", "☀️"), ("Filters", "🌫️"), ("Edges", "⚡"),
    ("Segment", "🧩"), ("Morphology", "🔬"), ("Frequency", "🌀"), ("Detect", "🎯"),
    ("Effects", "🎨"),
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
    Op("Free Rotate", "Basic", basic.rotate_free,
       (F("angle", "Angle (degrees)", 15.0, -180.0, 180.0, 1.0), F("scale", "Scale", 1.0, 0.2, 2.0, 0.05),
        B("expand", "Grow the canvas to fit", True)),
       "Rotate by any angle, with interpolation.",
       "Every output pixel is mapped back through the inverse of\n\n"
       "$$M = \\begin{bmatrix}\\alpha & \\beta & t_x\\\\ -\\beta & \\alpha & t_y\\end{bmatrix},"
       "\\quad \\alpha = s\\cos\\theta,\\; \\beta = s\\sin\\theta$$\n\n"
       "and its value is interpolated from the four (or sixteen) neighbours it lands between. "
       "Unlike the 90-degree case this loses a little sharpness every time it runs."),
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
    Op("Unsharp Mask", "Enhance", enhancement.unsharp_mask,
       (I("radius", "Radius", 5, 3, 31, 2), F("amount", "Amount", 1.0, 0.0, 3.0, 0.1),
        I("threshold", "Threshold (protect flat areas)", 0, 0, 50)),
       "Sharpen by subtracting a blurred copy of the image.",
       "$$\\text{sharp} = I + a\\,(I - G_\\sigma * I)$$\n\n"
       "The blur holds the low frequencies, so $I - \\text{blur}$ is everything fine-grained. "
       "Adding it back raises local contrast at edges. The name comes from the darkroom, where the "
       "mask really was an out-of-focus negative. The threshold leaves near-flat areas alone so "
       "grain is not amplified with the detail."),
    Op("Sharpen", "Enhance", enhancement.sharpen, (F("strength", "Strength", 1.0, 0.0, 3.0, 0.1),),
       "A single convolution that boosts the centre pixel.",
       "Convolution with $\\begin{bmatrix}0&-s&0\\\\-s&1+4s&-s\\\\0&-s&0\\end{bmatrix}$. "
       "The weights sum to 1, so average brightness is preserved; the negative ring subtracts the "
       "neighbourhood, which is a discrete Laplacian added back onto the original."),
    Op("White Balance", "Enhance", enhancement.white_balance, (F("strength", "Strength", 1.0, 0.0, 2.0, 0.05),),
       "Remove a colour cast using the gray-world assumption.",
       "Assume the average of a whole scene should be neutral. Then each channel needs a gain of "
       "$g_c = \\bar{I} / \\bar{I_c}$ to get there. It fails on images that really are dominated by "
       "one colour, such as a close-up of grass, which is exactly why cameras use smarter estimators."),
    Op("Saturation", "Enhance", enhancement.saturation, (F("scale", "Saturation", 1.4, 0.0, 3.0, 0.05),),
       "Make colours purer or drain them away.",
       "Convert to HSV and scale only $S$. Because hue and value are untouched, nothing shifts colour "
       "or brightness; at $S = 0$ every pixel collapses onto the gray axis."),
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
    Op("Non-local Means", "Filters", filters.nlm_denoise,
       (F("strength", "Strength (h)", 10.0, 1.0, 30.0, 0.5), I("template", "Patch size", 7, 3, 11, 2),
        I("search", "Search window", 21, 7, 35, 2)),
       "Denoise by averaging pixels with similar surroundings, near or far.",
       "A blur averages pixels because they are *close*. Non-local means averages them because their "
       "patches *look alike*:\n\n$$\\hat{I}(p) = \\frac{1}{Z}\\sum_q e^{-\\frac{\\|P(p)-P(q)\\|^2}{h^2}} I(q)$$\n\n"
       "Repeated texture reinforces itself instead of being smeared, so detail survives much better "
       "than under a Gaussian. It is the slowest filter here by a wide margin."),
    Op("Motion Blur", "Filters", filters.motion_blur,
       (I("size", "Length (px)", 15, 3, 45, 2), I("angle", "Angle (degrees)", 0, 0, 180)),
       "Simulate a moving camera or subject.",
       "Convolve with a normalised line of ones rotated to the direction of travel. It models the "
       "sensor integrating a scene that slid across it during the exposure, and it is the standard "
       "test case for deconvolution because the blur kernel is known exactly."),
    Op("Add Noise", "Filters", filters.add_noise,
       (S("kind", "Noise type", ("Salt & pepper", "Gaussian", "Speckle", "Poisson")),
        F("amount", "Amount", 5.0, 0.5, 30.0, 0.5)),
       "Inject reproducible noise to test the filters on.",
       "- **Salt and pepper**: random pixels forced to 0 or 255 (amount = % of pixels). Impulse noise.\n"
       "- **Gaussian**: add $\\mathcal{N}(0, \\sigma^2)$ to every pixel. Models sensor read noise.\n"
       "- **Speckle**: multiplicative, $I(1 + n)$. Models ultrasound and radar.\n"
       "- **Poisson**: shot noise, where the variance grows with the signal itself.\n\n"
       "The seed is fixed, so every comparison is repeatable."),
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
    Op("Scharr", "Edges", edges.scharr,
       (S("direction", "Gradient", ("Both", "X (vertical edges)", "Y (horizontal edges)")),),
       "A 3x3 derivative with less angular error than Sobel.",
       "$$G_x = \\begin{bmatrix}-3&0&3\\\\-10&0&10\\\\-3&0&3\\end{bmatrix} * I$$\n\n"
       "Sobel's $\\pm 1, \\pm 2$ weights are a convenient approximation. Scharr's are chosen to make the "
       "operator as rotationally symmetric as a 3x3 kernel can be, so a diagonal edge reports close to "
       "the same magnitude as a vertical one. Use it when gradient *direction* matters."),
    Op("Difference of Gaussians", "Edges", edges.difference_of_gaussians,
       (F("sigma", "Inner sigma", 1.0, 0.3, 8.0, 0.1), F("ratio", "Outer / inner ratio", 1.6, 1.1, 5.0, 0.1),
        F("boost", "Boost", 1.0, 0.5, 6.0, 0.5)),
       "Subtract two blurs: a band-pass that isolates one feature size.",
       "$$\\text{DoG} = G_{\\sigma} * I - G_{k\\sigma} * I$$\n\n"
       "Each blur is a low-pass; their difference keeps only the band between them, so features around "
       "$\\sigma$ survive and everything coarser or finer drops out. At $k \\approx 1.6$ it closely "
       "approximates the Laplacian of a Gaussian, and searching DoG across many scales is exactly how "
       "SIFT finds its keypoints."),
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
    Op("Colour Mask", "Segment", segmentation.color_mask,
       (S("hue", "Colour", tuple(segmentation.HUES), "Blue"), I("tolerance", "Hue tolerance", 20, 2, 60),
        I("min_sat", "Minimum saturation", 60, 0, 255), I("min_val", "Minimum brightness", 40, 0, 255),
        S("view", "Show", segmentation.MASK_VIEWS)),
       "Isolate one colour range, the way a chroma key does.",
       "In RGB, a shadowed red and a lit red are far apart; in HSV they share a hue and differ only in "
       "value, so one range catches both. Hue is an angle, which OpenCV packs into 0-179 to fit a byte, "
       "and red sits on the seam at 0, so a red range has to be built from two intervals and combined. "
       "A morphological opening afterwards clears the speckle that survives the range test."),
    Op("Background Removal", "Segment", segmentation.remove_background,
       (I("margin", "Border margin (%)", 8, 2, 30), I("iterations", "Iterations", 3, 1, 8),
        B("soften", "Soften the edge", True)),
       "GrabCut: cut the subject out from an inset rectangle.",
       "Everything outside the rectangle is definitely background; everything inside is a maybe. "
       "A Gaussian mixture is fitted to each group, and the image becomes a graph whose edges cost more "
       "where neighbouring pixels look alike. The minimum cut through that graph is the object boundary, "
       "and re-fitting the mixtures after each cut sharpens it further. It expects the subject near the "
       "centre, so it is a hint, not magic."),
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
    # -------------------------------------------------------------- Frequency
    Op("Fourier Filter", "Frequency", frequency.fourier_filter,
       (S("band", "Band", frequency.BANDS), S("profile", "Profile", frequency.PROFILES, "Gaussian"),
        F("cutoff", "Cutoff radius (% of half-width)", 20.0, 1.0, 100.0, 1.0),
        F("width", "Band width (%)", 10.0, 1.0, 60.0, 1.0),
        I("order", "Butterworth order", 2, 1, 10)),
       "Filter by frequency instead of by neighbourhood.",
       "Convolution in space is multiplication in frequency, so a filter that costs a $k \\times k$ "
       "kernel per pixel becomes one array multiply:\n\n$$g = \\mathcal{F}^{-1}\\{H(u,v)\\,\\mathcal{F}\\{f\\}\\}$$\n\n"
       "- **Low-pass** keeps the centre: smooth gradients survive, detail goes. This is blurring.\n"
       "- **High-pass** keeps the rim: only edges and texture survive, flat areas go to gray.\n"
       "- **Band-stop** removes one ring, which is how periodic interference is killed without "
       "touching the rest of the picture. Nothing in the spatial domain does that cleanly.\n\n"
       "The profile decides the transition. An **ideal** wall produces ringing (the Gibbs phenomenon), "
       "because a sharp cut in one domain is a $\\mathrm{sinc}$ ripple in the other. **Gaussian** never "
       "rings. **Butterworth** sits between the two, with order $n$ as the dial:\n\n"
       "$$H_{\\text{BW}}(u,v) = \\frac{1}{1 + (D/D_0)^{2n}}$$\n\n"
       "Colour images are filtered on luminance only, so hues do not drift."),
    # ----------------------------------------------------------------- Detect
    Op("Contours", "Detect", detection.contours,
       (S("method", "Binarize with", ("Otsu", "Adaptive", "Canny")),
        F("min_area", "Ignore blobs under (% of frame)", 0.2, 0.0, 10.0, 0.05),
        S("draw", "Draw", detection.DRAW_MODES), B("invert", "Invert foreground", False),
        B("label", "Number the objects", True)),
       "Trace shapes, count them, and measure them.",
       "A contour is the chain of boundary pixels of a connected region. The border-following algorithm "
       "(Suzuki and Abe) walks each boundary once and records it as a list of points, so a blob of "
       "thousands of pixels becomes a few hundred coordinates. From that list every classical shape "
       "measure follows cheaply: area and perimeter by Green's theorem, the centroid from image moments "
       "$\\bar{x} = M_{10}/M_{00}$, and circularity $4\\pi A / P^2$, which is 1 for a perfect circle. "
       "Everything depends on the binary image you feed it, which is why the threshold choice is here."),
    Op("Hough Lines", "Detect", detection.hough_lines,
       (I("low", "Canny lower", 60, 0, 300), I("high", "Canny upper", 150, 0, 400),
        I("threshold", "Votes needed", 80, 10, 300), I("min_length", "Minimum length", 40, 5, 300),
        I("max_gap", "Maximum gap", 10, 0, 50)),
       "Find straight segments by voting.",
       "Every edge pixel votes for all the lines that could pass through it. A line is written as "
       "$\\rho = x\\cos\\theta + y\\sin\\theta$ rather than $y = mx + c$ so that vertical lines stay finite. "
       "Each pixel traces a sinusoid through $(\\rho, \\theta)$ space, and wherever many sinusoids cross, "
       "many pixels agree on one line. Peaks in the accumulator are the answer. Because it is a vote, "
       "broken and partly hidden lines still win, which is the whole appeal."),
    Op("Hough Circles", "Detect", detection.hough_circles,
       (I("min_dist", "Minimum centre distance", 30, 5, 200), I("param1", "Canny upper", 120, 20, 300),
        I("param2", "Sensitivity (lower finds more)", 40, 5, 150),
        I("min_radius", "Minimum radius", 10, 0, 200), I("max_radius", "Maximum radius", 120, 0, 400)),
       "Find circles by voting in centre-and-radius space.",
       "The same voting idea, but a circle needs three parameters $(a, b, r)$, so a brute-force "
       "accumulator would be three-dimensional and enormous. OpenCV's gradient method avoids that: edge "
       "pixels vote only along their own gradient direction, which is where a circle's centre must lie. "
       "Centres are found first, radii second. Lower the sensitivity to find more, fainter circles."),
    Op("Harris Corners", "Detect", detection.harris,
       (I("block", "Window size", 2, 2, 10), I("ksize", "Sobel kernel", 3, 3, 7, 2),
        F("k", "Harris k", 0.04, 0.01, 0.2, 0.01), F("sensitivity", "Sensitivity", 1.0, 0.1, 10.0, 0.1)),
       "Mark points where intensity changes in every direction.",
       "Slide a window by $(u, v)$ and measure how much the patch changes. To first order that change is "
       "$[u\\,v]\\,M\\,[u\\,v]^T$, where $M$ is the windowed covariance of the gradients. The two "
       "eigenvalues of $M$ say it all: both small is flat, one large is an edge, both large is a corner. "
       "Harris scores it without the cost of eigendecomposition:\n\n$$R = \\det(M) - k\\,\\mathrm{tr}(M)^2$$\n\n"
       "Corners matter because they are the only features you can localise in two directions at once, "
       "which is why trackers and stitchers are built on them."),
    Op("Shi-Tomasi Corners", "Detect", detection.shi_tomasi,
       (I("max_corners", "Maximum corners", 150, 10, 1000), F("quality", "Quality level", 0.01, 0.001, 0.3, 0.005),
        I("min_distance", "Minimum spacing", 10, 1, 100)),
       "Good Features To Track: Harris, scored more directly.",
       "Same matrix $M$, simpler score: $R = \\min(\\lambda_1, \\lambda_2)$. If the weaker eigenvalue is "
       "large, the patch is well-constrained both ways, so no $k$ needs tuning. The implementation also "
       "enforces a minimum spacing, which spreads the corners over the frame instead of letting them "
       "cluster on one high-contrast object."),
    Op("ORB Keypoints", "Detect", detection.orb,
       (I("features", "Maximum features", 400, 50, 2000), B("rich", "Show size and orientation", True)),
       "Detect keypoints and describe them for matching.",
       "Detection alone cannot match two photographs; each point also needs a *descriptor*, a short "
       "signature of its surroundings. ORB pairs a FAST corner detector with a BRIEF descriptor, which "
       "is 256 brightness comparisons packed into 32 bytes, so two points are compared by Hamming "
       "distance in a few machine instructions. FAST has no orientation and BRIEF is not rotation "
       "invariant, so ORB adds an intensity-centroid angle to each point and rotates the comparison "
       "pattern to match. The result is free, fast, and good enough for panoramas and SLAM."),
    Op("Watershed", "Detect", detection.blob_watershed,
       (I("open_size", "Cleanup kernel", 3, 3, 11, 2), F("distance", "Seed threshold", 0.45, 0.1, 0.9, 0.05)),
       "Separate objects that touch, which contours cannot.",
       "Read the image as terrain where intensity is height, then flood it from chosen seeds. Where two "
       "floods meet, a dam is built, and those dams are the boundaries. The seeds come from a distance "
       "transform: every foreground pixel is labelled with its distance to the nearest background pixel, "
       "so the deep interior of each object is its own local peak even when two objects are fused into "
       "one blob. Raise the seed threshold to split more aggressively. Seeded this way it is reliable; "
       "run on raw gradients it over-segments badly."),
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
    Op("Vignette", "Effects", effects.vignette,
       (F("strength", "Strength", 0.7, 0.0, 1.0, 0.05), F("radius", "Clear radius", 0.7, 0.1, 1.4, 0.05)),
       "Darken the corners, the way a wide lens does.",
       "Multiply by a radial mask that falls from 1 at the centre towards 0 at the corners. Real lenses "
       "do this for free: off-axis rays strike the sensor at an angle and pass through a narrower "
       "aperture, which the $\\cos^4$ law describes. Here it is deliberate, because a darker frame "
       "pushes the eye towards the middle."),
    Op("Pixelate", "Effects", effects.pixelate, (I("block", "Block size", 12, 2, 60),),
       "Make the sampling grid visible.",
       "Shrink with area averaging, then blow back up with nearest-neighbour. It is a demonstration of "
       "what sampling really costs: the downscale is a low-pass filter that throws away every frequency "
       "above the new Nyquist limit, and no upscale can invent it back."),
    Op("Posterize", "Effects", effects.posterize, (I("levels", "Levels per channel", 5, 2, 24),),
       "Reduce each channel to a few flat levels.",
       "Uniform quantization: $s = \\mathrm{round}(r / \\Delta)\\,\\Delta$ with $\\Delta = 255/(n-1)$. "
       "The banding you see in smooth skies is quantization error, and it is the same artefact that "
       "dithering exists to hide."),
    Op("Solarize", "Effects", effects.solarize, (I("threshold", "Inversion point", 128, 0, 255),),
       "Invert only the bright half of the range.",
       "$s = r$ below the threshold and $255 - r$ above it. Discovered as a darkroom accident when a "
       "part-developed print was exposed to light, and made famous by Man Ray. It is a non-monotonic "
       "point transform, so unlike gamma or contrast it cannot be undone: two different inputs now "
       "share one output."),
    Op("Emboss", "Effects", effects.emboss,
       (S("direction", "Light from", ("Top-left", "Top-right", "Bottom-left", "Bottom-right")),
        F("depth", "Depth", 1.0, 0.2, 3.0, 0.1)),
       "A stamped-metal relief.",
       "An asymmetric kernel takes the derivative along one diagonal, and a $+128$ offset recentres the "
       "signed result into the visible range. Edges facing the light go bright, edges facing away go "
       "dark, and flat areas settle at mid-gray; the brain reads that pairing as height."),
    Op("Oil Paint", "Effects", effects.oil_paint,
       (I("radius", "Brush radius", 4, 1, 9), I("levels", "Intensity buckets", 12, 2, 24)),
       "Replace each pixel with its neighbourhood's most common tone.",
       "Sort every pixel in the window into intensity buckets, find the fullest bucket, and take the "
       "mean colour of just that bucket. It is a *mode* filter rather than a mean or median, so instead "
       "of blending across a boundary it picks a side, which is what leaves the flat, brushed patches. "
       "Written here as one vectorised pass per bucket, with box filters doing the counting, rather "
       "than the usual per-pixel loop."),
    Op("Halftone", "Effects", effects.halftone,
       (I("dot", "Cell size", 6, 3, 20), B("invert", "White ink on black", False)),
       "Newsprint: one dot per cell, sized by darkness.",
       "A press can only put ink down or not, so continuous tone has to be faked by varying dot *area* "
       "while the spacing stays fixed. From reading distance the eye integrates each cell and sees a "
       "gray level. It is binary output carrying an 8-bit signal, and the same trick as dithering with "
       "the error pushed into a regular grid instead of into neighbouring pixels."),
    Op("Stylize", "Effects", effects.stylize,
       (F("sigma_s", "Spatial scale", 60.0, 10.0, 200.0, 5.0), F("sigma_r", "Edge threshold", 0.45, 0.05, 1.0, 0.05)),
       "Watercolour-like abstraction with edges intact.",
       "OpenCV's non-photorealistic rendering, built on a domain transform edge-preserving filter. The "
       "filter warps the signal so that distance along a scanline grows wherever the image changes, "
       "which turns an expensive 2-D edge-aware blur into cheap 1-D passes. No neural network is "
       "involved; this is all classical signal processing."),
    Op("Detail Enhance", "Effects", effects.detail_enhance,
       (F("sigma_s", "Spatial scale", 10.0, 1.0, 100.0, 1.0), F("sigma_r", "Edge threshold", 0.15, 0.05, 1.0, 0.05)),
       "Boost texture without the halos of an unsharp mask.",
       "Split the image into an edge-preserving base layer and the detail left over, amplify only the "
       "detail, and recombine. Because the base layer already respects edges, nothing bright is pushed "
       "across a boundary, so the bright fringe that an unsharp mask leaves around high-contrast edges "
       "never appears."),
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
    # A narrow ideal ring acts as a notch on the interference sample's two
    # spectral spikes. A soft Gaussian ring of the same radius barely helps:
    # it is too fuzzy to cut the spikes without taking the picture with them.
    "Ripple remover": [
        ("Fourier Filter", {"band": "Band-stop", "profile": "Ideal", "cutoff": 37.0, "width": 4.0}),
        ("Unsharp Mask", {"radius": 5, "amount": 0.6, "threshold": 4}),
    ],
    "Low-light rescue": [
        ("CLAHE", {"clip_limit": 3.0, "tile": 8}),
        ("Gamma Correction", {"gamma": 1.6}),
        ("Non-local Means", {"strength": 12.0, "template": 7, "search": 21}),
    ],
    "Coin counter": [
        ("Gaussian Blur", {"ksize": 5, "sigma": 0.0}),
        ("Watershed", {"open_size": 3, "distance": 0.45}),
    ],
    "Object counter": [
        ("Median Blur", {"ksize": 5}),
        ("Contours", {"method": "Otsu", "min_area": 0.3, "draw": "Bounding boxes", "label": True}),
    ],
    "Portrait polish": [
        ("Bilateral Filter", {"d": 9, "sigma_color": 60, "sigma_space": 60}),
        ("Detail Enhance", {"sigma_s": 10.0, "sigma_r": 0.15}),
        ("Vignette", {"strength": 0.45, "radius": 0.8}),
    ],
    "Blueprint": [
        ("Grayscale", {}),
        ("Difference of Gaussians", {"sigma": 1.0, "ratio": 1.6, "boost": 2.5}),
        ("Negative", {}),
    ],
    "Newsprint": [
        ("CLAHE", {"clip_limit": 2.0, "tile": 8}),
        ("Halftone", {"dot": 5, "invert": False}),
    ],
}
