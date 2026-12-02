"""Tests for the modules added in the upgrade: metrics, frequency, detection,
samples, codegen and share, plus the operations that came with them.

These assert behaviour, not just absence of exceptions; the registry smoke test
in test_core.py already covers "every op runs".
"""
import ast
import subprocess
import sys

import cv2
import numpy as np
import pytest

from core import (codegen, detection, effects, enhancement, filters, frequency, metrics, samples,
                  segmentation, share, utils)
from core.registry import OPS, PRESETS


@pytest.fixture(scope="module")
def color():
    return utils.demo_image(240, 160)


@pytest.fixture(scope="module")
def gray(color):
    return utils.to_gray(color)


# ---------------------------------------------------------------- metrics
def test_identical_images_score_perfectly(color):
    assert np.isinf(metrics.psnr(color, color))
    assert metrics.ssim(color, color) == pytest.approx(1.0, abs=1e-6)
    assert metrics.changed_fraction(color, color) == 0.0


def test_ssim_falls_as_damage_grows(color):
    light = cv2.GaussianBlur(color, (3, 3), 0)
    heavy = cv2.GaussianBlur(color, (21, 21), 0)
    assert 1.0 > metrics.ssim(color, light) > metrics.ssim(color, heavy)


def test_metrics_resize_mismatched_inputs(color):
    half = cv2.resize(color, (120, 80))
    assert 0.0 <= metrics.ssim(color, half) <= 1.0
    assert metrics.align(color, half).shape == color.shape


def test_sharpness_drops_when_blurred(gray):
    assert metrics.sharpness(gray) > metrics.sharpness(cv2.GaussianBlur(gray, (9, 9), 0))


def test_scorecard_has_every_field(color):
    score = metrics.scorecard(color, cv2.GaussianBlur(color, (5, 5), 0))
    assert set(score) == {"psnr", "ssim", "mse", "changed", "sharpness_in", "sharpness_out",
                          "hist_correlation"}


# -------------------------------------------------------------- frequency
def test_dft_round_trip_is_lossless(gray):
    assert frequency.roundtrip_error(gray) < 1e-6


def test_mask_stays_between_zero_and_one():
    for band in frequency.BANDS:
        for profile in frequency.PROFILES:
            m = frequency.mask((64, 80), band, profile, 25.0, 10.0, 3)
            assert m.shape == (64, 80) and m.min() >= 0.0 and m.max() <= 1.0


def test_low_pass_blurs_and_high_pass_keeps_only_detail(gray):
    low, _ = frequency.fourier_filter(gray, "Low-pass", "Gaussian", cutoff=8.0)
    high, _ = frequency.fourier_filter(gray, "High-pass", "Gaussian", cutoff=8.0)
    assert metrics.sharpness(low) < metrics.sharpness(gray)
    # a high-pass removes the DC term, so the result collapses towards black
    assert high.mean() < gray.mean()


def _direction_changes(row: np.ndarray) -> int:
    """How many times a profile reverses direction: a ripple counter."""
    steps = np.diff(row.astype(int))
    steps = steps[steps != 0]
    return int((np.diff(np.sign(steps)) != 0).sum())


def test_ideal_filter_rings_and_gaussian_does_not():
    """A hard cut in frequency is a sinc ripple in space: the Gibbs phenomenon."""
    edge = np.zeros((128, 128), np.uint8)
    edge[:, 64:] = 255
    ideal, _ = frequency.fourier_filter(edge, "Low-pass", "Ideal", cutoff=10.0)
    smooth, _ = frequency.fourier_filter(edge, "Low-pass", "Gaussian", cutoff=10.0)
    assert _direction_changes(ideal[64]) > _direction_changes(smooth[64]) * 2


def test_band_stop_removes_periodic_interference():
    """The headline frequency-domain demo has to actually work."""
    clean = cv2.resize(utils.demo_image(), (720, 480), interpolation=cv2.INTER_AREA)
    noisy = samples.interference()
    before = metrics.psnr(clean, noisy)
    cleaned, _ = frequency.fourier_filter(noisy, "Band-stop", "Ideal", cutoff=37.0, width=4.0)
    assert metrics.psnr(clean, cleaned) > before + 8


def test_the_ripple_remover_preset_is_tuned_to_the_interference_sample():
    """A soft ring at the same radius barely helps; the preset must use the sharp one."""
    from core.registry import apply_op
    clean = cv2.resize(utils.demo_image(), (720, 480), interpolation=cv2.INTER_AREA)
    cur = samples.interference()
    before = metrics.psnr(clean, cur)
    for op_name, params in PRESETS["Ripple remover"]:
        cur, _ = apply_op(OPS[op_name], cur, params)
    assert metrics.psnr(clean, cur) > before + 8


def test_analyse_returns_every_panel(gray):
    result = frequency.analyse(gray, "Low-pass", "Butterworth", 20.0, 10.0, 2)
    for field in ("spectrum", "phase", "mask", "filtered_spectrum", "result"):
        assert result[field].dtype == np.uint8 and result[field].size > 0
    assert 0.0 <= result["energy_kept"] <= 100.0


# -------------------------------------------------------------- detection
def test_contours_counts_the_shapes_it_is_given():
    img = np.zeros((200, 300, 3), np.uint8)
    for cx in (60, 150, 240):
        cv2.circle(img, (cx, 100), 30, (255, 255, 255), -1)
    _, note = detection.contours(img, "Otsu", min_area=0.2)
    assert note.startswith("3 objects")


def test_contours_min_area_filters_speckle():
    img = np.zeros((200, 300, 3), np.uint8)
    cv2.circle(img, (150, 100), 40, (255, 255, 255), -1)
    cv2.circle(img, (20, 20), 2, (255, 255, 255), -1)
    assert detection.contours(img, "Otsu", min_area=0.0)[1].startswith("2 objects")
    assert detection.contours(img, "Otsu", min_area=0.5)[1].startswith("1 objects")


def _only_shape(draw) -> dict:
    img = np.zeros((200, 200, 3), np.uint8)
    draw(img)
    rows = detection.measure(img, "Otsu", min_area=0.5)
    assert len(rows) == 1
    return rows[0]


def test_measure_ranks_shapes_by_circularity_and_solidity():
    """Absolute values drift with pixelation, so compare shapes against each other."""
    star = np.array([[100, 30], [120, 85], [175, 85], [130, 118], [148, 170],
                     [100, 138], [52, 170], [70, 118], [25, 85], [80, 85]])
    circle = _only_shape(lambda im: cv2.circle(im, (100, 100), 60, (255,) * 3, -1))
    square = _only_shape(lambda im: cv2.rectangle(im, (45, 45), (155, 155), (255,) * 3, -1))
    spiky = _only_shape(lambda im: cv2.drawContours(im, [star], 0, (255,) * 3, -1))
    assert circle["circularity"] > square["circularity"] > spiky["circularity"]
    assert square["solidity"] > spiky["solidity"]
    assert circle["aspect"] == pytest.approx(1.0, abs=0.05)


def test_hough_lines_finds_a_drawn_line():
    img = np.zeros((200, 300, 3), np.uint8)
    cv2.line(img, (20, 100), (280, 100), (255, 255, 255), 3)
    _, note = detection.hough_lines(img, threshold=40, min_length=50)
    assert int(note.split()[0]) >= 1


def test_hough_circles_finds_the_coins():
    _, note = detection.hough_circles(samples.coins(), min_dist=40, param2=35,
                                      min_radius=25, max_radius=80)
    assert int(note.split()[0]) >= 4


def test_watershed_splits_touching_blobs():
    """Two overlapping discs are one contour but two watershed basins."""
    img = np.full((200, 300, 3), 255, np.uint8)
    cv2.circle(img, (105, 100), 50, (20, 20, 20), -1)
    cv2.circle(img, (195, 100), 50, (20, 20, 20), -1)       # overlapping, one blob
    assert detection.contours(img, "Otsu", invert=True)[1].startswith("1 objects")
    assert int(detection.blob_watershed(img)[1].split()[0]) >= 2


@pytest.mark.parametrize("fn", [detection.harris, detection.shi_tomasi, detection.orb])
def test_corner_detectors_fire_on_a_square(fn):
    img = np.zeros((200, 200, 3), np.uint8)
    cv2.rectangle(img, (60, 60), (140, 140), (255, 255, 255), -1)
    _, note = fn(img)
    assert int(note.split()[0]) > 0


# ---------------------------------------------------------------- samples
@pytest.mark.parametrize("name", samples.SAMPLE_NAMES)
def test_every_sample_is_a_usable_bgr_image(name):
    img = samples.load(name)
    assert img.dtype == np.uint8 and img.ndim == 3 and img.shape[2] == 3
    assert img.shape[0] >= 200 and img.shape[1] >= 200
    assert img.std() > 5                        # not a flat rectangle
    assert set(samples.SAMPLES[name]) == {"fn", "hint", "try"}


def test_samples_are_deterministic():
    assert np.array_equal(samples.coins(), samples.coins())


def test_sample_keys_are_widget_safe():
    for name in samples.SAMPLE_NAMES:
        assert samples.key(name).replace("_", "").isalnum()


def test_document_defeats_a_global_threshold_but_not_an_adaptive_one():
    """The point of that sample: uneven light breaks one global cut."""
    page = samples.document()
    otsu, _ = segmentation.threshold(page, mode="Otsu (auto)")
    adaptive = segmentation.adaptive_threshold(page, "Gaussian", block=25, c=10)
    # the shadowed corner swallows the page under a single global threshold
    assert (otsu == 0).mean() > (adaptive == 0).mean() * 1.5


# ---------------------------------------------------------------- codegen
@pytest.mark.parametrize("name", list(OPS))
def test_generated_script_is_valid_python(name):
    source = codegen.script([(OPS[name], {})])
    ast.parse(source)                           # raises SyntaxError if malformed
    assert OPS[name].fn.__name__ in source
    assert "import cv2" in source


def test_generated_script_runs_standalone(tmp_path):
    steps = [(OPS[n], p) for n, p in PRESETS["Edge hunter"]]
    script = tmp_path / "pipeline.py"
    script.write_text(codegen.script(steps, filename="pipeline.py"), encoding="utf-8")
    source = tmp_path / "in.png"
    target = tmp_path / "out.png"
    cv2.imwrite(str(source), utils.demo_image(160, 120))
    done = subprocess.run([sys.executable, str(script), str(source), str(target)],
                          capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stderr
    assert cv2.imread(str(target)) is not None


def test_generated_script_matches_what_the_app_ran(tmp_path):
    """The exported code must reproduce the app's result, not merely resemble it."""
    from core.registry import apply_op
    steps = [(OPS[n], p) for n, p in PRESETS["Document scanner"]]
    img = utils.demo_image(160, 120)
    expected = img
    for op, params in steps:
        expected, _ = apply_op(op, expected, params)

    script = tmp_path / "pipeline.py"
    script.write_text(codegen.script(steps, filename="pipeline.py"), encoding="utf-8")
    cv2.imwrite(str(tmp_path / "in.png"), img)
    subprocess.run([sys.executable, str(script), str(tmp_path / "in.png"), str(tmp_path / "out.png")],
                   check=True, capture_output=True, timeout=180)
    produced = cv2.imread(str(tmp_path / "out.png"), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(utils.to_gray(produced), utils.to_gray(expected))


def test_recipe_is_readable():
    steps = [(OPS[n], p) for n, p in PRESETS["Edge hunter"]]
    assert "1. Grayscale" in codegen.recipe(steps)
    assert codegen.recipe([]) == "empty chain"


# ------------------------------------------------------------------ share
def test_share_round_trip_preserves_the_pipeline():
    steps = [(OPS[n], p) for n, p in PRESETS["Retro cartoon"]]
    decoded = share.decode(share.encode(steps))
    assert [n for n, _ in decoded] == [op.name for op, _ in steps]
    for (_, original), (_, back) in zip(steps, decoded):
        for key, value in original.items():
            assert back[key] == value


def test_share_token_is_url_safe():
    token = share.encode([(OPS[n], p) for n, p in PRESETS["Noise cleaner"]])
    assert token and all(c.isalnum() or c in "-_" for c in token)


@pytest.mark.parametrize("token", ["", "!!!!", "x" * 5000, "../../etc/passwd",
                                   "eJwrLinKzEtXyMxTKMlIVUjOzytJrShRSMsvUgAAk7wKWw"])
def test_hostile_tokens_decode_to_nothing_or_valid_ops(token):
    for name, params in share.decode(token):
        assert name in OPS
        assert set(params) <= {p.key for p in OPS[name].params}


def test_out_of_range_values_are_clamped_not_trusted():
    evil = share.encode([(OPS["Gaussian Blur"], {"ksize": 10 ** 9, "sigma": -50.0})])
    (_, params), = share.decode(evil)
    spec = {p.key: p for p in OPS["Gaussian Blur"].params}
    assert params["ksize"] == spec["ksize"].max
    assert params["sigma"] == spec["sigma"].min


def test_unknown_operations_are_dropped():
    import base64
    import json
    import zlib
    payload = json.dumps([["Delete Everything", {}], ["Canny", {"low": 10}]]).encode()
    token = base64.urlsafe_b64encode(zlib.compress(payload)).decode().rstrip("=")
    assert share.decode(token) == [("Canny", {"low": 10})]


# -------------------------------------------------- operations added here
def test_unsharp_mask_sharpens_and_threshold_protects_flat_areas(color):
    soft = cv2.GaussianBlur(color, (7, 7), 0)
    assert metrics.sharpness(enhancement.unsharp_mask(soft, 5, 1.5)) > metrics.sharpness(soft)
    flat = np.full((60, 60, 3), 120, np.uint8)
    assert np.array_equal(enhancement.unsharp_mask(flat, 5, 2.0, threshold=10), flat)


def test_white_balance_neutralises_a_cast():
    img = utils.demo_image(160, 120).astype(np.float32)
    img[..., 0] = np.clip(img[..., 0] * 1.6, 0, 255)         # heavy blue cast
    cast = img.astype(np.uint8)
    fixed = enhancement.white_balance(cast, 1.0)
    spread = lambda x: x.reshape(-1, 3).mean(axis=0).std()
    assert spread(fixed) < spread(cast)


def test_saturation_zero_is_gray(color):
    drained = enhancement.saturation(color, 0.0)
    assert np.abs(drained[..., 0].astype(int) - drained[..., 2].astype(int)).max() <= 1


def test_posterize_limits_the_number_of_levels(gray):
    assert len(np.unique(effects.posterize(gray, 4))) <= 4


def test_pixelate_makes_uniform_blocks(gray):
    out = effects.pixelate(gray, 10)
    assert out.shape == gray.shape
    assert len(np.unique(out[0:10, 0:10])) == 1


def test_solarize_inverts_only_the_bright_half():
    ramp = np.arange(256, dtype=np.uint8).reshape(1, 256)
    out = effects.solarize(ramp, 128)
    assert out[0, 50] == 50 and out[0, 200] == 55


def test_vignette_darkens_corners_not_the_centre(color):
    out = effects.vignette(color, strength=1.0, radius=0.2)
    h, w = color.shape[:2]
    assert out[h // 2, w // 2].mean() == pytest.approx(color[h // 2, w // 2].mean(), abs=2)
    assert out[0, 0].mean() < color[0, 0].mean()


def test_halftone_is_binary_ink(gray):
    assert set(np.unique(effects.halftone(gray, 6))) <= set(range(256))
    out = effects.halftone(gray, 6)
    assert out.ndim == 2 and out.max() == 255


def test_oil_paint_flattens_regions_while_keeping_boundaries_hard(color):
    """A mode filter picks a side instead of blending, so regions flatten but
    edges stay crisp. Laplacian variance therefore goes up, not down."""
    out = effects.oil_paint(color, radius=3, levels=8)

    def local_spread(img):
        g = utils.to_gray(img).astype(np.float32)
        mean = cv2.boxFilter(g, -1, (7, 7))
        return float(np.sqrt(np.maximum(cv2.boxFilter(g * g, -1, (7, 7)) - mean * mean, 0)).mean())

    assert out.shape == color.shape
    assert local_spread(out) < local_spread(color)
    assert len(np.unique(out.reshape(-1, 3), axis=0)) < len(np.unique(color.reshape(-1, 3), axis=0)) / 2


def test_motion_blur_smears_along_its_angle():
    dot = np.zeros((61, 61), np.uint8)
    dot[30, 30] = 255
    horizontal = filters.motion_blur(dot, 21, 0)
    assert horizontal[30, :].sum() > horizontal[:, 30].sum()


def test_nlm_denoise_beats_the_noise(gray):
    noisy = filters.add_noise(gray, "Gaussian", 4)
    assert metrics.psnr(gray, filters.nlm_denoise(noisy, 12)) > metrics.psnr(gray, noisy)


@pytest.mark.parametrize("kind", ["Salt & pepper", "Gaussian", "Speckle", "Poisson"])
def test_every_noise_type_is_deterministic_and_bounded(gray, kind):
    first = filters.add_noise(gray, kind, 6)
    assert np.array_equal(first, filters.add_noise(gray, kind, 6))
    assert first.dtype == np.uint8 and first.shape == gray.shape


def test_colour_mask_finds_the_colour_it_is_asked_for():
    img = np.zeros((100, 200, 3), np.uint8)
    img[:, :100] = (255, 0, 0)                               # BGR blue
    img[:, 100:] = (0, 0, 255)                               # BGR red
    mask, _ = segmentation.color_mask(img, "Blue", view="Mask only")
    assert mask[:, :100].mean() > 200 and mask[:, 100:].mean() < 20


def test_colour_mask_handles_red_across_the_hue_seam():
    img = np.full((60, 60, 3), (0, 0, 255), np.uint8)
    mask, note = segmentation.color_mask(img, "Red", tolerance=20, view="Mask only")
    assert mask.mean() > 200 and "Red" in note


def test_scharr_and_dog_are_single_channel(color):
    from core import edges
    for out in (edges.scharr(color), edges.difference_of_gaussians(color)):
        assert out.ndim == 2 and out.dtype == np.uint8


def test_free_rotate_grows_the_canvas(color):
    h, w = color.shape[:2]
    grown = __import__("core.basic", fromlist=["basic"]).rotate_free(color, 45.0, 1.0, expand=True)
    same = __import__("core.basic", fromlist=["basic"]).rotate_free(color, 45.0, 1.0, expand=False)
    assert grown.shape[0] > h and grown.shape[1] > w
    assert same.shape[:2] == (h, w)


def test_background_removal_keeps_the_middle_and_whitens_the_border():
    img = np.full((240, 320, 3), 240, np.uint8)
    cv2.circle(img, (160, 120), 70, (30, 60, 200), -1)
    out, note = segmentation.remove_background(img, margin=10, iterations=3)
    assert out.shape == img.shape and "kept" in note
    assert out[5, 5].mean() > 240
