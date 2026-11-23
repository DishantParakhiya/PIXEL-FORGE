"""Tests for the pure image-processing core (no Streamlit involved)."""
import io

import cv2
import numpy as np
import pytest
from PIL import Image

from core import basic, edges, enhancement, filters, histograms, morphology, scratch, segmentation, utils
from core.registry import OPS, PRESETS, apply_op


@pytest.fixture(scope="module")
def color():
    return utils.demo_image(240, 160)


@pytest.fixture(scope="module")
def gray(color):
    return utils.to_gray(color)


# ----------------------------------------------------------------- utils
def _png_bytes(arr: np.ndarray, mode="RGB", fmt="PNG") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, fmt)
    return buf.getvalue()


def test_decode_png_roundtrip_is_bgr():
    rgb = np.zeros((10, 20, 3), np.uint8)
    rgb[..., 0] = 255                                   # pure red in RGB
    bgr = utils.decode_image(_png_bytes(rgb))
    assert bgr.shape == (10, 20, 3)
    assert bgr[0, 0].tolist() == [0, 0, 255]            # red lives in the last BGR slot


def test_decode_flattens_transparency_on_white():
    rgba = np.zeros((4, 4, 4), np.uint8)                # fully transparent
    bgr = utils.decode_image(_png_bytes(rgba, "RGBA"))
    assert bgr.min() == 255


@pytest.mark.parametrize("data", [b"", b"not an image", b"\x89PNG\r\n\x1a\n garbage"])
def test_decode_rejects_bad_files(data):
    with pytest.raises(ValueError):
        utils.decode_image(data)


def test_decode_rejects_unsupported_format():
    with pytest.raises(ValueError, match="Unsupported"):
        utils.decode_image(_png_bytes(np.zeros((4, 4, 3), np.uint8), fmt="BMP"))


def test_odd_and_preview_and_png(color):
    assert [utils.odd(k) for k in (0, 1, 2, 4, 6)] == [1, 1, 3, 5, 7]
    assert utils.odd(2, 3) == 3
    small = utils.make_preview(color, 100)
    assert small.shape[1] == 100 and color.shape[1] == 240      # original untouched
    assert utils.make_preview(color, 1000).shape == color.shape  # never upscales
    decoded = cv2.imdecode(np.frombuffer(utils.encode_png(color), np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(decoded, color)


def test_image_info(color):
    info = utils.image_info(color, "x.png")
    assert (info["width"], info["height"], info["channels"]) == (240, 160, 3)


# ----------------------------------------------------------------- basic
def test_resize_keeps_aspect(color):
    out = basic.resize(color, width=120, keep_aspect=True)
    assert out.shape[:2] == (80, 120)


def test_rotate_flip_crop(color):
    assert basic.rotate(color, "90").shape[:2] == (240, 160)
    assert np.array_equal(basic.rotate(basic.rotate(color, "180"), "180"), color)
    assert np.array_equal(basic.flip(basic.flip(color, "Horizontal"), "Horizontal"), color)
    assert basic.crop(color, 0, 0, 50, 50).shape[:2] == (80, 120)
    assert basic.crop(color, 99, 99, 100, 100).size > 0          # never empty


def test_color_space_montage(color):
    assert basic.color_space(color, "HSV").shape == (160, 720, 3)


# ----------------------------------------------------------- enhancement
def test_brightness_saturates(color):
    assert enhancement.brightness_contrast(color, 200, 1.0).max() == 255
    assert np.array_equal(enhancement.brightness_contrast(color, 0, 1.0), color)


def test_equalize_widens_range():
    dull = np.random.default_rng(0).integers(100, 140, (64, 64), dtype=np.uint8)
    out = enhancement.equalize(dull)
    assert int(out.max()) - int(out.min()) > int(dull.max()) - int(dull.min())


def test_gamma_identity_and_direction(gray):
    assert np.array_equal(enhancement.gamma(gray, 1.0), gray)
    assert enhancement.gamma(gray, 2.0).mean() > gray.mean()


# --------------------------------------------------------------- filters
def test_even_kernel_is_made_odd(color):
    assert filters.gaussian_blur(color, 4).shape == color.shape
    assert filters.median_blur(color, 4).shape == color.shape


def test_median_removes_salt_and_pepper(gray):
    noisy = filters.add_noise(gray, "Salt & pepper", 10)
    clean = filters.median_blur(noisy, 5)
    assert cv2.PSNR(gray, clean) > cv2.PSNR(gray, noisy)


def test_noise_is_deterministic(gray):
    assert np.array_equal(filters.add_noise(gray, "Gaussian", 5), filters.add_noise(gray, "Gaussian", 5))


# ----------------------------------------------------------------- edges
def test_edge_outputs_are_single_channel_uint8(color):
    for out in (edges.canny(color), edges.sobel(color), edges.laplacian(color)):
        assert out.ndim == 2 and out.dtype == np.uint8


def test_canny_orders_thresholds(gray):
    assert np.array_equal(edges.canny(gray, 200, 50), edges.canny(gray, 50, 200))


def test_sobel_finds_vertical_edge():
    img = np.zeros((20, 20), np.uint8)
    img[:, 10:] = 255
    gx = edges.sobel(img, 3, "X (vertical edges)")
    gy = edges.sobel(img, 3, "Y (horizontal edges)")
    assert gx.max() == 255 and gy.max() == 0


# ---------------------------------------------------------- segmentation
def test_threshold_modes(gray):
    out, note = segmentation.threshold(gray, 100, "Binary")
    assert set(np.unique(out)) <= {0, 255} and "100" in note
    out, note = segmentation.threshold(gray, mode="Otsu (auto)")
    assert set(np.unique(out)) <= {0, 255} and "Otsu" in note


def test_adaptive_validates_block(gray):
    assert segmentation.adaptive_threshold(gray, "Mean", block=4).shape == gray.shape


def test_kmeans_limits_colors(color):
    out, _ = segmentation.kmeans_segment(color, 3)
    assert len(np.unique(out.reshape(-1, 3), axis=0)) <= 3


# ------------------------------------------------------------ morphology
def test_opening_removes_speck_closing_fills_hole():
    img = np.zeros((40, 40), np.uint8)
    img[10:30, 10:30] = 255
    speck = img.copy()
    speck[2, 2] = 255
    opened, _ = morphology.morph(speck, "Opening", 3, binarize="None")
    assert opened[2, 2] == 0 and opened[15, 15] == 255
    hole = img.copy()
    hole[20, 20] = 0
    closed, _ = morphology.morph(hole, "Closing", 3, binarize="None")
    assert closed[20, 20] == 255


def test_morph_binarizes_first(color):
    out, note = morphology.morph(color, "Erosion", 3, binarize="Otsu")
    assert set(np.unique(out)) <= {0, 255} and "Otsu" in note


# ------------------------------------------------------------ histograms
def test_histogram_counts_every_pixel(color, gray):
    assert histograms.gray_histogram(gray).sum() == gray.size
    for h in histograms.channel_histograms(color).values():
        assert h.sum() == gray.size
    assert histograms.cdf(histograms.gray_histogram(gray))[-1] == pytest.approx(1.0)
    assert histograms.stats(np.zeros((8, 8), np.uint8))["entropy"] == 0


# ------------------------------------------------- from-scratch vs OpenCV
@pytest.mark.parametrize("name", scratch.KERNEL_NAMES)
def test_scratch_conv_matches_opencv(gray, name):
    kernel = scratch.named_kernel(name, 5, 1.2)
    ref = cv2.filter2D(gray, cv2.CV_64F, kernel, borderType=cv2.BORDER_REFLECT_101)
    assert np.abs(scratch.conv2d(gray, kernel) - ref).max() < 1e-6


def test_scratch_equalize_matches_opencv(gray):
    assert np.abs(scratch.equalize(gray).astype(int) - cv2.equalizeHist(gray).astype(int)).max() <= 1


def test_scratch_equalize_flat_image_is_identity():
    flat = np.full((8, 8), 90, np.uint8)
    assert np.array_equal(scratch.equalize(flat), flat)


def test_scratch_otsu_matches_opencv(gray):
    t_cv, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t_mine, _ = scratch.otsu_threshold(gray)
    assert abs(t_mine - int(t_cv)) <= 1


# -------------------------------------------------------------- registry
@pytest.mark.parametrize("name", list(OPS))
def test_every_op_runs_on_color_gray_and_odd_sizes(name):
    op = OPS[name]
    for img in (utils.demo_image(120, 80), utils.to_gray(utils.demo_image(120, 80)),
                utils.demo_image(120, 80)[:33, :47].copy()):
        out, _ = apply_op(op, img)
        assert out.dtype == np.uint8 and out.ndim in (2, 3) and out.size > 0


def test_presets_chain_end_to_end(color):
    for steps in PRESETS.values():
        cur = color
        for op_name, params in steps:
            assert set(params) <= {p.key for p in OPS[op_name].params}
            cur, _ = apply_op(OPS[op_name], cur, params)
        assert cur.size > 0


def test_ops_never_modify_their_input(color):
    snapshot = color.copy()
    for op in OPS.values():
        apply_op(op, color)
    assert np.array_equal(color, snapshot)
