"""PixelForge - a computer vision darkroom (Streamlit entry point).

Run with:  streamlit run app.py

Modes
  Lab           one algorithm at a time on the original image
  Forge Chain   stack algorithms; every stage is a frame on a film strip
  Arena         run competing algorithms on the same image
  Fourier       the frequency domain, with the spectrum and the mask on show
  From Scratch  NumPy implementations checked against OpenCV
  Codex         the maths behind every operation
"""
from __future__ import annotations

import inspect
import re
import time

import cv2
import numpy as np
import streamlit as st

from core import codegen, detection, frequency, metrics, samples, scratch, share, utils
from core.registry import (ALL_OP_LABELS, CATEGORIES, LABEL_TO_OP, OP_NUMBER, OPS, PRESETS,
                           apply_op, ops_in, params_summary)
from ui import components as C
from ui import theme

st.set_page_config(page_title="PixelForge - computer vision darkroom", page_icon="◈",
                   layout="wide", initial_sidebar_state="auto",   # collapsed on phones
                   menu_items={"About": "PixelForge: a classical computer vision darkroom. "
                                        "No neural networks, no cloud, no stored uploads."})

MODES = ["Lab", "Forge Chain", "Arena", "Fourier", "From Scratch", "Codex"]
MODE_ICONS = {"Lab": "◉", "Forge Chain": "⛓", "Arena": "⚔", "Fourier": "🌀",
              "From Scratch": "✎", "Codex": "✦"}
ICONS = dict(CATEGORIES)
EXPORT_FORMATS = list(utils.FORMATS)


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
def init_state() -> None:
    defaults = {"orig": None, "preview": None, "name": "", "last_upload": None, "upload_error": "",
                "nonce": 0, "chain": [], "next_id": 1, "shared_in": False, "last_token": ""}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def set_image(img: np.ndarray, name: str) -> None:
    ss = st.session_state
    ss.orig = img                                   # never modified after this point
    ss.preview = utils.make_preview(img)            # all live processing uses this copy
    ss.name = name


def reset_all() -> None:
    st.session_state.nonce += 1                     # fresh widget keys -> default parameters
    st.session_state.chain = []


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


# --------------------------------------------------------------------------- #
# Cached processing
#
# Streamlit reruns the whole script on every widget change, so without a cache
# a 900 ms operation runs again each time an unrelated slider moves. The
# measured duration is cached alongside the image: it is the real cost of the
# first run, and reporting it unchanged keeps the number stable instead of
# collapsing to 0 ms on a cache hit.
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False, max_entries=64)
def run_op(op_name: str, img: np.ndarray, params: tuple):
    op = OPS[op_name]
    start = time.perf_counter()
    out, note = apply_op(op, img, dict(params))
    return out, note, (time.perf_counter() - start) * 1000


def timed(op, img, params):
    return run_op(op.name, img, tuple(sorted(params.items())))


def recipe_key(steps: list[tuple]) -> tuple:
    return tuple((op.name, tuple(sorted(params.items()))) for op, params in steps)


@st.cache_data(show_spinner=False, max_entries=8)
def run_full(recipe: tuple, img: np.ndarray) -> np.ndarray:
    """Full-resolution render. Cached because it is slow and the toggle survives reruns."""
    out = img
    for op_name, params in recipe:
        out = apply_op(OPS[op_name], out, dict(params))[0]
    return out


@st.cache_data(show_spinner=False, max_entries=16)
def sample_image(name: str) -> np.ndarray:
    return samples.load(name)


@st.cache_data(show_spinner=False, max_entries=16)
def sample_thumb(name: str) -> str:
    return utils.to_data_uri(utils.make_preview(samples.load(name), 420), 80)


# --------------------------------------------------------------------------- #
# Sidebar and landing
# --------------------------------------------------------------------------- #
def sidebar() -> None:
    ss = st.session_state
    with st.sidebar:
        st.markdown(theme.logo_html(), unsafe_allow_html=True)
        upload = st.file_uploader("Upload a JPG or PNG", type=["jpg", "jpeg", "png"])
        if upload is None:
            ss.last_upload, ss.upload_error = None, ""
        else:
            sig = f"{upload.name}:{upload.size}"
            if sig != ss.last_upload:
                ss.last_upload = sig
                try:
                    set_image(utils.decode_image(upload.getvalue()), upload.name)
                    ss.upload_error = ""
                except ValueError as exc:
                    ss.upload_error = str(exc)
        if ss.upload_error:
            st.error(ss.upload_error)

        with st.expander("Use the camera"):
            shot = st.camera_input("Take a photo", label_visibility="collapsed")
            if shot is not None:
                sig = f"camera:{len(shot.getvalue())}"
                if sig != ss.last_upload:
                    ss.last_upload = sig
                    try:
                        set_image(utils.decode_image(shot.getvalue()), "camera.png")
                    except ValueError as exc:
                        ss.upload_error = str(exc)

        pick = st.selectbox("Or load a sample", samples.SAMPLE_NAMES, key="side_sample")
        c1, c2 = st.columns(2)
        if c1.button("Load", width="stretch", help="Load the selected sample image"):
            set_image(sample_image(pick), samples.filename(pick))
        c2.button("Reset", on_click=reset_all, width="stretch",
                  help="Clear the chain and put every slider back to its default")

        if ss.orig is not None:
            st.markdown(theme.props_html(utils.image_info(ss.orig, ss.name)), unsafe_allow_html=True)
            st.caption(f"Live preview runs at {utils.PREVIEW_WIDTH}px wide. The original is never modified, "
                       "and exports can use full resolution.")


@st.cache_data(show_spinner=False)
def hero_strip() -> str:
    """A real filmstrip of the demo image going through four algorithms."""
    img = utils.demo_image()
    stages = [("Original", img, "720 x 480")]
    chain = [("Grayscale", "Grayscale", {}),
             ("Gaussian Blur", "Gaussian blur", {"ksize": 7}),
             ("Canny", "Canny edges", {"low": 40, "high": 120}),
             ("Morphology", "Closing", {"operation": "Closing", "ksize": 5, "binarize": "None"})]
    cur = img
    for op_name, label, params in chain:
        cur, _ = apply_op(OPS[op_name], cur, params)
        stages.append((label, cur, op_name))
    packed = [(label, utils.to_data_uri(utils.make_preview(im, 300), 88), sub) for label, im, sub in stages]
    return theme.frames_html(packed, "strip")


FEATURES = [
    ("Mode", "Lab", "One algorithm at a time, always on the untouched original. Drag a slider and "
                    "watch the reveal, the delta map and the similarity score move with it."),
    ("Mode", "Forge Chain", "Stack operations into a pipeline. Reorder them, inspect any stage, then "
                            "export the whole thing as a Python script that runs without PixelForge."),
    ("Mode", "Arena", "Put rival algorithms on the same image and score them. Which denoiser actually "
                      "wins on salt-and-pepper noise? The PSNR column decides, not the vibes."),
    ("Mode", "Fourier", "See the spectrum, draw a mask on it, and watch the image change. Kill periodic "
                        "interference that no blur can touch."),
    ("Mode", "From Scratch", "Convolution, equalization and Otsu written in bare NumPy and diffed "
                             "against OpenCV, so you can prove you know what is underneath."),
    ("Mode", "Codex", "Every operation with its parameters and the maths behind it, in one page."),
]


def sample_gallery(columns: int = 4) -> None:
    """Clickable starting points, so a first visit needs no upload."""
    names = samples.SAMPLE_NAMES
    for row_start in range(0, len(names), columns):
        row = names[row_start:row_start + columns]
        for column, name in zip(st.columns(columns), row):
            meta = samples.SAMPLES[name]
            with column:
                st.markdown(theme.thumb_html(sample_thumb(name), name, meta["hint"], meta["try"]),
                            unsafe_allow_html=True)
                if st.button("Open", key=f"samp_{samples.key(name)}", width="stretch"):
                    set_image(sample_image(name), samples.filename(name))
                    st.rerun()


FOURIER_DEFAULTS = {"fq_band": "Low-pass", "fq_profile": "Gaussian", "fq_cut": 20.0,
                    "fq_width": 10.0, "fq_order": 2}
# The settings that make the Interference sample's ripple vanish on first click.
FOURIER_DEMO = {"fq_band": "Band-stop", "fq_profile": "Ideal", "fq_cut": 37.0, "fq_width": 4.0}


def open_sample(name: str, mode: str | None = None, preset: dict | None = None) -> None:
    """Load a sample and optionally jump straight to a mode with its controls set."""
    set_image(sample_image(name), samples.filename(name))
    if mode:
        st.session_state["mode"] = mode
    for key, value in (preset or {}).items():
        st.session_state[key] = value


@st.cache_data(show_spinner=False)
def hero_prints() -> str:
    """Three real results, one from each corner of the catalogue, back to front."""
    spectrum = frequency.log_magnitude(frequency.forward(utils.to_gray(samples.interference())))
    coins = apply_op(OPS["Contours"], samples.coins(),
                     {"draw": "Bounding boxes", "label": False, "min_area": 0.3})[0]
    cartoon = apply_op(OPS["Cartoon"], utils.demo_image(), {"levels": 7, "edge_block": 9})[0]
    return theme.prints_html([
        (utils.to_data_uri(utils.make_preview(spectrum, 460), 86), "Fourier spectrum", "frequency"),
        (utils.to_data_uri(utils.make_preview(coins, 460), 86), "Contours", "detect"),
        (utils.to_data_uri(utils.make_preview(cartoon, 460), 86), "Cartoon", "effects"),
    ])


def landing() -> None:
    left, right = st.columns([1.1, 1], gap="large", vertical_alignment="center")
    with left:
        st.markdown(theme.hero_html(len(OPS), len(MODES)), unsafe_allow_html=True)
        c1, c2, _ = st.columns([1, 1.35, 0.3])
        c1.button("Open a sample", type="primary", width="stretch", key="cta_open",
                  on_click=open_sample, args=("Studio scene",))
        c2.button("Try the Fourier demo", width="stretch", key="cta_fourier",
                  on_click=open_sample, args=("Interference", "Fourier", FOURIER_DEMO),
                  help="Loads an image ruined by a ripple, then removes it in the frequency domain")
    with right:
        st.markdown(hero_prints(), unsafe_allow_html=True)
    st.markdown(hero_strip(), unsafe_allow_html=True)
    st.caption("That strip was made by PixelForge: original, grayscale, Gaussian blur, Canny edges, "
               "morphological closing.")
    st.markdown(theme.ribbon_html([
        ("operations", len(OPS)), ("categories", len(CATEGORIES)), ("modes", len(MODES)),
        ("presets", len(PRESETS)), ("uploads stored", "0"), ("neural nets", "0"),
    ]), unsafe_allow_html=True)

    if st.session_state.chain:
        st.markdown("<div class='note'>A shared recipe is loaded and waiting. Pick an image below, "
                    "then open <b>Forge Chain</b> to see it run.</div>", unsafe_allow_html=True)

    st.markdown("### Start with a sample")
    st.caption("Every sample is drawn in code, not downloaded. Each one is built to make a different "
               "family of algorithms obviously succeed or fail.")
    sample_gallery()

    st.markdown("### What is inside")
    st.markdown(theme.cards_html(FEATURES), unsafe_allow_html=True)
    st.markdown("<div class='note'>Or upload your own JPG or PNG from the sidebar. Everything runs on "
                "the machine serving this page, with no database, no GPU and no stored uploads.</div>",
                unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Export controls (shared by Lab and Forge Chain)
# --------------------------------------------------------------------------- #
def export_controls(preview_result: np.ndarray, steps: list[tuple], stem: str, key: str) -> None:
    """Format picker, optional full-resolution render, and the download button."""
    c1, c2 = st.columns([1, 2])
    fmt = c1.selectbox("Format", EXPORT_FORMATS, key=f"{key}_fmt")
    full = c2.toggle("Export at full resolution", key=f"{key}_full",
                     help="Pixel-based parameters such as kernel size are applied as-is at full "
                          "size, so a 5px blur covers less of a large image.")
    if full:
        with st.spinner("Processing the full-resolution image..."):
            image = run_full(recipe_key(steps), st.session_state.orig)
    else:
        image = preview_result
    data, extension, mime = utils.encode_image(image, fmt)
    size = f"{len(data) / 1024:.0f} KB" if len(data) < 1_048_576 else f"{len(data) / 1_048_576:.1f} MB"
    st.download_button(f"Download {fmt}  ({size})", data, file_name=f"pixelforge_{stem}{extension}",
                       mime=mime, key=f"{key}_dl")


# --------------------------------------------------------------------------- #
# Mode 1: Lab
# --------------------------------------------------------------------------- #
def lab() -> None:
    ss = st.session_state
    cat = st.radio("Category", [c for c, _ in CATEGORIES], horizontal=True, label_visibility="collapsed",
                   key="lab_cat", format_func=lambda c: f"{ICONS[c]} {c}")
    left, right = st.columns([1, 2.1], gap="large")

    with left:
        st.markdown("<div class='label'>Algorithm</div>", unsafe_allow_html=True)
        op = OPS[st.selectbox("Algorithm", [o.name for o in ops_in(cat)], key=f"lab_op_{cat}",
                              label_visibility="collapsed")]
        st.caption(op.blurb)
        params = C.render_params(op, f"lab{ss.nonce}_{op.name}")
        st.markdown("<div class='label'>View</div>", unsafe_allow_html=True)
        view = st.radio("View", ["Reveal", "Side by side", "Delta map"], horizontal=True,
                        label_visibility="collapsed", key="lab_view")
        with st.expander("Under the hood"):
            st.markdown(op.theory)

    try:
        out, note, ms = timed(op, ss.preview, params)
    except Exception as exc:                        # keep the app alive on any bad input
        st.error(f"{op.name} failed: {exc}")
        return

    with right:
        C.compare(ss.preview, out, view)
        oh, ow = out.shape[:2]
        fields = [("op", op.name), ("out", f"{ow}x{oh}"), ("time", f"{ms:.1f} ms")]
        fields.append(("result", note) if note else ("params", params_summary(op, params)))
        st.markdown(theme.edge_html(f"{OP_NUMBER[op.name]:02d}A", fields), unsafe_allow_html=True)
        if note:
            st.caption(f"Parameters: {params_summary(op, params)}")

        C.scorecard(ss.preview, out)

        if op.name == "Contours":
            with st.expander("Measurements for every object found"):
                C.metrics_table(detection.measure(ss.preview, params.get("method", "Otsu"),
                                                  params.get("min_area", 0.2),
                                                  params.get("invert", False)),
                                "Circularity is 1.0 for a perfect circle. Solidity is the area divided "
                                "by the area of its convex hull, so a star scores low and a blob high.")

        if st.toggle("Show histograms", key="lab_hist"):
            C.histogram_panel(ss.preview, out)
            C.cdf_figure(ss.preview, out)

        C.code_panel(codegen.script([(op, params)], f"{op.name} - generated by PixelForge",
                                    f"pixelforge_{slug(op.name)}.py"),
                     f"pixelforge_{slug(op.name)}.py",
                     "The function below is the exact source PixelForge just ran on your image.")

        export_controls(out, [(op, params)], slug(op.name), "lab")


# --------------------------------------------------------------------------- #
# Mode 2: Forge Chain
# --------------------------------------------------------------------------- #
def add_stage(op_name: str) -> None:
    ss = st.session_state
    ss.chain.append({"id": ss.next_id, "op": op_name})
    ss.next_id += 1


def add_selected() -> None:
    add_stage(LABEL_TO_OP[st.session_state.chain_pick])


def move_stage(i: int, delta: int) -> None:
    chain = st.session_state.chain
    j = i + delta
    if 0 <= j < len(chain):
        chain[i], chain[j] = chain[j], chain[i]


def remove_stage(i: int) -> None:
    st.session_state.chain.pop(i)


def install_chain(steps: list[tuple[str, dict]]) -> None:
    """Replace the chain, seeding each stage's widgets with its parameters."""
    ss = st.session_state
    ss.chain = []
    for op_name, params in steps:
        stage_id = ss.next_id
        ss.next_id += 1
        ss.chain.append({"id": stage_id, "op": op_name})
        for key, value in params.items():
            ss[f"ch{stage_id}_{key}"] = value


def load_preset() -> None:
    install_chain(PRESETS[st.session_state.chain_preset])


def clear_chain() -> None:
    st.session_state.chain = []


def adopt_shared_chain() -> None:
    """A ``?chain=`` token in the URL becomes the starting pipeline, once."""
    ss = st.session_state
    if ss.shared_in:
        return
    ss.shared_in = True
    token = st.query_params.get("chain", "")
    steps = share.decode(token) if token else []
    if steps:
        install_chain(steps)


def sync_share_url(steps: list[tuple]) -> str:
    """Keep ``?chain=`` in step with the pipeline, so the address bar is the share link."""
    token = share.encode(steps)
    if st.query_params.get("chain", "") != token:
        st.query_params["chain"] = token
    return token


def chain_tab() -> None:
    ss = st.session_state
    c1, c2, c3, c4, c5 = st.columns([2.6, 1, 2.6, 1.25, 0.9])
    c1.selectbox("Add a stage", ALL_OP_LABELS, key="chain_pick", label_visibility="collapsed")
    c2.button("Add stage", on_click=add_selected, width="stretch")
    c3.selectbox("Preset", list(PRESETS), key="chain_preset", label_visibility="collapsed")
    c4.button("Load preset", on_click=load_preset, width="stretch")
    c5.button("Clear", on_click=clear_chain, width="stretch")

    film = st.container()
    if not ss.chain:
        with film:
            st.markdown("<div class='note'>The chain is empty. Add a stage, or load a preset such as "
                        "<b>Edge hunter</b>, <b>Ripple remover</b> or <b>Low-light rescue</b>. Each stage "
                        "receives the output of the stage before it.</div>", unsafe_allow_html=True)
        return

    left, right = st.columns([1, 2], gap="large")
    stages = [("Original", ss.preview, "input", 0.0, "")]
    steps = []
    cur = ss.preview

    with left:
        for i, stage in enumerate(ss.chain):
            op = OPS[stage["op"]]
            with st.container(border=True):
                h1, h2, h3, h4 = st.columns([5, 1, 1, 1])
                h1.markdown(f"**{i + 1}. {op.name}**")
                h2.button("▲", key=f"stage_up_{stage['id']}", on_click=move_stage, args=(i, -1),
                          disabled=i == 0, help="Move up")
                h3.button("▼", key=f"stage_dn_{stage['id']}", on_click=move_stage, args=(i, 1),
                          disabled=i == len(ss.chain) - 1, help="Move down")
                h4.button("✕", key=f"stage_rm_{stage['id']}", on_click=remove_stage, args=(i,),
                          help="Remove this stage")
                params = C.render_params(op, f"ch{stage['id']}")
            steps.append((op, params))
            try:
                cur, note, ms = timed(op, cur, params)
            except Exception as exc:
                st.error(f"{op.name} failed: {exc}")
                ms, note = 0.0, "failed"
            stages.append((f"{i + 1}. {op.name}", cur, f"{ms:.1f} ms", ms, note))

    with film:
        C.frames([(label, img, sub) for label, img, sub, *_ in stages], layout="strip", thumb=300)

    with right:
        labels = [s[0] for s in stages]
        selected = st.select_slider("Inspect stage", options=labels, value=labels[-1], key="chain_sel")
        idx = labels.index(selected)
        baseline = st.radio("Compare against", ["Original", "Previous stage"], horizontal=True, key="chain_base")
        view = st.radio("View", ["Reveal", "Side by side", "Delta map"], horizontal=True, key="chain_view")
        base_img = stages[0][1] if (baseline == "Original" or idx == 0) else stages[idx - 1][1]
        C.compare(base_img, stages[idx][1], view)

        total_ms = sum(s[3] for s in stages[1:])
        fh, fw = stages[-1][1].shape[:2]
        st.markdown(theme.edge_html(f"{len(ss.chain):02d}A", [
            ("stages", len(ss.chain)), ("total", f"{total_ms:.1f} ms"), ("out", f"{fw}x{fh}"),
            ("inspecting", selected)]), unsafe_allow_html=True)
        C.scorecard(ss.preview, stages[-1][1])

        token = sync_share_url(steps)
        with st.expander("Share this pipeline"):
            st.caption("The address bar already holds this recipe. Copy it, or copy the link below: "
                       "opening it rebuilds every stage and every slider.")
            st.code(f"?chain={token}", language="text")
            st.caption(f"{len(token)} characters. The recipe travels in the URL; your image never does.")

        with st.expander("Recipe (for your report)"):
            st.code(codegen.recipe(steps), language="text")

        C.code_panel(codegen.script(steps, "PixelForge pipeline", "pixelforge_pipeline.py"),
                     "pixelforge_pipeline.py",
                     "Every function below is copied straight out of PixelForge's core, so this script "
                     "reproduces the pipeline exactly, with nothing but OpenCV and NumPy installed.")

        export_controls(stages[-1][1], steps, "chain", "chain")


# --------------------------------------------------------------------------- #
# Mode 3: Arena
# --------------------------------------------------------------------------- #
def psnr_text(clean: np.ndarray, result: np.ndarray) -> tuple[float, str]:
    value = float(cv2.PSNR(clean, result))
    return value, ("identical" if np.isinf(value) else f"PSNR {value:.1f} dB")


def arena() -> None:
    ss = st.session_state
    src = utils.make_preview(ss.orig, 520)
    kind = st.radio("Shootout", ["Filters", "Edges", "Thresholds", "Morphology", "Enhancement"],
                    horizontal=True, label_visibility="collapsed", key="arena_kind")

    if kind == "Filters":
        c1, c2, c3, c4 = st.columns(4)
        inject = c1.toggle("Inject noise", value=True, key="ar_inject")
        noise_kind = c2.selectbox("Noise type", ["Salt & pepper", "Gaussian", "Speckle", "Poisson"], key="ar_nk")
        amount = c3.slider("Noise amount", 1.0, 30.0, 6.0, key="ar_amt")
        k = c4.slider("Kernel size", 3, 15, 5, 2, key="ar_k")
        noisy = apply_op(OPS["Add Noise"], src, {"kind": noise_kind, "amount": amount})[0] if inject else src
        runs = [("Gaussian", "Gaussian Blur", {"ksize": k, "sigma": 0.0}),
                ("Median", "Median Blur", {"ksize": k}),
                ("Bilateral", "Bilateral Filter", {"d": k, "sigma_color": 75, "sigma_space": 75}),
                ("Average", "Average Blur", {"ksize": k}),
                ("Non-local means", "Non-local Means", {"strength": 10.0, "template": 7, "search": 21})]
        items, scores = [("Clean source" if not inject else "Noisy input", noisy,
                          "no noise" if not inject else f"{noise_kind} {amount:g}")], []
        for label, op_name, params in runs:
            out, _, ms = timed(OPS[op_name], noisy, params)
            score, text = psnr_text(src, out)
            scores.append(score)
            items.append((label, out, f"{ms:.0f} ms  {text}  SSIM {metrics.ssim(src, out):.3f}"))
        C.frames(items, layout="sheet", thumb=420, best=1 + int(np.argmax(scores)))
        st.caption("PSNR compares each result with the clean source: higher means closer. Median wins "
                   "salt-and-pepper outright, because an outlier pixel can never be the median. Switch to "
                   "Gaussian, speckle or Poisson noise and the edge-aware filters take over: bilateral and "
                   "non-local means trade the lead, and non-local means costs about a hundred times longer.")

    elif kind == "Edges":
        c1, c2, c3, c4 = st.columns(4)
        lo = c1.slider("Canny lower", 0, 300, 70, key="ar_lo")
        hi = c2.slider("Canny upper", 0, 400, 150, key="ar_hi")
        sk = c3.slider("Sobel kernel", 1, 7, 3, 2, key="ar_sk")
        lk = c4.slider("Laplacian kernel", 1, 7, 3, 2, key="ar_lk")
        runs = [("Canny", "Canny", {"low": lo, "high": hi}), ("Sobel", "Sobel", {"ksize": sk}),
                ("Scharr", "Scharr", {"direction": "Both"}),
                ("Laplacian", "Laplacian", {"ksize": lk}),
                ("Difference of Gaussians", "Difference of Gaussians", {"sigma": 1.0, "ratio": 1.6, "boost": 2.0})]
        items = [("Original", src, "input")]
        for label, op_name, params in runs:
            out, _, ms = timed(OPS[op_name], src, params)
            items.append((label, out, f"{ms:.0f} ms  edge pixels {(out > 64).mean() * 100:.1f}%"))
        C.frames(items, layout="sheet", thumb=420)
        st.caption("Canny gives thin, connected edges because it alone adds non-maximum suppression and "
                   "hysteresis. Sobel and Scharr show raw gradient strength, thick and soft. Laplacian is "
                   "sharp but picks up noise. Difference of Gaussians keeps one band of feature sizes.")

    elif kind == "Thresholds":
        c1, c2, c3 = st.columns(3)
        t = c1.slider("Global threshold", 0, 255, 127, key="ar_t")
        block = c2.slider("Adaptive block size", 3, 51, 21, 2, key="ar_blk")
        cc = c3.slider("Adaptive constant C", -10, 20, 5, key="ar_c")
        runs = [("Binary", "Threshold", {"thresh": t, "mode": "Binary"}),
                ("Otsu", "Threshold", {"mode": "Otsu (auto)"}),
                ("Triangle", "Threshold", {"mode": "Triangle (auto)"}),
                ("Adaptive mean", "Adaptive Threshold", {"method": "Mean", "block": block, "c": cc}),
                ("Adaptive Gaussian", "Adaptive Threshold", {"method": "Gaussian", "block": block, "c": cc})]
        items = [("Original", src, "input")]
        for label, op_name, params in runs:
            out, note, ms = timed(OPS[op_name], src, params)
            items.append((label, out, f"{ms:.0f} ms  white {(out == 255).mean() * 100:.0f}%" + (f"  {note}" if note else "")))
        C.frames(items, layout="sheet", thumb=420)
        st.caption("Global thresholds struggle with uneven lighting. Adaptive methods decide per neighbourhood. "
                   "Load the **Lit document** sample to see a global threshold lose outright.")

    elif kind == "Morphology":
        c1, c2 = st.columns(2)
        k = c1.slider("Structuring element size", 3, 21, 5, 2, key="ar_mk")
        shape = c2.selectbox("Shape", ["Rectangle", "Ellipse", "Cross"], key="ar_ms")
        base = apply_op(OPS["Threshold"], src, {"mode": "Otsu (auto)"})[0]
        items = [("Binary base (Otsu)", base, "input")]
        for name in ("Erosion", "Dilation", "Opening", "Closing", "Gradient"):
            out, _, ms = timed(OPS["Morphology"], base, {"operation": name, "ksize": k, "shape": shape,
                                                         "binarize": "None"})
            items.append((name, out, f"{ms:.0f} ms  white {(out == 255).mean() * 100:.0f}%"))
        C.frames(items, layout="sheet", thumb=420)
        st.caption("Opening removes small white specks, closing fills small holes, and the gradient outlines shapes.")

    else:
        c1, c2 = st.columns(2)
        clip = c1.slider("CLAHE clip limit", 1.0, 10.0, 3.0, 0.5, key="ar_clip")
        g = c2.slider("Gamma", 0.2, 3.0, 1.6, 0.05, key="ar_g")
        runs = [("Histogram equalization", "Histogram Equalization", {}),
                ("CLAHE", "CLAHE", {"clip_limit": clip, "tile": 8}),
                ("Gamma", "Gamma Correction", {"gamma": g}),
                ("Auto contrast", "Brightness & Contrast", {"brightness": 20, "contrast": 1.4}),
                ("White balance", "White Balance", {"strength": 1.0})]
        items = [("Original", src, f"mean {utils.to_gray(src).mean():.0f}")]
        for label, op_name, params in runs:
            out, _, ms = timed(OPS[op_name], src, params)
            gray = utils.to_gray(out)
            items.append((label, out, f"{ms:.0f} ms  mean {gray.mean():.0f}  std {gray.std():.0f}"))
        C.frames(items, layout="sheet", thumb=420)
        st.caption("Standard deviation is a rough stand-in for contrast. Global equalization maximises it but "
                   "often wrecks skies and skin; CLAHE limits how far any one tile can stretch, which is why it "
                   "is the one used in practice. Load the **Night street** or **X-ray plate** sample to compare.")


# --------------------------------------------------------------------------- #
# Mode 4: Fourier
# --------------------------------------------------------------------------- #
def fourier_tab() -> None:
    ss = st.session_state
    src = utils.make_preview(ss.orig, 520)
    st.markdown("<div class='note'>Every image is also a sum of 2-D sine waves. The spectrum below shows how "
                "much of each wave is present, with low frequencies at the centre. Multiply the spectrum by a "
                "mask, transform back, and you have filtered the image without ever touching a kernel.</div>",
                unsafe_allow_html=True)

    for key, value in FOURIER_DEFAULTS.items():      # seeded, so a demo preset can override them
        st.session_state.setdefault(key, value)
    c1, c2, c3, c4, c5 = st.columns(5)
    band = c1.selectbox("Band", frequency.BANDS, key="fq_band")
    profile = c2.selectbox("Profile", frequency.PROFILES, key="fq_profile")
    cutoff = c3.slider("Cutoff radius (%)", 1.0, 100.0, step=1.0, key="fq_cut")
    width = c4.slider("Band width (%)", 1.0, 60.0, step=1.0,
                      disabled=band in ("Low-pass", "High-pass"), key="fq_width")
    order = c5.slider("Butterworth order", 1, 10, step=1, disabled=profile != "Butterworth", key="fq_order")

    result = frequency.analyse(src, band, profile, cutoff, width, order)
    C.spectrum_panel(result, src)

    st.markdown(theme.edge_html("FFT", [
        ("band", band), ("profile", profile), ("cutoff", f"{cutoff:.0f}%"),
        ("energy kept", f"{result['energy_kept']:.1f}%"),
        ("round-trip error", f"{frequency.roundtrip_error(utils.to_gray(src)):.1e}"),
    ]), unsafe_allow_html=True)
    st.caption("The round-trip error is the largest difference between the image and itself after a forward "
               "and inverse transform. It sits at floating-point dust, which is the proof that the DFT loses "
               "nothing on its own: every change you see came from the mask.")

    C.scorecard(src, result["result"])

    with st.expander("What each profile does to the edges", expanded=False):
        st.markdown(
            "- **Ideal** cuts with a vertical wall. A sharp edge in one domain is a $\\mathrm{sinc}$ ripple in "
            "the other, so the result rings: look for ghost echoes beside strong edges.\n"
            "- **Gaussian** has no sharp corner anywhere, so it never rings. It is the safe default.\n"
            "- **Butterworth** interpolates between the two. Order 1 is gentle, order 10 is nearly ideal, and "
            "you can watch the ringing appear as you raise it.\n\n"
            "Try **Band-stop** on the **Interference** sample: the ripple is two bright dots in the spectrum, "
            "and a ring that crosses them removes the pattern while leaving the photograph intact. No blur "
            "can do that.")

    with st.expander("Magnitude and phase"):
        C.frames([("Magnitude", result["spectrum"], "which waves, how strong"),
                  ("Phase", result["phase"], "where those waves sit")], layout="sheet", thumb=360)
        st.markdown("Magnitude says *what* frequencies exist; phase says *where* they line up. Phase carries "
                    "most of what you would call the content: swap two images' phases and each picture follows "
                    "its phase, not its magnitude.")

    data, extension, mime = utils.encode_image(result["result"], "PNG")
    st.download_button("Download the filtered image", data,
                       file_name=f"pixelforge_fourier_{slug(band)}{extension}", mime=mime)


# --------------------------------------------------------------------------- #
# Mode 5: From Scratch
# --------------------------------------------------------------------------- #
def scratch_tab() -> None:
    ss = st.session_state
    gray = utils.to_gray(utils.make_preview(ss.orig, 480))
    which = st.radio("Experiment", ["Convolution", "Histogram equalization", "Otsu threshold"], horizontal=True,
                     label_visibility="collapsed", key="scratch_kind")
    st.markdown("<div class='note'>These functions use only NumPy. Each one is run next to OpenCV on your image, "
                "so you can show an examiner that you know what <code>cv2</code> does underneath.</div>",
                unsafe_allow_html=True)

    if which == "Convolution":
        c1, c2, c3 = st.columns(3)
        name = c1.selectbox("Kernel", scratch.KERNEL_NAMES, key="sc_kernel")
        k = c2.slider("Size (Gaussian and box)", 3, 15, 5, 2, key="sc_k")
        sigma = c3.slider("Sigma (Gaussian)", 0.3, 5.0, 1.2, 0.1, key="sc_sigma")
        kernel = scratch.named_kernel(name, k, sigma)
        t0 = time.perf_counter()
        mine = scratch.conv2d(gray, kernel)
        t_mine = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        ref = cv2.filter2D(gray, cv2.CV_64F, kernel, borderType=cv2.BORDER_REFLECT_101)
        t_cv = (time.perf_counter() - t0) * 1000
        diff = np.abs(mine - ref)
        items = [("From scratch", scratch.to_display(mine, kernel), f"{t_mine:.1f} ms"),
                 ("OpenCV filter2D", scratch.to_display(ref, kernel), f"{t_cv:.1f} ms"),
                 ("Difference x50", np.clip(diff * 50, 0, 255).astype(np.uint8), f"max {diff.max():.1e}")]
        C.frames(items, layout="sheet", thumb=420)
        verdict = "identical to OpenCV" if diff.max() < 1e-6 else "differs from OpenCV"
        st.markdown(theme.edge_html("01A", [("kernel", f"{kernel.shape[0]}x{kernel.shape[1]} {name}"),
                                            ("max difference", f"{diff.max():.2e}"), ("verdict", verdict),
                                            ("speed", f"OpenCV is {t_mine / max(t_cv, 1e-6):.0f}x faster")]),
                    unsafe_allow_html=True)
        if kernel.shape[0] <= 7:
            narrow, _ = st.columns([1, 1.7])
            with narrow:
                st.caption("The kernel, as applied")
                st.dataframe(np.round(kernel, 4))
        with st.expander("Source: conv2d"):
            st.code(inspect.getsource(scratch.conv2d), language="python")

    elif which == "Histogram equalization":
        lut = scratch.equalize_lut(gray)
        mine = lut[gray]
        ref = cv2.equalizeHist(gray)
        diff = np.abs(mine.astype(int) - ref.astype(int))
        C.frames([("Input", gray, "gray"), ("From scratch", mine, "cdf mapping"),
                  ("OpenCV equalizeHist", ref, f"max level difference {diff.max()}")], layout="sheet", thumb=420)
        c1, c2 = st.columns(2)
        with c1:
            C.lut_figure(lut)
        with c2:
            C.histogram_panel(gray, mine)
        C.cdf_figure(gray, mine)
        with st.expander("Source: equalize_lut"):
            st.code(inspect.getsource(scratch.equalize_lut), language="python")

    else:
        t_mine, sigma_b = scratch.otsu_threshold(gray)
        t_cv, ref = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mine = scratch.threshold(gray, t_mine)
        mismatch = (mine != ref).mean() * 100
        C.frames([("Input", gray, "gray"), ("From scratch", mine, f"T = {t_mine}"),
                  ("OpenCV Otsu", ref, f"T = {t_cv:.0f}")], layout="sheet", thumb=420)
        C.otsu_figure(gray, sigma_b, t_mine, int(t_cv))
        st.caption(f"Pixels that differ between the two results: {mismatch:.3f}%")
        with st.expander("Source: otsu_threshold"):
            st.code(inspect.getsource(scratch.otsu_threshold), language="python")


# --------------------------------------------------------------------------- #
# Mode 6: Codex
# --------------------------------------------------------------------------- #
def codex() -> None:
    st.markdown("<div class='note'>Everything in the app, with its parameters and the maths behind it. "
                "Use it as viva revision.</div>", unsafe_allow_html=True)
    query = st.text_input("Search", placeholder="blur, threshold, eigenvalue, Fourier...",
                          label_visibility="collapsed", key="codex_q").strip().lower()
    shown = 0
    for cat, icon in CATEGORIES:
        matches = [op for op in ops_in(cat)
                   if not query or query in f"{op.name} {op.blurb} {op.theory}".lower()]
        if not matches:
            continue
        st.markdown(f"### {icon} {cat} <span style='font:500 .8rem var(--mono);color:var(--faint);"
                    f"letter-spacing:.08em'>&nbsp;{len(matches)}</span>", unsafe_allow_html=True)
        columns = st.columns(2)
        for i, op in enumerate(matches):
            shown += 1
            with columns[i % 2].expander(op.name, expanded=bool(query)):
                st.write(op.blurb)
                if op.params:
                    rows = ["| parameter | range | default |", "|---|---|---|"]
                    for p in op.params:
                        rng = ", ".join(p.options) if p.kind == "select" else ("on / off" if p.kind == "bool" else f"{p.min} to {p.max}")
                        rows.append(f"| {p.label} | {rng} | {p.default} |")
                    st.markdown("\n".join(rows))
                st.markdown(op.theory)
    if query:
        st.caption(f"{shown} of {len(OPS)} operations match “{query}”.")


# --------------------------------------------------------------------------- #
def main() -> None:
    init_state()
    theme.inject()
    adopt_shared_chain()
    sidebar()
    if st.session_state.preview is None:
        st.markdown(theme.brand_html(), unsafe_allow_html=True)   # the hero carries the pitch
        landing()
    else:
        st.markdown(theme.header_html(), unsafe_allow_html=True)
        mode = st.radio("Mode", MODES, horizontal=True, label_visibility="collapsed", key="mode",
                        format_func=lambda m: f"{MODE_ICONS[m]}  {m}")
        {"Lab": lab, "Forge Chain": chain_tab, "Arena": arena, "Fourier": fourier_tab,
         "From Scratch": scratch_tab, "Codex": codex}[mode]()
    st.markdown(theme.footer_html(len(OPS)), unsafe_allow_html=True)


main()
