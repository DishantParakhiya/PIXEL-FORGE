"""Reusable Streamlit components for PixelForge."""
from __future__ import annotations

import cv2
import matplotlib
import numpy as np
import streamlit as st

from core import histograms, utils
from core.registry import Op
from . import theme

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAPER = "#f1ead9"
MUTED = "#9fb3cc"
SAFE = "#ff4d2e"
AMBER = "#f7b733"


# --------------------------------------------------------------------------- #
# Basic widgets
# --------------------------------------------------------------------------- #
def show_image(img: np.ndarray, caption: str | None = None) -> None:
    rgb = utils.to_display_rgb(img)
    try:
        st.image(rgb, caption=caption, width="stretch")
    except Exception:                                   # older Streamlit versions
        st.image(rgb, caption=caption, use_container_width=True)


def embed_html(page: str, height: int) -> None:
    """Embed a self-contained HTML page (our own generated markup only).

    ``st.iframe`` replaced ``st.components.v1.html`` in current Streamlit; the
    fallback keeps older installs working.
    """
    if hasattr(st, "iframe"):
        st.iframe(page, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(page, height=height)


def render_params(op: Op, prefix: str) -> dict:
    """Draw one widget per parameter and return their current values.

    Defaults are seeded into session state (instead of passed as ``value=``)
    so presets can pre-fill widgets without Streamlit warnings.
    """
    values: dict = {}
    for p in op.params:
        key = f"{prefix}_{p.key}"
        if key not in st.session_state:
            st.session_state[key] = p.default
        help_text = p.help or None
        if p.kind == "int":
            values[p.key] = st.slider(p.label, int(p.min), int(p.max), step=int(p.step or 1),
                                      key=key, help=help_text)
        elif p.kind == "float":
            values[p.key] = st.slider(p.label, float(p.min), float(p.max), step=float(p.step),
                                      key=key, help=help_text)
        elif p.kind == "select":
            values[p.key] = st.selectbox(p.label, list(p.options), key=key, help=help_text)
        else:
            values[p.key] = st.checkbox(p.label, key=key, help=help_text)
    return values


def frames(items: list[tuple[str, np.ndarray, str]], layout: str = "strip", thumb: int = 300,
           best: int | None = None, start: int = 1) -> None:
    """Render a film strip / contact sheet from ``(label, image, sub_label)`` items."""
    packed = [(label, utils.to_data_uri(utils.make_preview(img, thumb), 88), sub) for label, img, sub in items]
    st.markdown(theme.frames_html(packed, layout, best, start), unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Before / after viewing
# --------------------------------------------------------------------------- #
def _reveal_html(before: np.ndarray, after: np.ndarray) -> tuple[str, int]:
    h, w = before.shape[:2]
    uri_b, uri_a = utils.to_data_uri(before, 92), utils.to_data_uri(after, 92)
    page = f"""
<style>
html,body{{margin:0;background:transparent;font-family:system-ui,sans-serif;}}
.print{{max-width:{w + 20}px;margin:0 auto;background:#f1ead9;padding:10px;box-sizing:border-box;box-shadow:0 18px 40px rgba(0,0,0,.45);}}
.wrap{{position:relative;width:100%;aspect-ratio:{w}/{h};overflow:hidden;cursor:ew-resize;user-select:none;touch-action:none;background:#000;}}
.wrap img{{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;pointer-events:none;}}
#before{{clip-path:inset(0 50% 0 0);}}
.bar{{position:absolute;top:0;bottom:0;left:50%;width:2px;margin-left:-1px;background:#ff4d2e;}}
.knob{{position:absolute;top:50%;left:50%;width:34px;height:34px;margin:-17px 0 0 -17px;border-radius:50%;background:#ff4d2e;color:#fff;
display:flex;align-items:center;justify-content:center;font:700 14px system-ui;box-shadow:0 2px 10px rgba(0,0,0,.5);}}
.tag{{position:absolute;bottom:10px;padding:3px 10px;background:rgba(5,14,26,.78);color:#f1ead9;font:600 12px system-ui;border-radius:2px;}}
.tag.l{{left:10px}}.tag.r{{right:10px}}
</style>
<div class="print"><div class="wrap" id="w">
<img src="{uri_a}" alt="after"><img id="before" src="{uri_b}" alt="before">
<div class="bar" id="bar"></div><div class="knob" id="knob">&#8596;</div>
<span class="tag l">original</span><span class="tag r">processed</span></div></div>
<script>
const w=document.getElementById('w'),b=document.getElementById('before'),bar=document.getElementById('bar'),k=document.getElementById('knob');
function set(x){{const r=w.getBoundingClientRect();let p=Math.min(1,Math.max(0,(x-r.left)/r.width))*100;
b.style.clipPath='inset(0 '+(100-p)+'% 0 0)';bar.style.left=p+'%';k.style.left=p+'%';}}
let drag=false;
w.addEventListener('pointerdown',e=>{{drag=true;w.setPointerCapture(e.pointerId);set(e.clientX);}});
w.addEventListener('pointermove',e=>{{if(drag)set(e.clientX);}});
w.addEventListener('pointerup',()=>drag=false);
</script>"""
    return page, min(820, h + 46)


def _delta_map(before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, float]:
    diff = cv2.absdiff(utils.to_gray(before), utils.to_gray(after)).astype(np.float32)
    heat = cv2.applyColorMap(np.clip(diff * 3, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return heat, float(diff.mean())


def compare(before: np.ndarray, after: np.ndarray, view: str = "Reveal") -> None:
    """Show ``before`` vs ``after`` as a drag-to-reveal print, side by side, or a delta map."""
    bh, bw = before.shape[:2]
    ah, aw = after.shape[:2]
    same_shape_family = abs(aw / ah - bw / bh) < 0.02
    if view != "Side by side" and not same_shape_family:
        st.caption("The output has a different shape from the original (crop, resize, rotate or channel montage), "
                   "so it is shown side by side.")
        view = "Side by side"

    if view == "Side by side":
        c1, c2 = st.columns(2)
        with c1:
            show_image(before, f"original  {bw} x {bh}")
        with c2:
            show_image(after, f"processed  {aw} x {ah}")
        return

    resized = after if (aw, ah) == (bw, bh) else cv2.resize(utils.to_bgr(after), (bw, bh), interpolation=cv2.INTER_AREA)
    if view == "Reveal":
        page, height = _reveal_html(before, resized)
        embed_html(page, height)
    else:
        heat, mean_delta = _delta_map(before, resized)
        show_image(heat, f"where pixels changed: brighter means a bigger change (mean difference {mean_delta:.1f} levels)")


# --------------------------------------------------------------------------- #
# Plots (matplotlib, styled to match the cyanotype palette)
# --------------------------------------------------------------------------- #
def _style(ax, title: str) -> None:
    ax.set_facecolor((1, 1, 1, 0.03))
    ax.set_title(title, color=PAPER, fontsize=10, loc="left")
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color((1, 1, 1, 0.25))
    ax.set_xlim(0, 255)


def _fig(width: float, height: float, cols: int = 1):
    fig, axes = plt.subplots(1, cols, figsize=(width, height), facecolor="none")
    return fig, (axes if cols > 1 else [axes])


def _draw_hist(ax, img: np.ndarray) -> None:
    x = np.arange(256)
    if utils.is_color(img):
        for name, colour in zip("BGR", ("#7fb4ff", "#8fd694", "#ff7a66")):
            h = histograms.channel_histograms(img)[name]
            ax.fill_between(x, h, color=colour, alpha=0.22)
            ax.plot(x, h, color=colour, lw=1)
    else:
        h = histograms.gray_histogram(img)
        ax.fill_between(x, h, color=PAPER, alpha=0.25)
        ax.plot(x, h, color=PAPER, lw=1)
    ax.set_yticks([])


def histogram_panel(before: np.ndarray, after: np.ndarray) -> None:
    fig, axes = _fig(9.5, 2.7, 2)
    for ax, img, title in zip(axes, (before, after), ("original", "processed")):
        _style(ax, title)
        _draw_hist(ax, img)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)
    sb, sa = histograms.stats(before), histograms.stats(after)
    rows = ["| measure | original | processed |", "|---|---|---|"]
    for key in ("mean", "std", "min", "max", "entropy"):
        fmt = "{:.2f}" if key in ("mean", "std", "entropy") else "{}"
        rows.append(f"| {key} | {fmt.format(sb[key])} | {fmt.format(sa[key])} |")
    st.markdown("\n".join(rows))


def lut_figure(lut: np.ndarray) -> None:
    fig, (ax,) = _fig(4.6, 3.0)
    _style(ax, "equalization mapping (input level to output level)")
    ax.plot([0, 255], [0, 255], color=MUTED, lw=1, ls="--", label="identity")
    ax.plot(np.arange(256), lut, color=SAFE, lw=2, label="equalized")
    ax.set_ylim(0, 255)
    ax.legend(frameon=False, labelcolor=PAPER, fontsize=8)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def otsu_figure(gray: np.ndarray, sigma_b: np.ndarray, t_mine: int, t_cv: int) -> None:
    fig, (ax,) = _fig(4.6, 3.0)
    _style(ax, "Otsu: histogram and between-class variance")
    hist = histograms.gray_histogram(gray)
    x = np.arange(256)
    ax.fill_between(x, hist / max(hist.max(), 1), color=PAPER, alpha=0.22)
    ax.plot(x, sigma_b / max(sigma_b.max(), 1e-9), color=AMBER, lw=1.6, label="between-class variance")
    ax.axvline(t_mine, color=SAFE, lw=2, label=f"scratch T = {t_mine}")
    if t_cv != t_mine:
        ax.axvline(t_cv, color="#7fb4ff", lw=1.5, ls="--", label=f"OpenCV T = {t_cv}")
    ax.set_yticks([])
    ax.legend(frameon=False, labelcolor=PAPER, fontsize=8)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)
