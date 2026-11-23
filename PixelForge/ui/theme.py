"""Visual identity: a cyanotype darkroom.

Deep Prussian-blue paper with blueprint grid lines, film-stock cream for text,
one safelight red for whatever is active, and amber film-edge print for the
readouts. Film strips and contact sheets are used because the content really
is a sequence of frames (the signal chain) or a set of exposures (the arena).

Only system fonts are used so the app works fully offline.
"""
from __future__ import annotations

import html

import streamlit as st

CSS = """
<style>
:root{--ink:#0c2340;--deep:#07182e;--film:#050e1a;--line:rgba(200,225,255,.15);--paper:#f1ead9;
--muted:#9fb3cc;--safe:#ff4d2e;--amber:#f7b733;
--serif:"Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,serif;
--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;}
.stApp{background-color:var(--ink);
background-image:radial-gradient(1100px 520px at 50% -12%,rgba(255,255,255,.08),transparent 70%),
linear-gradient(rgba(200,225,255,.09) 1px,transparent 1px),linear-gradient(90deg,rgba(200,225,255,.09) 1px,transparent 1px),
linear-gradient(rgba(200,225,255,.04) 1px,transparent 1px),linear-gradient(90deg,rgba(200,225,255,.04) 1px,transparent 1px);
background-size:auto,120px 120px,120px 120px,24px 24px,24px 24px;background-attachment:fixed;}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer{visibility:hidden;}
.block-container{padding-top:2.2rem;max-width:1400px;}
section[data-testid="stSidebar"]{background:var(--deep);border-right:1px solid var(--line);}
[data-testid="stCaptionContainer"]{color:var(--muted);}
/* masthead */
.pf-head{display:flex;align-items:flex-end;justify-content:space-between;gap:1.5rem;margin-bottom:1.1rem;flex-wrap:wrap;}
.pf-title{font:700 3.3rem/1 var(--serif);letter-spacing:-.025em;margin:0;color:var(--paper);display:flex;align-items:center;gap:.9rem;}
.pf-sub{color:var(--muted);margin-top:.55rem;max-width:58ch;font-size:1.02rem;line-height:1.5;}
.mark{display:inline-grid;grid-template-columns:repeat(3,11px);gap:3px;}
.mark i{width:11px;height:11px;background:var(--paper);opacity:.9;}
.mark i:nth-child(2){opacity:.55}.mark i:nth-child(4){opacity:.35}.mark i:nth-child(6){opacity:.7}
.mark i:nth-child(8){opacity:.45}.mark i:nth-child(5){background:var(--safe);opacity:1;}
.side-logo{display:flex;align-items:center;gap:.7rem;font:700 1.5rem var(--serif);letter-spacing:-.01em;margin:.2rem 0 1rem;}
.side-logo .mark{grid-template-columns:repeat(3,7px);gap:2px;}.side-logo .mark i{width:7px;height:7px;}
/* navigation: underlined tabs instead of pills */
div[role="radiogroup"]{gap:1.6rem;}
div[role="radiogroup"]>label{padding:.3rem 0;border-bottom:2px solid transparent;cursor:pointer;transition:border-color .15s;}
div[role="radiogroup"]>label>div:first-child{display:none;}
div[role="radiogroup"]>label:hover{border-bottom-color:rgba(241,234,217,.4);}
div[role="radiogroup"]>label:has(input:checked){border-bottom-color:var(--safe);}
div[role="radiogroup"]>label:has(input:checked) p{font-weight:700;}
/* buttons */
.stButton>button,.stDownloadButton>button{border-radius:3px;border:1px solid rgba(241,234,217,.35);background:transparent;color:var(--paper);font-weight:600;transition:all .15s;}
.stButton>button:hover{border-color:var(--safe);color:var(--safe);background:rgba(255,77,46,.07);}
.stDownloadButton>button{background:var(--safe);border-color:var(--safe);color:#fff;}
.stDownloadButton>button:hover{background:#ff6a4f;border-color:#ff6a4f;color:#fff;}
.label{color:var(--muted);font-size:.86rem;margin:.1rem 0 .3rem;}
/* film-edge readout */
.edge{margin:14px 0 6px;border-radius:3px;padding:24px 18px;color:var(--amber);font:600 12.5px/1.5 var(--mono);display:flex;flex-wrap:wrap;gap:6px 30px;
background:repeating-linear-gradient(90deg,#d9cfb8 0 9px,transparent 9px 21px) 0 6px/100% 8px no-repeat,
repeating-linear-gradient(90deg,#d9cfb8 0 9px,transparent 9px 21px) 0 calc(100% - 6px)/100% 8px no-repeat,var(--film);}
.edge b{color:var(--paper);font-weight:600;}
.edge .code{color:var(--safe);font-weight:700;}
/* film strip and contact sheet */
.strip{border-radius:3px;padding:24px 0;margin:6px 0 14px;
background:repeating-linear-gradient(90deg,#d9cfb8 0 9px,transparent 9px 21px) 0 6px/100% 8px no-repeat,
repeating-linear-gradient(90deg,#d9cfb8 0 9px,transparent 9px 21px) 0 calc(100% - 6px)/100% 8px no-repeat,var(--film);}
.strip .frames{display:flex;gap:12px;overflow-x:auto;padding:4px 16px;}
.strip .fr{flex:0 0 auto;width:210px;}
.sheet{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:16px;background:var(--film);padding:18px;border-radius:3px;border:1px solid var(--line);}
.fr .no{font:600 11px var(--mono);color:var(--amber);letter-spacing:.06em;margin-bottom:5px;}
.fr img{width:100%;display:block;border-radius:2px;}
.fr .lb{color:var(--paper);font-size:13px;font-weight:600;margin-top:6px;}
.fr .sb{color:var(--muted);font:12px var(--mono);margin-top:1px;}
.fr.best .no::after{content:"  best";color:var(--safe);}
/* sidebar properties */
.props{font:12px var(--mono);color:var(--muted);margin-top:.6rem;}
.props div{display:flex;justify-content:space-between;gap:1rem;padding:5px 0;border-bottom:1px dashed var(--line);}
.props b{color:var(--paper);font-weight:600;text-align:right;overflow-wrap:anywhere;}
/* hero */
.hero-line{font:600 1.45rem/1.3 var(--serif);max-width:34ch;margin:.4rem 0 1.2rem;color:var(--paper);}
.note{border-left:3px solid var(--safe);padding:.5rem .9rem;color:var(--muted);margin:.6rem 0 1rem;}
@media (prefers-reduced-motion:no-preference){.strip .frames{scroll-behavior:smooth;}}
</style>
"""


def _compact(markup: str) -> str:
    """Markdown treats blank/indented lines specially; flatten the HTML first."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def inject() -> None:
    st.markdown(_compact(CSS), unsafe_allow_html=True)


MARK = "<span class='mark'>" + "<i></i>" * 9 + "</span>"


def logo_html() -> str:
    return f"<div class='side-logo'>{MARK}PixelForge</div>"


def header_html() -> str:
    return _compact(f"""
    <div class='pf-head'><div>
    <div class='pf-title'>{MARK}PixelForge</div>
    <div class='pf-sub'>A computer vision darkroom. Pick an algorithm, tune it, and compare the result with the original.</div>
    </div></div>""")


def edge_html(code: str, fields: list[tuple[str, str]]) -> str:
    """Film-edge readout: red frame code, then amber keys with cream values."""
    cells = "".join(
        f"<span>{html.escape(k)} <b>{html.escape(str(v))}</b></span>" for k, v in fields
    )
    return _compact(f"<div class='edge'><span class='code'>&#9656; {html.escape(code)}</span>{cells}</div>")


def props_html(info: dict) -> str:
    rows = [
        ("file", info["name"]),
        ("size", f"{info['width']} x {info['height']} px"),
        ("megapixels", f"{info['megapixels']} MP"),
        ("channels", info["channels"]),
        ("dtype", info["dtype"]),
    ]
    inner = "".join(f"<div><span>{k}</span><b>{html.escape(str(v))}</b></div>" for k, v in rows)
    return _compact(f"<div class='props'>{inner}</div>")


def frames_html(frames: list[tuple[str, str, str]], layout: str = "strip", best: int | None = None,
                start: int = 1) -> str:
    """Build a film strip or contact sheet.

    ``frames`` holds ``(label, data_uri, sub_label)``. Frame codes count up
    like film edge numbering: 1, 1A, 2, 2A ...
    """
    cells = []
    for i, (label, uri, sub) in enumerate(frames):
        n = start + i
        code = f"{n:02d}A"
        cls = "fr best" if best is not None and i == best else "fr"
        cells.append(
            f"<div class='{cls}'><div class='no'>&#9656; {code}</div>"
            f"<img src='{uri}' alt='{html.escape(label)}'>"
            f"<div class='lb'>{html.escape(label)}</div><div class='sb'>{html.escape(sub)}</div></div>"
        )
    body = "".join(cells)
    if layout == "strip":
        return _compact(f"<div class='strip'><div class='frames'>{body}</div></div>")
    return _compact(f"<div class='sheet'>{body}</div>")
