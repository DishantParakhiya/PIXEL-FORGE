"""Visual identity: a studio lightbox.

The interface is warm paper and near-black ink with a single vermillion
accent. Anything that *is* an image - film strips, contact sheets, the reveal
viewer, the film-edge readout - sits on a dark mount, like negatives laid on a
light table. That split is the whole idea: the chrome recedes and the
pictures are the brightest, highest-contrast thing on the page.

Type is Fraunces for display, Inter for interface and JetBrains Mono for
readouts, from Google Fonts, each with a full system fallback stack so the app
loses its typography and nothing else when offline.

Streamlit's own widgets are restyled here too. Selectors target
``data-testid`` and ``data-baseweb`` attributes, which are the stable hooks,
and each rule stands alone, so a renamed hook in a future release costs that
one rule rather than the page. The stylesheet is a plain string with the font
URL substituted in, so CSS braces never need escaping.
"""
from __future__ import annotations

import html

import streamlit as st

GITHUB_URL = "https://github.com/DishantParakhiya/PIXEL-FORGE"

FONTS = ("https://fonts.googleapis.com/css2?"
         "family=Fraunces:ital,opsz,wght@0,9..144,400..800;1,9..144,400..800&"
         "family=Inter:wght@400;500;600;700&"
         "family=JetBrains+Mono:wght@400;500;700&display=swap")

_CSS = """
<style>
@import url('__FONTS__');
:root{
--paper:#f6f3ee;--card:#fffdfa;--ink:#17150f;--ink2:#2b271e;--muted:#6c6456;--faint:#8a8173;
--line:#e6e0d5;--line2:#d9d1c3;--accent:#e2502a;--accent-d:#b8431f;--accent-soft:rgba(226,80,42,.08);
--good:#2f8f5b;--warn:#c2820c;
--mount:#17150f;--onmount:#f6f1e7;--onmount-muted:#a39a8a;--onmount-amber:#f0b04a;--sprocket:#e9e2d4;
--display:"Fraunces","Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;
--sans:"Inter",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
--mono:"JetBrains Mono",ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
--ease:cubic-bezier(.2,.7,.3,1);
--shadow-sm:0 1px 2px rgba(23,21,15,.05),0 2px 6px rgba(23,21,15,.04);
--shadow:0 6px 18px rgba(23,21,15,.08);
--shadow-lg:0 16px 38px rgba(23,21,15,.15);
}

/* ---------------------------------------------------------------- canvas */
.stApp{background-color:var(--paper);color:var(--ink);
background-image:radial-gradient(1100px 560px at 88% -12%,rgba(226,80,42,.07),transparent 62%),
radial-gradient(900px 520px at -8% 108%,rgba(194,130,12,.05),transparent 60%);
background-attachment:fixed;}
.block-container{padding-top:2rem;max-width:1400px;}
section[data-testid="stSidebar"]{background:var(--card);border-right:1px solid var(--line);}
header[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer{visibility:hidden;}
html,body,.stApp,.stApp p,.stApp li,.stApp label,.stApp button,.stApp input,
.stApp textarea,.stApp h1,.stApp h2,.stApp h4{font-family:var(--sans);}
/* Streamlit draws its icons as ligatures in an icon font. A broad font rule
   turns them into the literal words "upload", "double_arrow_right" and so
   on, so that font is put back explicitly. */
[data-testid="stIconMaterial"],.material-icons,.material-icons-outlined,
.material-symbols-rounded,[class*="material-symbols"]{
font-family:"Material Symbols Rounded","Material Icons"!important;}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:var(--faint);
font-size:.84rem;line-height:1.55;}
.stApp h3{font-family:var(--display);font-weight:600;letter-spacing:-.02em;color:var(--ink);
font-size:1.65rem;margin:2.2rem 0 .3rem;}
::selection{background:rgba(226,80,42,.2);color:var(--ink);}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-track{background:var(--paper)}
::-webkit-scrollbar-thumb{background:var(--line2);border-radius:10px;border:2px solid var(--paper)}
::-webkit-scrollbar-thumb:hover{background:var(--accent)}
a:focus-visible,button:focus-visible,[role="radio"]:focus-visible,summary:focus-visible,
input:focus-visible,[data-baseweb="select"]:focus-within{outline:2px solid var(--accent);outline-offset:2px;}

/* ------------------------------------------------------------ the reveal */
@keyframes develop{from{opacity:0;filter:blur(8px);transform:translateY(10px)}
to{opacity:1;filter:none;transform:none}}
.dev{animation:develop .8s var(--ease) both;}
.d1{animation-delay:.03s}.d2{animation-delay:.12s}.d3{animation-delay:.22s}
.d4{animation-delay:.32s}.d5{animation-delay:.42s}

/* --------------------------------------------------------------- masthead */
.pf-head{display:flex;align-items:flex-end;justify-content:space-between;gap:1.5rem;
margin:.1rem 0 1.4rem;flex-wrap:wrap;}
.pf-title{font:600 2.7rem/1 var(--display);font-optical-sizing:auto;letter-spacing:-.035em;margin:0;
color:var(--ink);display:flex;align-items:center;gap:.8rem;}
.pf-sub{color:var(--muted);margin-top:.55rem;max-width:62ch;font-size:.98rem;line-height:1.55;}
.mark{display:inline-grid;grid-template-columns:repeat(3,10px);gap:3px;flex:0 0 auto;}
.mark i{width:10px;height:10px;background:var(--ink);border-radius:2px;}
.mark i:nth-child(2){opacity:.55}.mark i:nth-child(4){opacity:.3}.mark i:nth-child(6){opacity:.72}
.mark i:nth-child(8){opacity:.42}.mark i:nth-child(5){background:var(--accent);}
.side-logo{display:flex;align-items:center;gap:.65rem;font:600 1.4rem var(--display);
letter-spacing:-.02em;color:var(--ink);margin:.2rem 0 1.2rem;}
.side-logo .mark{grid-template-columns:repeat(3,6px);gap:2px;}
.side-logo .mark i{width:6px;height:6px;border-radius:1px;}

/* ------------------------------------------------------------------- hero */
.hero{padding:1.4rem 0 .2rem;}
.eyebrow{display:inline-flex;align-items:center;gap:.65rem;color:var(--accent-d);
font:500 11px var(--mono);letter-spacing:.2em;text-transform:uppercase;margin-bottom:1.1rem;}
.eyebrow::before{content:"";width:26px;height:1.5px;background:var(--accent);}
.hero h1{font:600 clamp(2.5rem,4.6vw,4.1rem)/0.98 var(--display);font-optical-sizing:auto;
letter-spacing:-.045em;margin:0 0 1.1rem;max-width:15ch;color:var(--ink);}
.hero h1 em{font-style:italic;font-weight:500;color:var(--accent);}
.hero .lede{color:var(--muted);font-size:1.12rem;line-height:1.6;max-width:54ch;margin-bottom:1.4rem;}
.hero .lede b{color:var(--ink);font-weight:600;}

/* prints scattered beside the hero, as if dropped on the light table */
.stack{position:relative;height:455px;}
.stack figure{position:absolute;width:60%;margin:0;background:var(--card);padding:10px 10px 0;
border-radius:8px;border:1px solid var(--line);box-shadow:var(--shadow-lg);
transition:transform .5s var(--ease),box-shadow .5s;}
.stack figure img{width:100%;display:block;aspect-ratio:3/2;object-fit:cover;border-radius:4px;
background:var(--mount);}
.stack figcaption{display:flex;justify-content:space-between;align-items:baseline;gap:.5rem;
padding:.6rem .2rem .75rem;font:italic 500 1rem var(--display);color:var(--ink2);}
.stack figcaption span{font:500 9.5px var(--mono);color:var(--faint);font-style:normal;
letter-spacing:.12em;text-transform:uppercase;}
.stack .p1{left:0;top:42px;transform:rotate(-6deg);z-index:1;}
.stack .p2{right:0;top:0;transform:rotate(4.5deg);z-index:2;}
.stack .p3{left:30%;top:165px;transform:rotate(-1deg);z-index:3;}   /* clears the back print's caption */
.stack:hover .p1{transform:rotate(-9deg) translate(-14px,6px);}
.stack:hover .p2{transform:rotate(7.5deg) translate(14px,-8px);}
.stack figure:hover{transform:rotate(0) scale(1.04)!important;z-index:5;
box-shadow:0 26px 54px rgba(23,21,15,.22);}

/* --------------------------------------------------------------- tab rows
   Radios are redrawn as underlined tabs. Streamlit 1.49+ nests each option as
   radiogroup > div > label[data-testid="stRadioOption"]; older builds put the
   label directly under the group. Both forms are listed, and if a future
   release changes the DOM again the nav falls back to ordinary radios. */
div[role="radiogroup"]{display:flex;flex-wrap:wrap;gap:.1rem 1.6rem;align-items:center;
border-bottom:1px solid var(--line);}
div[role="radiogroup"]>div{margin:0;}
label[data-testid="stRadioOption"],div[role="radiogroup"]>label{
padding:.45rem 0;border-bottom:2px solid transparent;margin-bottom:-1px;cursor:pointer;gap:.45rem;
transition:border-color .2s var(--ease);}
/* the underline is the state indicator, so the dot itself is redundant */
label[data-testid="stRadioOption"]>div>div:first-child,
div[role="radiogroup"]>label>div:first-child{display:none;}
label[data-testid="stRadioOption"] p,div[role="radiogroup"]>label p{
font-size:.93rem;font-weight:500;color:var(--faint);margin:0;transition:color .2s;}
label[data-testid="stRadioOption"]:hover,div[role="radiogroup"]>label:hover{border-bottom-color:var(--line2);}
label[data-testid="stRadioOption"]:hover p,div[role="radiogroup"]>label:hover p{color:var(--ink2);}
label[data-testid="stRadioOption"][data-selected="true"],
div[role="radiogroup"]>label:has(input:checked){border-bottom-color:var(--accent);}
label[data-testid="stRadioOption"][data-selected="true"] p,
div[role="radiogroup"]>label:has(input:checked) p{color:var(--ink);font-weight:650;}

/* --------------------------------------------------------------- buttons */
.stButton>button,.stDownloadButton>button{border-radius:10px;border:1px solid var(--line2);
background:var(--card);color:var(--ink2);font-family:var(--sans);font-weight:600;font-size:.87rem;
box-shadow:var(--shadow-sm);
transition:transform .18s var(--ease),border-color .18s,color .18s,background .18s,box-shadow .18s;}
.stButton>button:hover{border-color:var(--accent);color:var(--accent-d);background:var(--card);
transform:translateY(-1px);box-shadow:var(--shadow);}
.stButton>button:active,.stDownloadButton>button:active{transform:translateY(0);}
.stButton>button:disabled{opacity:.4;transform:none;box-shadow:none;}
[data-testid="stBaseButton-primary"],.stButton>button[kind="primary"]{background:var(--ink);
border-color:var(--ink);color:#fff;box-shadow:0 8px 20px rgba(23,21,15,.22);}
[data-testid="stBaseButton-primary"]:hover,.stButton>button[kind="primary"]:hover{background:#000;
border-color:#000;color:#fff;box-shadow:0 12px 26px rgba(23,21,15,.3);}
[data-testid="stBaseButton-primary"] p{color:#fff;}
.stDownloadButton>button{background:var(--accent);border-color:var(--accent);color:#fff;
box-shadow:0 8px 20px rgba(226,80,42,.28);}
.stDownloadButton>button p{color:#fff;}
.stDownloadButton>button:hover{background:var(--accent-d);border-color:var(--accent-d);color:#fff;
transform:translateY(-1px);box-shadow:0 12px 26px rgba(226,80,42,.36);}
/* Reorder/remove buttons on a chain stage sit in very narrow columns, where
   the default side padding leaves no room and the glyph gets clipped. Streamlit
   tags each widget's container with st-key-<key>, so they are styled as
   compact icon buttons by key. */
[class*="st-key-stage_"] button{padding:4px 0!important;min-width:0;width:100%;background:transparent;
border-color:transparent;box-shadow:none;color:var(--faint);font-size:.95rem;}
[class*="st-key-stage_"] button:hover{background:var(--paper);border-color:var(--line);color:var(--ink);
transform:none;box-shadow:none;}
[class*="st-key-stage_rm_"] button:hover{color:var(--accent);border-color:var(--accent);}
[class*="st-key-stage_"] button:disabled{background:transparent!important;border-color:transparent!important;
opacity:.25;}
.label{color:var(--faint);font:500 .72rem var(--mono);letter-spacing:.15em;text-transform:uppercase;
margin:.4rem 0 .35rem;}

/* -------------------------------------------------- streamlit form inputs */
[data-baseweb="select"]>div{background:var(--card)!important;border-color:var(--line2)!important;
border-radius:10px!important;box-shadow:var(--shadow-sm);transition:border-color .18s;}
[data-baseweb="select"]>div:hover{border-color:var(--faint)!important;}
[data-baseweb="popover"] [role="listbox"]{background:var(--card);border:1px solid var(--line);
border-radius:10px;box-shadow:var(--shadow-lg);}
[role="option"]{font-size:.88rem;}
[role="option"]:hover,[role="option"][aria-selected="true"]{background:var(--accent-soft);}
[data-baseweb="input"],[data-baseweb="base-input"]{background:var(--card)!important;border-radius:10px!important;}
.stTextInput input,.stNumberInput input{background:var(--card)!important;color:var(--ink);font-family:var(--sans);}
.stTextInput input::placeholder{color:var(--faint);}
[data-testid="stThumbValue"]{color:var(--accent-d);font:500 11.5px var(--mono);background:transparent;}
[data-testid="stTickBarMin"],[data-testid="stTickBarMax"]{color:var(--faint);font:11px var(--mono);}
[data-testid="stWidgetLabel"] p{font-size:.84rem;color:var(--muted);font-weight:500;}
[data-testid="stFileUploaderDropzone"]{background:var(--paper);border:1.5px dashed var(--line2);
border-radius:12px;transition:border-color .2s,background .2s;}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--accent);background:var(--accent-soft);}
[data-testid="stExpander"]{border:1px solid var(--line);border-radius:12px;background:var(--card);
box-shadow:var(--shadow-sm);overflow:hidden;}
[data-testid="stExpander"] details{border:0;}
[data-testid="stExpander"] summary{font-family:var(--sans);font-size:.88rem;font-weight:600;
color:var(--ink2);transition:color .18s;}
[data-testid="stExpander"] summary:hover{color:var(--accent-d);}
[data-testid="stExpander"] p,[data-testid="stExpander"] li{font-size:.9rem;line-height:1.62;color:var(--ink2);}
div[data-testid="stVerticalBlockBorderWrapper"]:has(>div>div[data-testid="stVerticalBlock"]){
border-radius:12px;}
.stCode,pre{background:var(--card)!important;border:1px solid var(--line);border-left:3px solid var(--accent);
border-radius:10px;}
.stCode code,pre code{font-family:var(--mono)!important;font-size:12.4px!important;line-height:1.65;}
code{font-family:var(--mono);}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:10px;overflow:hidden;}
.stApp table{font-size:.86rem;}
.stApp thead th{color:var(--accent-d)!important;font:500 11px var(--mono)!important;
letter-spacing:.1em;text-transform:uppercase;}
.stApp tbody td{color:var(--muted);font-family:var(--mono);font-size:12px;}
[data-testid="stAlert"]{border-radius:10px;}

/* ------------------------------------------------- film-edge readout
   Dark, like the edge of a negative: it belongs to the picture above it. */
.edge{margin:14px 0 6px;border-radius:10px;padding:24px 18px;color:var(--onmount-amber);
font:500 12.5px/1.5 var(--mono);display:flex;flex-wrap:wrap;gap:6px 30px;box-shadow:var(--shadow-lg);
background:repeating-linear-gradient(90deg,var(--sprocket) 0 9px,transparent 9px 21px) 0 6px/100% 8px no-repeat,
repeating-linear-gradient(90deg,var(--sprocket) 0 9px,transparent 9px 21px) 0 calc(100% - 6px)/100% 8px no-repeat,
var(--mount);}
.edge b{color:var(--onmount);font-weight:600;}
.edge .code{color:#ff7a52;font-weight:700;}

/* --------------------------------------------- film strip / contact sheet */
.strip{border-radius:14px;padding:24px 0;margin:8px 0 14px;box-shadow:var(--shadow-lg);
background:repeating-linear-gradient(90deg,var(--sprocket) 0 9px,transparent 9px 21px) 0 7px/100% 8px no-repeat,
repeating-linear-gradient(90deg,var(--sprocket) 0 9px,transparent 9px 21px) 0 calc(100% - 7px)/100% 8px no-repeat,
var(--mount);}
.strip .frames{display:flex;gap:12px;overflow-x:auto;padding:4px 16px;}
.strip .fr{flex:0 0 auto;width:190px;}
/* auto-fit collapses the tracks it does not need, so a sheet of 3, 5 or 6
   frames spreads across the full width instead of orphaning one on a second
   row. The minimum stays small enough for the Arena's six-way shootouts. */
.sheet{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:16px;
background:var(--mount);padding:18px;border-radius:16px;box-shadow:var(--shadow-lg);}
.fr{transition:transform .25s var(--ease);}
.fr:hover{transform:translateY(-3px);}
.fr .no{font:500 11px var(--mono);color:var(--onmount-amber);letter-spacing:.06em;margin-bottom:6px;}
.fr img{width:100%;display:block;border-radius:6px;}
.fr .lb{color:var(--onmount);font-size:13px;font-weight:600;margin-top:7px;}
.fr .sb{color:var(--onmount-muted);font:11.5px var(--mono);margin-top:1px;}
.fr.best .no::after{content:"  best";color:#ff7a52;font-weight:700;}
.fr.best img{outline:2px solid var(--accent);outline-offset:2px;}

/* ----------------------------------------------------- sidebar properties */
.props{font:12px var(--mono);color:var(--faint);margin-top:.7rem;}
.props div{display:flex;justify-content:space-between;gap:1rem;padding:6px 0;border-bottom:1px solid var(--line);}
.props b{color:var(--ink2);font-weight:500;text-align:right;overflow-wrap:anywhere;}

/* ---------------------------------------------------------- callouts, chips */
.note{border-left:3px solid var(--accent);padding:.7rem 1.05rem;color:var(--muted);margin:.8rem 0 1.1rem;
background:linear-gradient(90deg,var(--accent-soft),transparent 75%);border-radius:0 10px 10px 0;
font-size:.93rem;line-height:1.6;}
.note b{color:var(--ink);}
.note code{background:var(--card);border:1px solid var(--line);border-radius:4px;padding:0 4px;font-size:.85em;}
.chips{display:flex;flex-wrap:wrap;gap:11px;margin:.8rem 0 .3rem;}
/* equal-width chips that share a row, wrapping their notes instead of the row */
.chip{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px 16px 11px;
flex:1 1 0;min-width:136px;position:relative;overflow:hidden;box-shadow:var(--shadow-sm);
transition:transform .2s var(--ease),box-shadow .2s;}
.chip::before{content:"";position:absolute;left:0;top:12px;bottom:12px;width:3px;border-radius:0 3px 3px 0;
background:var(--line2);}
.chip:hover{transform:translateY(-2px);box-shadow:var(--shadow);}
.chip .k{color:var(--faint);font:500 10px var(--mono);letter-spacing:.14em;text-transform:uppercase;}
.chip .v{color:var(--ink);font:600 1.4rem/1.2 var(--display);margin-top:4px;letter-spacing:-.02em;}
.chip .n{color:var(--faint);font:10.5px var(--mono);margin-top:2px;}
.chip.good::before{background:var(--good)}.chip.good .v{color:var(--good);}
.chip.warn::before{background:var(--warn)}.chip.warn .v{color:var(--warn);}

/* ---------------------------------------------------------------- cards */
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(252px,1fr));gap:15px;margin:.6rem 0 1.1rem;}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:18px 20px 19px;
box-shadow:var(--shadow);transition:transform .25s var(--ease),box-shadow .25s,border-color .25s;}
.card:hover{transform:translateY(-4px);box-shadow:var(--shadow-lg);border-color:var(--line2);}
.card .tag{display:inline-flex;align-items:center;gap:.45rem;color:var(--accent-d);font:500 10px var(--mono);
letter-spacing:.16em;margin-bottom:.55rem;text-transform:uppercase;}
.card .tag::before{content:"";width:6px;height:6px;border-radius:50%;background:var(--accent);}
.card h4{color:var(--ink);font:600 1.18rem var(--display);letter-spacing:-.02em;margin:0 0 .4rem;}
.card p{color:var(--muted);font-size:.89rem;line-height:1.58;margin:0;}

/* ------------------------------------------------------- sample gallery */
.thumb{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:10px;
height:100%;display:flex;flex-direction:column;box-shadow:var(--shadow);
transition:transform .25s var(--ease),border-color .25s,box-shadow .25s;}
.thumb:hover{transform:translateY(-4px);border-color:var(--line2);box-shadow:var(--shadow-lg);}
.thumb .ph{overflow:hidden;border-radius:11px;background:var(--mount);}
.thumb img{width:100%;display:block;aspect-ratio:3/2;object-fit:cover;transition:transform .55s var(--ease);}
.thumb:hover img{transform:scale(1.06);}
.thumb .t{color:var(--ink);font:600 1.04rem var(--display);letter-spacing:-.01em;margin:.7rem .2rem 0;}
/* Both text blocks reserve exactly two lines. Streamlit columns do not
   stretch their children, so equal reserved heights are the only way the
   buttons under the cards line up across a row. */
.thumb .h{color:var(--muted);font-size:.8rem;line-height:1.45;margin:.2rem .2rem 0;min-height:2.9em;}
.thumb .y{color:var(--accent-d);font:10.5px/1.4 var(--mono);margin:.45rem .2rem .1rem;
letter-spacing:.04em;min-height:2.8em;}

/* --------------------------------------------------------- ribbon/footer */
.ribbon{display:flex;flex-wrap:wrap;gap:10px 0;border-top:1px solid var(--line);
border-bottom:1px solid var(--line);padding:18px 0;margin:1.6rem 0;}
.ribbon span{flex:1 1 130px;display:flex;flex-direction:column;gap:4px;border-left:1px solid var(--line);
padding-left:18px;}
.ribbon span:first-child{border-left:0;padding-left:0;}
.ribbon i{color:var(--faint);font:500 10px var(--mono);letter-spacing:.15em;text-transform:uppercase;font-style:normal;}
.ribbon b{color:var(--ink);font:600 1.75rem/1 var(--display);letter-spacing:-.03em;}
.pf-foot{border-top:1px solid var(--line);margin-top:2.8rem;padding:1.15rem 0 2rem;color:var(--faint);
font:12px var(--mono);display:flex;flex-wrap:wrap;gap:8px 26px;align-items:center;}
.pf-foot a{color:var(--accent-d);text-decoration:none;border-bottom:1px solid transparent;transition:border-color .18s;}
.pf-foot a:hover{border-bottom-color:var(--accent-d);}

/* ---------------------------------------------------------------- phones */
@media (max-width:860px){
.block-container{padding-left:1rem;padding-right:1rem;}
.pf-title{font-size:2rem;gap:.55rem;}
.mark{grid-template-columns:repeat(3,7px);}.mark i{width:7px;height:7px;}
.hero h1{letter-spacing:-.035em;}
.hero .lede{font-size:1rem;}
div[role="radiogroup"]{gap:.05rem 1rem;}
label[data-testid="stRadioOption"] p,div[role="radiogroup"]>label p{font-size:.86rem;}
.strip .fr{width:150px;}
.sheet{gap:10px;padding:12px;}
.edge{gap:4px 18px;padding:20px 12px;font-size:11.5px;}
.chip{min-width:100px;padding:10px 12px;}.chip .v{font-size:1.15rem;}
.ribbon{gap:18px 0;}.ribbon span{flex-basis:46%;}.ribbon b{font-size:1.3rem;}
.stack{height:310px;margin-top:.4rem;}.stack figure{width:62%;}.stack .p3{top:110px;}
.cards{grid-template-columns:1fr;}
}
@media (prefers-reduced-motion:no-preference){.strip .frames{scroll-behavior:smooth;}}
@media (prefers-reduced-motion:reduce){
*,*::before,*::after{animation:none!important;transition:none!important;}
.dev{opacity:1;filter:none;transform:none;}
}
</style>
"""

CSS = _CSS.replace("__FONTS__", FONTS)


def _compact(markup: str) -> str:
    """Markdown treats blank/indented lines specially; flatten the HTML first."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def inject() -> None:
    st.markdown(_compact(CSS), unsafe_allow_html=True)


MARK = "<span class='mark'>" + "<i></i>" * 9 + "</span>"


def logo_html() -> str:
    return f"<div class='side-logo'>{MARK}PixelForge</div>"


def brand_html() -> str:
    """Compact wordmark for the landing page, where the hero carries the pitch."""
    return _compact(f"<div class='pf-head dev d1'><div class='pf-title'>{MARK}PixelForge</div></div>")


def header_html(subtitle: str = "") -> str:
    text = subtitle or ("A computer vision darkroom. Pick an algorithm, tune it, "
                        "and compare the result with the original.")
    return _compact(f"""
    <div class='pf-head dev d1'><div>
    <div class='pf-title'>{MARK}PixelForge</div>
    <div class='pf-sub'>{html.escape(text)}</div>
    </div></div>""")


def hero_html(op_count: int, mode_count: int) -> str:
    """The landing headline. It develops in like a print."""
    return _compact(f"""
    <div class='hero'>
    <div class='eyebrow dev d1'>Classical computer vision &middot; no neural networks</div>
    <h1 class='dev d2'>Develop images<br>like <em>film</em>.</h1>
    <div class='lede dev d3'>Drop in a photo, stack algorithms, and watch every stage develop.
    <b>{op_count} operations</b> across {mode_count} modes, every result scored, every pipeline
    exportable as runnable Python &mdash; and nothing ever leaves your machine.</div>
    </div>""")


def prints_html(prints: list[tuple[str, str, str]]) -> str:
    """Up to three tilted prints for the hero: ``(data_uri, title, tag)``, back to front."""
    cells = "".join(
        f"<figure class='p{i}'><img src='{uri}' alt='{html.escape(title)}'>"
        f"<figcaption>{html.escape(title)}<span>{html.escape(tag)}</span></figcaption></figure>"
        for i, (uri, title, tag) in enumerate(prints[:3], 1)
    )
    # the reveal animation ends on transform:none, so it goes on the wrapper:
    # on the figures themselves it would cancel their rotation
    return _compact(f"<div class='stack dev d3'>{cells}</div>")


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
        return _compact(f"<div class='strip dev d2'><div class='frames'>{body}</div></div>")
    return _compact(f"<div class='sheet'>{body}</div>")


def chips_html(items: list[tuple[str, str, str, str]]) -> str:
    """Metric chips: ``(key, value, note, tone)`` where tone is '', 'good' or 'warn'."""
    cells = "".join(
        f"<div class='chip {tone}'><div class='k'>{html.escape(k)}</div>"
        f"<div class='v'>{html.escape(str(v))}</div><div class='n'>{html.escape(note)}</div></div>"
        for k, v, note, tone in items
    )
    return _compact(f"<div class='chips'>{cells}</div>")


def cards_html(items: list[tuple[str, str, str]]) -> str:
    """Feature cards: ``(tag, title, body)``."""
    cells = "".join(
        f"<div class='card'><span class='tag'>{html.escape(tag)}</span>"
        f"<h4>{html.escape(title)}</h4><p>{html.escape(body)}</p></div>"
        for tag, title, body in items
    )
    return _compact(f"<div class='cards'>{cells}</div>")


def thumb_html(uri: str, title: str, hint: str, suggests: str) -> str:
    return _compact(f"""
    <div class='thumb'><div class='ph'><img src='{uri}' alt='{html.escape(title)}'></div>
    <div class='t'>{html.escape(title)}</div><div class='h'>{html.escape(hint)}</div>
    <div class='y'>try: {html.escape(suggests)}</div></div>""")


def ribbon_html(items: list[tuple[str, str]]) -> str:
    cells = "".join(
        f"<span><i>{html.escape(k)}</i><b>{html.escape(str(v))}</b></span>" for k, v in items
    )
    return _compact(f"<div class='ribbon dev d4'>{cells}</div>")


def footer_html(op_count: int) -> str:
    return _compact(f"""
    <div class='pf-foot'>
    <span>PixelForge &mdash; {op_count} classical computer-vision operations, no neural networks.</span>
    <span>Runs entirely in this browser session: no uploads are stored.</span>
    <a href='{GITHUB_URL}' target='_blank' rel='noopener noreferrer'>Source on GitHub</a>
    </div>""")
