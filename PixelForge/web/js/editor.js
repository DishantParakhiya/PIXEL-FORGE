// The Edit workspace: tools (left), canvas (centre), inspector (right), timeline (bottom).

import { $, el, icon, control, histogramSvg, legend, fmtMs, preload, revealIn, CATEGORY_ICONS, toast, hydrateIcons } from "./ui.js";
import {
  state, on, addStep, setSteps, removeStep, moveStep, toggleStep, select, setParam, resetParams,
  selectedStep, checkpoint, requestRun, emit,
} from "./store.js";

// ======================================================================= tools
let toolQuery = "";
const collapsed = new Set();

function renderTools() {
  const host = $("#tools");
  const cat = state.catalogue;
  const search = el("div", { class: "search" },
    el("span", { html: icon("search", 16) }),
    el("input", {
      id: "tool-search", type: "search", placeholder: `Search ${Object.keys(cat.ops).length} tools`,
      value: toolQuery, autocomplete: "off", "aria-label": "Search tools",
      oninput: (e) => { toolQuery = e.target.value; renderToolList(); },
      onkeydown: (e) => {
        if (e.key === "Enter") { const first = $("#tool-list .tool"); first?.click(); }
        if (e.key === "Escape") { e.target.value = ""; toolQuery = ""; renderToolList(); e.target.blur(); }
      },
    }),
    el("kbd", {}, "/"));

  const recipes = el("div", { class: "recipes" },
    el("div", { class: "panel-label" }, "Recipes"),
    el("div", { class: "chips" }, Object.keys(cat.presets).map((name) =>
      el("button", { class: "chip", title: cat.presets[name].map((s) => s.op).join(" → "),
                     onclick: () => loadRecipe(name) }, name))));

  host.replaceChildren(search, el("div", { class: "tools-scroll" }, recipes,
    el("div", { class: "panel-label" }, "Tools"), el("div", { id: "tool-list" })));
  renderToolList();
}

function renderToolList() {
  const list = $("#tool-list");
  if (!list) return;
  const cat = state.catalogue;
  const q = toolQuery.trim().toLowerCase();
  const groups = [];
  for (const group of cat.categories) {
    const ops = group.ops.filter((n) => !q || `${n} ${cat.ops[n].blurb} ${group.name}`.toLowerCase().includes(q));
    if (!ops.length) continue;
    const open = q || !collapsed.has(group.name);
    groups.push(el("section", { class: `tool-group${open ? " open" : ""}` },
      el("button", { class: "group-head", "aria-expanded": String(!!open), onclick: () => {
        collapsed.has(group.name) ? collapsed.delete(group.name) : collapsed.add(group.name);
        renderToolList();
      } },
        el("span", { class: "cat-ic", html: icon(CATEGORY_ICONS[group.name], 16) }),
        el("span", { class: "group-name" }, group.name),
        el("span", { class: "count" }, ops.length),
        el("span", { class: "chev", html: icon("chevronDown", 14) })),
      open && el("div", { class: "group-body" }, ops.map((name) =>
        el("button", { class: "tool", title: `Add ${name}`, onclick: () => addTool(name) },
          el("span", { class: "tool-text" }, el("b", {}, name), el("small", {}, cat.ops[name].blurb)),
          el("span", { class: "tool-add", html: icon("plus", 15) }))))));
  }
  list.replaceChildren(...(groups.length ? groups : [el("p", { class: "empty-note" }, `No tool matches “${toolQuery}”.`)]));
}

function addTool(name) {
  if (!state.image) return;
  addStep(name);
  document.body.classList.remove("tools-open");
}

function loadRecipe(name) {
  const had = state.steps.length;
  setSteps(state.catalogue.presets[name]);
  if (window.innerWidth < 900) window.scrollTo({ top: 0, behavior: "smooth" });   // show the canvas, not the panel
  toast(`Loaded “${name}”`, had ? { action: "Undo", onAction: () => emit("undo") } : {});
}

// ====================================================================== canvas
const view = { zoom: 1, fit: true, panX: 0, panY: 0, split: 50, peek: false };
const VIEWS = [["split", "Split", "columns"], ["result", "After", "image"], ["before", "Before", "eye"],
               ["difference", "Difference", "layers"], ["spectrum", "Spectrum", "wave"]];

function renderStageBar() {
  const res = state.result;
  const hasSpectrum = !!res?.spectrum;
  const bar = $("#stage-bar");
  bar.replaceChildren(
    el("div", { class: "seg dark", role: "radiogroup", "aria-label": "View" }, VIEWS.map(([key, label, ic]) =>
      el("button", {
        "aria-pressed": String(state.view === key), disabled: key === "spectrum" && !hasSpectrum,
        title: key === "spectrum" && !hasSpectrum ? "Select a Fourier Filter stage to see its spectrum" : label,
        onclick: () => setView(key),
      }, el("span", { html: icon(ic, 15) }), el("span", { class: "hide-sm" }, label)))),
    el("div", { class: "zoom" },
      el("button", { class: "icon-btn dark", "aria-label": "Zoom out", onclick: () => zoomBy(1 / 1.25), html: icon("zoomOut", 16) }),
      el("button", { class: "zoom-read", title: "Toggle fit / 100%", onclick: () => (view.fit ? setZoom(1) : fitView()) },
        `${Math.round(view.zoom * 100)}%`),
      el("button", { class: "icon-btn dark", "aria-label": "Zoom in", onclick: () => zoomBy(1.25), html: icon("zoomIn", 16) }),
      el("button", { class: "icon-btn dark", "aria-label": "Fit to screen", onclick: fitView, html: icon("fit", 16) })));
}

export function setView(key) {
  if (key === "spectrum" && !state.result?.spectrum) return;
  const needsRun = (key === "difference") !== (state.view === "difference");
  state.view = key;
  renderStageBar();
  paintCanvas();
  if (needsRun) requestRun();
}

function stageName() {
  const step = selectedStep();
  return step ? step.op : "Original";
}

function baseLabel() {
  const res = state.result;
  return res?.base ? "Previous stage" : "Original";
}

async function paintCanvas() {
  const res = state.result;
  const frame = $("#frame"), pair = $("#pair"), spectra = $("#spectra");
  const base = $("#layer-base"), out = $("#layer-out");
  if (!state.image) return;

  const baseSrc = res?.base || state.image.original;
  const outSrc = res ? res.image : state.image.original;
  const [bw, bh] = res?.base_size || state.image.size;
  const [ow, oh] = res?.size || state.image.size;
  const sameShape = Math.abs(ow / oh - bw / bh) < 0.02;
  const mode = view.peek ? "before" : state.view;

  spectra.hidden = mode !== "spectrum";
  if (mode === "spectrum" && res?.spectrum) {
    const s = res.spectrum;
    spectra.replaceChildren(...[["Magnitude spectrum", s.spectrum, "log(1 + |F|), DC at centre"],
      ["Filter H(u, v)", s.mask, "white keeps, black removes"],
      ["After the mask", s.filtered, `${s.energy_kept}% of energy kept`],
      ["Result", res.image, "back in the spatial domain"]].map(([t, src, sub]) =>
      el("figure", {}, el("img", { src, alt: t }), el("figcaption", {}, el("b", {}, t), el("small", {}, sub)))));
    frame.hidden = true; pair.hidden = true;
    renderHud();
    return;
  }

  const sideBySide = !sameShape && (mode === "split" || mode === "difference");
  pair.hidden = !sideBySide;
  frame.hidden = sideBySide;
  if (sideBySide) {
    pair.replaceChildren(
      el("figure", {}, el("img", { src: baseSrc, alt: "Before" }), el("figcaption", {}, `${baseLabel()} · ${bw}×${bh}`)),
      el("figure", {}, el("img", { src: outSrc, alt: "After" }), el("figcaption", {}, `${stageName()} · ${ow}×${oh}`)));
    renderHud("Shapes differ, so the two are shown side by side");
    return;
  }

  const showOut = mode === "difference" ? (res?.difference || outSrc) : outSrc;
  await Promise.all([preload(baseSrc), preload(showOut)]);   // swap only decoded images: no flicker
  base.src = baseSrc;
  out.src = showOut;
  frame.style.width = `${ow}px`;
  frame.style.height = `${oh}px`;
  frame.dataset.mode = mode;
  $("#tag-l").textContent = baseLabel();
  $("#tag-r").textContent = mode === "difference" ? "Difference" : stageName();
  if (view.fit) fitView(false); else applyTransform();
  renderHud(mode === "difference" && res?.mean_delta != null ? `mean change ${res.mean_delta} levels` : "");
}

function renderHud(extra = "") {
  const hud = $("#hud");
  const step = selectedStep();
  const meta = step && state.stageMeta[step.uid];
  const idx = step ? state.steps.indexOf(step) + 1 : 0;
  hud.replaceChildren(el("span", { class: "hud-chip" },
    el("b", {}, step ? `${idx}. ${step.op}` : "Original"),
    meta && el("span", {}, fmtMs(meta.ms)),
    step && !step.on && el("span", { class: "off" }, "switched off"),
    meta?.error && el("span", { class: "err" }, "failed"),
    extra && el("span", {}, extra)));
}

function applyTransform() {
  const frame = $("#frame");
  frame.style.transform = `translate(calc(-50% + ${view.panX}px), calc(-50% + ${view.panY}px)) scale(${view.zoom})`;
  frame.style.setProperty("--split", `${view.split}%`);
  frame.style.setProperty("--inv", 1 / view.zoom);
  frame.classList.toggle("px", view.zoom >= 2.5);      // show real pixels when zoomed right in
  const read = $(".zoom-read");
  if (read) read.textContent = `${Math.round(view.zoom * 100)}%`;
}

function fitZoom() {
  const inner = $("#stage-inner"), frame = $("#frame");
  const w = parseFloat(frame.style.width) || state.image.size[0];
  const h = parseFloat(frame.style.height) || state.image.size[1];
  const pad = window.innerWidth < 900 ? 24 : 64;
  return Math.min((inner.clientWidth - pad) / w, (inner.clientHeight - pad) / h, 2);
}

export function fitView(paint = true) {
  if (!state.image) return;                     // the studio can open a beat before its image arrives
  view.fit = true; view.panX = 0; view.panY = 0;
  view.zoom = Math.max(0.05, fitZoom());
  applyTransform();
  if (paint) renderStageBar();
}

function setZoom(z, cx = 0, cy = 0) {
  const next = Math.min(8, Math.max(0.05, z));
  view.panX = (view.panX - cx) * (next / view.zoom) + cx;   // keep the point under the cursor still
  view.panY = (view.panY - cy) * (next / view.zoom) + cy;
  view.zoom = next;
  view.fit = false;
  applyTransform();
}
export const zoomBy = (f) => setZoom(view.zoom * f);
export const zoomActual = () => setZoom(1);

function bindCanvas() {
  const inner = $("#stage-inner"), frame = $("#frame");
  let drag = null;

  inner.addEventListener("wheel", (e) => {
    if (!state.image) return;
    e.preventDefault();
    const r = inner.getBoundingClientRect();
    setZoom(view.zoom * Math.exp(-e.deltaY * 0.0015), e.clientX - r.left - r.width / 2, e.clientY - r.top - r.height / 2);
  }, { passive: false });

  inner.addEventListener("pointerdown", (e) => {
    if (frame.hidden || e.button !== 0) return;
    const onFrame = frame.contains(e.target);
    const splitting = state.view === "split" && onFrame && (e.target.closest("#knob") || view.zoom <= fitZoom() * 1.02);
    drag = { kind: splitting ? "split" : "pan", x: e.clientX, y: e.clientY, panX: view.panX, panY: view.panY };
    inner.setPointerCapture(e.pointerId);
    inner.classList.add(splitting ? "splitting" : "panning");
    if (splitting) moveSplit(e.clientX);
  });
  inner.addEventListener("pointermove", (e) => {
    if (!drag) return;
    if (drag.kind === "split") moveSplit(e.clientX);
    else { view.panX = drag.panX + e.clientX - drag.x; view.panY = drag.panY + e.clientY - drag.y; view.fit = false; applyTransform(); }
  });
  const end = () => { drag = null; inner.classList.remove("splitting", "panning"); };
  inner.addEventListener("pointerup", end);
  inner.addEventListener("pointercancel", end);
  inner.addEventListener("dblclick", () => (view.fit ? setZoom(1) : fitView()));

  new ResizeObserver(() => { if (view.fit && state.image) fitView(false); }).observe(inner);
}

function moveSplit(clientX) {
  const r = $("#frame").getBoundingClientRect();
  view.split = Math.min(100, Math.max(0, ((clientX - r.left) / r.width) * 100));
  $("#frame").style.setProperty("--split", `${view.split}%`);
}

export function peek(onOff) {
  if (view.peek === onOff) return;
  view.peek = onOff;
  paintCanvas();
}

// =================================================================== timeline
function renderTimeline() {
  const host = $("#timeline");
  if (!state.image) { host.replaceChildren(); return; }
  const active = state.steps.filter((s) => s.on);
  const total = active.reduce((sum, s) => sum + (state.stageMeta[s.uid]?.ms || 0), 0);

  const original = el("button", { class: `tl-card original${state.selected === null ? " sel" : ""}`,
                                  onclick: () => select(null), "aria-label": "Inspect the original" },
    el("div", { class: "tl-thumb" }, el("img", { src: state.image.original, alt: "" })),
    el("div", { class: "tl-label" }, el("b", {}, "Original"), el("small", {}, `${state.image.info.width}×${state.image.info.height}`)));

  const cards = state.steps.map((step, i) => {
    const meta = state.stageMeta[step.uid];
    const card = el("div", {
      class: `tl-card${state.selected === step.uid ? " sel" : ""}${step.on ? "" : " off"}${meta?.error ? " err" : ""}`,
      draggable: "true", tabindex: "0", role: "button", "aria-label": `Stage ${i + 1}: ${step.op}`,
      dataset: { uid: step.uid },
      onclick: (e) => { if (!e.target.closest(".tl-tools")) select(step.uid); },
      onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(step.uid); } },
    },
      el("div", { class: "tl-thumb" }, meta?.thumb ? el("img", { src: meta.thumb, alt: "" }) : el("span", { class: "tl-wait" }),
        el("span", { class: "tl-num" }, i + 1)),
      el("div", { class: "tl-label" }, el("b", {}, step.op), el("small", {}, step.on ? (meta ? fmtMs(meta.ms) : "…") : "off")),
      el("div", { class: "tl-tools" },
        el("button", { "aria-label": step.on ? "Switch off" : "Switch on", title: step.on ? "Switch off (H)" : "Switch on (H)",
                       onclick: () => toggleStep(step.uid), html: icon(step.on ? "eye" : "eyeOff", 14) }),
        el("button", { "aria-label": "Remove", title: "Remove (Del)", onclick: () => removeStep(step.uid), html: icon("x", 14) })));
    bindDrag(card, step.uid);
    return card;
  });

  const track = el("div", { class: "tl-track" }, original,
    cards.map((c) => [el("span", { class: "tl-arrow", html: icon("chevronRight", 14) }), c]),
    el("span", { class: "tl-arrow", html: icon("chevronRight", 14) }),
    el("button", { class: "tl-add", onclick: () => { document.body.classList.add("tools-open"); $("#tool-search")?.focus(); } },
      el("span", { html: icon("plus", 18) }), el("span", {}, state.steps.length ? "Add tool" : "Add your first tool")));

  host.replaceChildren(
    el("div", { class: "tl-head" },
      el("span", { class: "panel-label" }, "Pipeline"),
      el("span", { class: "tl-meta" }, state.steps.length
        ? `${state.steps.length} stage${state.steps.length > 1 ? "s" : ""} · ${fmtMs(total)}`
        : "Click a tool or a recipe to begin"),
      state.steps.length > 0 && el("button", { class: "text-btn", onclick: () => setSteps([]) },
        el("span", { html: icon("trash", 14) }), "Clear")),
    track);
  revealIn(track, track.querySelector(".tl-card.sel"));
}

let dragUid = null;
function bindDrag(card, id) {
  card.addEventListener("dragstart", (e) => { dragUid = id; card.classList.add("dragging"); e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/plain", id); });
  card.addEventListener("dragend", () => { dragUid = null; card.classList.remove("dragging"); clearDropMarks(); });
  card.addEventListener("dragover", (e) => {
    if (!dragUid || dragUid === id) return;
    e.preventDefault();
    const r = card.getBoundingClientRect();
    clearDropMarks();
    card.classList.add(e.clientX < r.left + r.width / 2 ? "drop-before" : "drop-after");
  });
  card.addEventListener("drop", (e) => {
    e.preventDefault();
    if (!dragUid || dragUid === id) return;
    const after = card.classList.contains("drop-after");
    const target = state.steps.findIndex((s) => s.uid === id);
    const from = state.steps.findIndex((s) => s.uid === dragUid);
    let to = target + (after ? 1 : 0);
    if (from < to) to -= 1;
    moveStep(dragUid, to);
  });
}
const clearDropMarks = () => document.querySelectorAll(".drop-before,.drop-after").forEach((n) => n.classList.remove("drop-before", "drop-after"));

// ================================================================== inspector
function renderInspector() {
  const host = $("#inspector");
  if (!state.image) { host.replaceChildren(); return; }
  const step = selectedStep();
  host.replaceChildren(step ? stageInspector(step) : imageInspector(), el("div", { id: "insp-result" }));
  renderResult();
}

function imageInspector() {
  const info = state.image.info;
  const cat = state.catalogue;
  const starters = ["Edge hunter", "Ripple remover", "Low-light rescue", "Coin counter", "Portrait polish", "Newsprint"]
    .filter((n) => cat.presets[n]);
  return el("div", { class: "insp" },
    el("div", { class: "insp-head" }, el("span", { class: "cat-tag" }, el("span", { html: icon("image", 14) }), "Original"),
      el("h2", {}, info.name)),
    el("dl", { class: "facts" }, [["size", `${info.width} × ${info.height} px`], ["megapixels", `${info.megapixels} MP`],
      ["channels", info.channels], ["working copy", `${state.image.size[0]} px wide`]].map(([k, v]) => [el("dt", {}, k), el("dd", {}, v)])),
    el("div", { class: "insp-sec" }, el("div", { class: "panel-label" }, "Start a pipeline"),
      el("p", { class: "muted" }, state.steps.length
        ? "This is the untouched original. Click a stage in the pipeline below to edit it."
        : "Pick any tool on the left, or start from a recipe:"),
      el("div", { class: "starter-grid" }, starters.map((n) =>
        el("button", { class: "starter", onclick: () => loadRecipe(n) },
          el("b", {}, n), el("small", {}, cat.presets[n].map((s) => s.op).join(" → ")))))));
}

function stageInspector(step) {
  const op = state.catalogue.ops[step.op];
  const idx = state.steps.indexOf(step) + 1;
  let gesture = false;
  const commit = (phase) => {
    if (phase === "start" && !gesture) { checkpoint(); gesture = true; }
    if (phase === "end") gesture = false;
  };
  const controls = op.params.length
    ? op.params.map((p) => control(p, step.params[p.key] ?? p.default, (v) => setParam(step.uid, p.key, v), commit))
    : [el("p", { class: "muted" }, "This operation has no settings: it does one thing, exactly.")];
  return el("div", { class: "insp" },
    el("div", { class: "insp-head" },
      el("span", { class: "cat-tag" }, el("span", { html: icon(CATEGORY_ICONS[op.category], 14) }), `${op.category} · stage ${idx}`),
      el("h2", {}, op.name),
      el("p", { class: "blurb" }, op.blurb),
      el("div", { class: "insp-actions" },
        el("button", { class: "text-btn", onclick: () => emit("learn", op.name) }, el("span", { html: icon("book", 14) }), "How it works"),
        el("button", { class: "text-btn", onclick: () => toggleStep(step.uid) },
          el("span", { html: icon(step.on ? "eyeOff" : "eye", 14) }), step.on ? "Switch off" : "Switch on"))),
    el("div", { class: "insp-sec" },
      el("div", { class: "sec-head" }, el("span", { class: "panel-label" }, "Settings"),
        op.params.length > 0 && el("button", { class: "text-btn", onclick: () => resetParams(step.uid) },
          el("span", { html: icon("reset", 13) }), "Reset")),
      el("div", { class: "controls" }, controls)));
}

function renderResult() {
  const host = $("#insp-result");
  const res = state.result;
  if (!host || !res) return;
  const step = selectedStep();
  const m = res.metrics;
  const ssimTone = m.ssim > 0.9 ? "good" : m.ssim < 0.5 ? "warn" : "";
  const sharpTone = m.sharpness_ratio > 1.05 ? "good" : m.sharpness_ratio < 0.95 ? "warn" : "";
  const meta = step && state.stageMeta[step.uid];

  const parts = [];
  if (step) {
    parts.push(el("div", { class: "sec-head" }, el("span", { class: "panel-label" }, "Result"),
      el("div", { class: "seg tiny" }, [["original", "vs original"], ["previous", "vs previous"]].map(([k, label]) =>
        el("button", { "aria-pressed": String(state.compare === k), onclick: () => { state.compare = k; renderResult(); requestRun(); } }, label)))));
    parts.push(el("div", { class: "metrics" },
      metric("Similarity", m.ssim.toFixed(3), "SSIM · 1.0 = unchanged", ssimTone),
      metric("Fidelity", m.psnr == null ? "identical" : `${m.psnr.toFixed(1)} dB`, "PSNR"),
      metric("Pixels moved", `${m.changed.toFixed(1)}%`, "changed > 2 levels"),
      metric("Sharpness", `${m.sharpness_ratio.toFixed(2)}×`, "Laplacian variance", sharpTone)));
  }
  parts.push(el("div", { class: "sec-head" }, el("span", { class: "panel-label" }, "Histogram")));
  parts.push(el("div", { class: "hist-box", html: histogramSvg(res.hist.base, res.hist.out) }));
  const channels = res.hist.out.mode === "rgb"
    ? [["#d8452b", "red"], ["#2f8f5b", "green"], ["#3b6fd8", "blue"]] : [["#17150f", "luminance"]];
  parts.push(legend(step ? [["rgba(23,21,15,.18)", "before"], ...channels.map(([c, n]) => [c, `after · ${n}`])] : channels));

  if (meta) {
    parts.push(el("dl", { class: "facts small" },
      [["time", fmtMs(meta.ms)], ["output", `${meta.size[0]} × ${meta.size[1]}`], meta.note && ["result", meta.note]]
        .filter(Boolean).map(([k, v]) => [el("dt", {}, k), el("dd", {}, v)])));
  }
  if (res.spectrum) {
    parts.push(el("div", { class: "callout" }, el("span", { html: icon("wave", 16) }),
      el("div", {}, el("b", {}, `${res.spectrum.energy_kept}% of the energy kept`),
        el("small", {}, `Round-trip error ${res.spectrum.roundtrip.toExponential(1)}: the transform alone loses nothing. `),
        el("button", { class: "text-btn", onclick: () => setView("spectrum") }, "Open spectrum view"))));
  }
  if (res.measure) {
    parts.push(el("div", { class: "sec-head" }, el("span", { class: "panel-label" }, `${res.measure.length} objects measured`)));
    parts.push(el("div", { class: "table-wrap" }, el("table", { class: "measure" },
      el("thead", {}, el("tr", {}, ["#", "area", "perim.", "circ.", "solid."].map((h) => el("th", {}, h)))),
      el("tbody", {}, res.measure.slice(0, 40).map((r) => el("tr", {},
        [r["#"], r["area px"], r["perimeter px"], r.circularity, r.solidity].map((v) => el("td", {}, v))))))));
  }
  host.replaceChildren(el("div", { class: "insp-sec" }, parts));
}

const metric = (label, value, note, tone = "") =>
  el("div", { class: `metric ${tone}` }, el("span", {}, label), el("b", {}, value), el("small", {}, note));

// ======================================================================= boot
export function initEditor() {
  renderTools();
  renderStageBar();
  bindCanvas();
  hydrateIcons($("#stage"));

  on("image", () => { state.result = null; renderTimeline(); renderInspector(); paintCanvas(); fitView(false); renderStageBar(); });
  on("structure", () => { renderTimeline(); renderInspector(); });
  on("selection", () => { renderTimeline(); renderInspector(); });
  on("result", () => {
    if (state.view === "spectrum" && !state.result.spectrum) state.view = "split";
    renderTimeline(); renderResult(); renderStageBar(); paintCanvas();
  });
  on("busy", (b) => $("#busy").classList.toggle("on", b));
}

export function stepSelection(delta) {
  const ids = [null, ...state.steps.map((s) => s.uid)];
  const i = ids.indexOf(state.selected);
  const next = ids[Math.min(ids.length - 1, Math.max(0, i + delta))];
  select(next);
}
