// Small DOM toolkit, icons, parameter controls, a markdown+maths renderer and SVG charts.
// User-supplied text (file names) only ever goes through textContent; `html` is
// reserved for our own icon markup and for markdown we escape ourselves.

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "dataset") Object.assign(node.dataset, v);
    else if (k === "style" && typeof v === "object") Object.assign(node.style, v);
    else if (k === "html") node.innerHTML = v;
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const child of children.flat(Infinity)) {
    if (child == null || child === false) continue;
    node.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return node;
}

export const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// ------------------------------------------------------------------ icons
const I = {
  upload: '<path d="M12 15V4m0 0L8 8m4-4 4 4"/><path d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>',
  download: '<path d="M12 4v11m0 0-4-4m4 4 4-4"/><path d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>',
  image: '<rect x="3" y="4" width="18" height="16" rx="2.5"/><circle cx="9" cy="10" r="1.8"/><path d="m21 16-5-5-9 9"/>',
  camera: '<path d="M4 8h3l2-3h6l2 3h3a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z"/><circle cx="12" cy="13" r="3.5"/>',
  aperture: '<circle cx="12" cy="12" r="9"/><path d="m14.3 3.3-4 7m9.4-3-8 0m6 8.7-4-7m-6.4 6.7 8 0m-10-5 4 7"/>',
  undo: '<path d="M9 14 4 9l5-5"/><path d="M4 9h11a5 5 0 0 1 0 10h-3"/>',
  redo: '<path d="m15 14 5-5-5-5"/><path d="M20 9H9a5 5 0 0 0 0 10h3"/>',
  link: '<path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1 1"/><path d="M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1-1"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  x: '<path d="M6 6l12 12M18 6 6 18"/>',
  eye: '<path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
  eyeOff: '<path d="M3 3l18 18"/><path d="M10.6 6.1A9.8 9.8 0 0 1 12 6c6.4 0 10 6 10 6a17 17 0 0 1-3.2 3.8M6.6 6.6A17 17 0 0 0 2 12s3.6 6 10 6a9.6 9.6 0 0 0 4.4-1"/>',
  search: '<circle cx="11" cy="11" r="6.5"/><path d="m20 20-4.2-4.2"/>',
  grip: '<circle cx="9" cy="6" r="1"/><circle cx="15" cy="6" r="1"/><circle cx="9" cy="12" r="1"/><circle cx="15" cy="12" r="1"/><circle cx="9" cy="18" r="1"/><circle cx="15" cy="18" r="1"/>',
  chevronDown: '<path d="m6 9 6 6 6-6"/>',
  chevronRight: '<path d="m9 6 6 6-6 6"/>',
  arrowRight: '<path d="M5 12h14m-5-5 5 5-5 5"/>',
  sliders: '<path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0"/><circle cx="16" cy="6" r="2"/><circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/>',
  columns: '<rect x="3" y="4" width="7" height="16" rx="1.5"/><rect x="14" y="4" width="7" height="16" rx="1.5"/>',
  book: '<path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v15H6.5A2.5 2.5 0 0 0 4 20.5z"/><path d="M4 20.5A2.5 2.5 0 0 0 6.5 23H20v-5"/>',
  keyboard: '<rect x="2.5" y="6" width="19" height="12" rx="2"/><path d="M6 10h0m4 0h0m4 0h0m4 0h0M7 14h10"/>',
  code: '<path d="m8 8-4 4 4 4m8-8 4 4-4 4M14 5l-4 14"/>',
  copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/>',
  check: '<path d="m5 12 5 5L20 7"/>',
  menu: '<path d="M4 7h16M4 12h16M4 17h16"/>',
  layers: '<path d="m12 3 9 5-9 5-9-5z"/><path d="m3 13 9 5 9-5"/>',
  chart: '<path d="M4 20V10m6 10V4m6 16v-7m4 7H3"/>',
  reset: '<path d="M4 4v6h6"/><path d="M5.6 15a7 7 0 1 0 1.6-7.4L4 10"/>',
  fit: '<path d="M4 9V5a1 1 0 0 1 1-1h4m6 0h4a1 1 0 0 1 1 1v4m0 6v4a1 1 0 0 1-1 1h-4m-6 0H5a1 1 0 0 1-1-1v-4"/>',
  zoomIn: '<circle cx="11" cy="11" r="6.5"/><path d="m20 20-4.2-4.2M11 8v6M8 11h6"/>',
  zoomOut: '<circle cx="11" cy="11" r="6.5"/><path d="m20 20-4.2-4.2M8 11h6"/>',
  splitArrows: '<path d="m8 8-4 4 4 4m8-8 4 4-4 4"/>',
  trash: '<path d="M4 7h16M9 7V4h6v3m-8 0 1 13h8l1-13"/>',
  play: '<path d="M7 5v14l11-7z"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-8h0"/>',
  trophy: '<path d="M8 4h8v5a4 4 0 0 1-8 0zM8 6H4a3 3 0 0 0 4 4m8-4h4a3 3 0 0 1-4 4M12 13v4m-4 3h8"/>',
  flask: '<path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 1.7 3h10.6a2 2 0 0 0 1.7-3l-5-9V3"/><path d="M7 15h10"/>',
  // categories
  crop: '<path d="M6 2v14a2 2 0 0 0 2 2h14"/><path d="M2 6h14a2 2 0 0 1 2 2v14"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.9 4.9l1.4 1.4m11.4 11.4 1.4 1.4M2 12h2m16 0h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
  droplet: '<path d="M12 3s6 6.5 6 11a6 6 0 0 1-12 0c0-4.5 6-11 6-11z"/>',
  zigzag: '<path d="m3 17 4-8 4 6 4-10 6 12"/>',
  pie: '<path d="M12 3v9h9"/><path d="M20.5 15.5A9 9 0 1 1 8.5 3.7"/>',
  circles: '<circle cx="8" cy="9" r="4.5"/><circle cx="16" cy="9" r="4.5"/><circle cx="12" cy="16" r="4.5"/>',
  wave: '<path d="M2 12c2-5 4-5 6 0s4 5 6 0 4-5 6 0 2 3 2 3"/>',
  crosshair: '<circle cx="12" cy="12" r="8"/><path d="M12 2v4m0 12v4M2 12h4m12 0h4"/><circle cx="12" cy="12" r="1.5"/>',
  sparkles: '<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/><path d="M19 15l.8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z"/>',
};

export const CATEGORY_ICONS = {
  Basic: "crop", Enhance: "sun", Filters: "droplet", Edges: "zigzag", Segment: "pie",
  Morphology: "circles", Frequency: "wave", Detect: "crosshair", Effects: "sparkles",
};

export function icon(name, size = 18) {
  return `<svg class="ic" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" ` +
    `stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${I[name] || ""}</svg>`;
}

export function hydrateIcons(root = document) {
  for (const node of $$("[data-icon]", root)) {
    if (!node.firstElementChild) node.innerHTML = icon(node.dataset.icon, +(node.dataset.size || 18));
  }
}

// --------------------------------------------------------------- controls
const decimals = (step) => (String(step).split(".")[1] || "").length;

function rangeControl(spec, value, onInput, onCommit) {
  const isInt = spec.kind === "int";
  const step = spec.step || (isInt ? 1 : 0.1);
  const fmt = (v) => (isInt ? String(Math.round(v)) : Number(v).toFixed(Math.max(decimals(step), 1)));
  const range = el("input", { type: "range", min: spec.min, max: spec.max, step, value, "aria-label": spec.label });
  const num = el("input", { type: "number", class: "ctl-num", min: spec.min, max: spec.max, step, value: fmt(value),
                            "aria-label": `${spec.label} value` });
  const paint = () => range.style.setProperty("--p", `${((range.value - spec.min) / (spec.max - spec.min)) * 100}%`);
  const parse = (v) => (isInt ? parseInt(v, 10) : parseFloat(v));
  let dragging = false;
  range.addEventListener("input", () => {
    if (!dragging) { dragging = true; onCommit("start"); }
    num.value = fmt(range.value); paint(); onInput(parse(range.value));
  });
  range.addEventListener("change", () => { dragging = false; onCommit("end"); });
  num.addEventListener("change", () => {
    let v = parse(num.value);
    if (Number.isNaN(v)) v = parse(range.value);
    v = Math.min(spec.max, Math.max(spec.min, v));
    if (isInt && spec.step > 1) v = spec.min + Math.round((v - spec.min) / spec.step) * spec.step;
    range.value = v; num.value = fmt(v); paint();
    onCommit("start"); onInput(parse(range.value)); onCommit("end");
  });
  paint();
  return el("div", { class: "ctl ctl-range", title: spec.help || null },
    el("div", { class: "ctl-head" }, el("label", {}, spec.label), num), range);
}

function selectControl(spec, value, onInput, onCommit) {
  const short = spec.options.length <= 4 && spec.options.join("").length <= 30;
  const pick = (v) => { onCommit("start"); onInput(v); onCommit("end"); };
  if (short) {
    const seg = el("div", { class: "seg", role: "radiogroup", "aria-label": spec.label });
    for (const opt of spec.options) {
      seg.append(el("button", { type: "button", "aria-pressed": String(opt === value), onclick: () => {
        for (const b of seg.children) b.setAttribute("aria-pressed", String(b === btnFor(opt)));
        pick(opt);
      } }, opt));
    }
    const btnFor = (opt) => [...seg.children].find((b) => b.textContent === opt);
    return el("div", { class: "ctl", title: spec.help || null }, el("div", { class: "ctl-head" }, el("label", {}, spec.label)), seg);
  }
  const select = el("select", { "aria-label": spec.label, onchange: (e) => pick(e.target.value) },
    spec.options.map((opt) => el("option", { value: opt, selected: opt === value }, opt)));
  return el("div", { class: "ctl", title: spec.help || null },
    el("div", { class: "ctl-head" }, el("label", {}, spec.label)), el("div", { class: "select" }, select));
}

export function switchEl(checked, onToggle, label) {
  const sw = el("button", { type: "button", class: "switch", role: "switch", "aria-checked": String(!!checked),
                            "aria-label": label || null }, el("i"));
  sw.addEventListener("click", () => {
    const next = sw.getAttribute("aria-checked") !== "true";
    sw.setAttribute("aria-checked", String(next));
    onToggle(next);
  });
  return sw;
}

function boolControl(spec, value, onInput, onCommit) {
  const sw = switchEl(value, (v) => { onCommit("start"); onInput(v); onCommit("end"); }, spec.label);
  return el("label", { class: "ctl ctl-bool", title: spec.help || null }, el("span", {}, spec.label), sw);
}

// onCommit receives "start" before a change and "end" after it, so callers can
// take one undo snapshot per gesture rather than one per pixel of slider travel.
export function control(spec, value, onInput, onCommit = () => {}) {
  if (spec.kind === "int" || spec.kind === "float") return rangeControl(spec, value, onInput, onCommit);
  if (spec.kind === "select") return selectControl(spec, value, onInput, onCommit);
  return boolControl(spec, value, onInput, onCommit);
}

// --------------------------------------------------------- markdown + maths
function inline(text) {
  return text
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>");
}

export function renderMarkdown(src) {
  const math = [];
  const stash = (expr, display) => { math.push([expr, display]); return `\u0000${math.length - 1}\u0000`; };
  let text = String(src)
    .replace(/\$\$([\s\S]+?)\$\$/g, (_, m) => stash(m, true))
    .replace(/\$([^$\n]+?)\$/g, (_, m) => stash(m, false));
  text = escapeHtml(text);

  const out = [];
  let para = [], list = null, listTag = "";
  const flushPara = () => { if (para.length) out.push(`<p>${inline(para.join(" "))}</p>`); para = []; };
  const flushList = () => { if (list) out.push(`<${listTag}>${list.map((li) => `<li>${inline(li)}</li>`).join("")}</${listTag}>`); list = null; };
  for (const line of text.split("\n")) {
    const bullet = line.match(/^\s*[-*]\s+(.*)$/), numbered = line.match(/^\s*\d+\.\s+(.*)$/);
    if (!line.trim()) { flushPara(); flushList(); continue; }
    if (bullet || numbered) {
      flushPara();
      const tag = bullet ? "ul" : "ol";
      if (list && listTag !== tag) flushList();
      if (!list) { list = []; listTag = tag; }
      list.push((bullet || numbered)[1]);
    } else if (/^\u0000\d+\u0000$/.test(line.trim())) {
      flushPara(); flushList(); out.push(line.trim());
    } else { flushList(); para.push(line.trim()); }
  }
  flushPara(); flushList();
  return out.join("").replace(/\u0000(\d+)\u0000/g, (_, i) => {
    const [expr, display] = math[+i];
    if (window.katex) {
      try { return window.katex.renderToString(expr, { displayMode: display, throwOnError: false }); } catch { /* fall through */ }
    }
    return `<code>${escapeHtml(expr)}</code>`;
  });
}

// ------------------------------------------------------------------ charts
function path(values, w, h, peak) {
  const n = values.length;
  let d = `M0 ${h}`;
  for (let i = 0; i < n; i++) d += ` L${((i / (n - 1)) * w).toFixed(1)} ${(h - (values[i] / peak) * h).toFixed(1)}`;
  return d + ` L${w} ${h} Z`;
}

const CH = { R: "#d8452b", G: "#2f8f5b", B: "#3b6fd8", L: "#17150f" };

export function histogramSvg(base, out, { w = 280, h = 96 } = {}) {
  const series = (hist) => (hist.mode === "rgb" ? ["R", "G", "B"].map((k) => [k, hist[k]]) : [["L", hist.L]]);
  const all = [...series(base), ...series(out)].map(([, v]) => v);
  const peak = Math.max(1, ...all.map((v) => Math.max(...v.slice(1, 255))));   // ignore clipped extremes
  const ghost = series(base).map(([, v]) => `<path d="${path(v, w, h, peak)}" fill="#17150f" opacity=".07"/>`).join("");
  const lines = series(out).map(([k, v]) =>
    `<path d="${path(v, w, h, peak)}" fill="${CH[k]}" fill-opacity="${out.mode === "rgb" ? 0.16 : 0.14}" stroke="${CH[k]}" stroke-width="1.2"/>`).join("");
  return `<svg class="hist" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" role="img" aria-label="Histogram">${ghost}${lines}</svg>`;
}

export function lineChart(seriesList, { w = 420, h = 200, yMax = null, marks = [] } = {}) {
  const peak = yMax ?? Math.max(1e-9, ...seriesList.flatMap((s) => s.values));
  const n = Math.max(...seriesList.map((s) => s.values.length));
  const line = (vals) => vals.map((v, i) => `${i ? "L" : "M"}${((i / (n - 1)) * w).toFixed(1)} ${(h - (v / peak) * h).toFixed(1)}`).join(" ");
  const body = seriesList.map((s) => s.fill
    ? `<path d="${path(s.values, w, h, peak)}" fill="${s.color}" opacity="${s.opacity ?? 0.15}"/>`
    : `<path d="${line(s.values)}" fill="none" stroke="${s.color}" stroke-width="${s.width || 2}" ${s.dash ? 'stroke-dasharray="5 4"' : ""}/>`).join("");
  const ticks = marks.map((m) => `<line x1="${(m.x / (n - 1)) * w}" x2="${(m.x / (n - 1)) * w}" y1="0" y2="${h}" stroke="${m.color}" stroke-width="2" ${m.dash ? 'stroke-dasharray="5 4"' : ""}/>`).join("");
  const grid = [0.25, 0.5, 0.75].map((f) => `<line x1="0" x2="${w}" y1="${h * f}" y2="${h * f}" stroke="#17150f" opacity=".07"/>`).join("");
  return `<svg class="chart" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" role="img">${grid}${body}${ticks}</svg>`;
}

export function legend(items) {
  return el("div", { class: "legend" }, items.map(([color, label, dash]) =>
    el("span", {}, el("i", { style: { background: dash ? "transparent" : color, borderColor: color }, class: dash ? "dash" : "" }), label)));
}

// ------------------------------------------------------------------ toasts
export function toast(message, { action, onAction, tone = "", ms = 3600 } = {}) {
  const host = $("#toasts");
  const node = el("div", { class: `toast ${tone}` }, el("span", {}, message),
    action && el("button", { onclick: () => { onAction?.(); node.remove(); } }, action));
  host.append(node);
  requestAnimationFrame(() => node.classList.add("in"));
  setTimeout(() => { node.classList.remove("in"); setTimeout(() => node.remove(), 260); }, ms);
}

export function debounce(fn, ms) {
  let t;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

// Bring `child` into view inside `scroller` only. scrollIntoView would also
// scroll the page, which on a phone throws the canvas off screen.
export function revealIn(scroller, child, axis = "x") {
  if (!scroller || !child) return;
  const s = scroller.getBoundingClientRect(), c = child.getBoundingClientRect();
  if (axis === "x") {
    if (c.left < s.left || c.right > s.right) scroller.scrollLeft += c.left - s.left - (s.width - c.width) / 2;
  } else if (c.top < s.top || c.bottom > s.bottom) {
    scroller.scrollTop += c.top - s.top - (s.height - c.height) / 2;
  }
}

export const fmtMs = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : ms >= 10 ? `${ms.toFixed(0)} ms` : `${ms.toFixed(1)} ms`);

export function preload(src) {
  return new Promise((resolve) => {
    if (!src) return resolve();
    const img = new Image();
    img.onload = img.onerror = () => resolve();
    img.src = src;
  });
}
