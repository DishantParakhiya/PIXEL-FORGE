// The Learn workspace: every operation's theory, plus NumPy-vs-OpenCV experiments.

import { $, el, icon, control, renderMarkdown, lineChart, legend, debounce, toast, revealIn, CATEGORY_ICONS } from "./ui.js";
import { api } from "./api.js";
import { state } from "./store.js";

const EXPERIMENTS = {
  convolution: {
    title: "Convolution, by hand",
    intro: "A sliding weighted sum written in plain NumPy, run next to OpenCV's filter2D on your image. If the difference frame is black, the two compute the same thing.",
    controls: () => [
      { key: "kernel", label: "Kernel", kind: "select", options: state.catalogue.kernels, default: "Gaussian" },
      { key: "k", label: "Size (Gaussian and box)", kind: "int", min: 3, max: 15, step: 2, default: 5 },
      { key: "sigma", label: "Sigma (Gaussian)", kind: "float", min: 0.3, max: 5, step: 0.1, default: 1.2 },
    ],
  },
  equalization: {
    title: "Histogram equalization, by hand",
    intro: "Map every grey level through the cumulative histogram. The curve below is the mapping; a perfectly flat output histogram would make its cumulative a straight line.",
    controls: () => [],
  },
  otsu: {
    title: "Otsu's threshold, by hand",
    intro: "Try every threshold and keep the one that maximises the variance between the two classes it creates. The peak of the amber curve is the answer.",
    controls: () => [],
  },
};

let topic = { type: "op", name: null };
let query = "";
const expParams = {};
let seq = 0;

export function openLearn(name) {
  if (name) topic = { type: "op", name };
  renderLearn();
}

export function renderLearn() {
  if (!topic.name) topic = { type: "op", name: state.catalogue.categories[0].ops[0] };
  renderNav();
  renderArticle();
}

function renderNav() {
  const cat = state.catalogue;
  const q = query.trim().toLowerCase();
  const match = (n) => !q || `${n} ${cat.ops[n].blurb} ${cat.ops[n].theory}`.toLowerCase().includes(q);
  const groups = cat.categories.map((g) => [g, g.ops.filter(match)]).filter(([, ops]) => ops.length);
  const host = $("#learn-nav");
  host.replaceChildren(
    el("div", { class: "search" }, el("span", { html: icon("search", 16) }),
      el("input", { type: "search", placeholder: "Search the theory: eigenvalue, Fourier…", value: query,
                    "aria-label": "Search topics", oninput: (e) => { query = e.target.value; renderNav(); } })),
    el("div", { class: "learn-scroll" },
      !q && el("div", { class: "nav-group" }, el("div", { class: "panel-label" }, "Under the hood"),
        Object.entries(EXPERIMENTS).map(([key, exp]) => navItem(exp.title, "flask",
          topic.type === "exp" && topic.name === key, () => go({ type: "exp", name: key })))),
      groups.map(([g, ops]) => el("div", { class: "nav-group" },
        el("div", { class: "panel-label" }, el("span", { html: icon(CATEGORY_ICONS[g.name], 13) }), g.name),
        ops.map((n) => navItem(n, null, topic.type === "op" && topic.name === n, () => go({ type: "op", name: n }))))),
      q && !groups.length && el("p", { class: "empty-note" }, `Nothing mentions “${query}”.`)));
  revealIn(host.querySelector(".learn-scroll"), host.querySelector(".nav-item.active"), "y");
}

const navItem = (label, ic, active, onclick) =>
  el("button", { class: `nav-item${active ? " active" : ""}`, onclick }, ic && el("span", { html: icon(ic, 14) }), label);

function go(next) {
  topic = next;
  renderNav();
  renderArticle();
  $("#learn-article").scrollTop = 0;
}

function renderArticle() {
  const host = $("#learn-article");
  if (topic.type === "exp") return renderExperiment(host);
  const op = state.catalogue.ops[topic.name];
  const ops = state.catalogue.categories.flatMap((g) => g.ops);
  const i = ops.indexOf(op.name);
  host.replaceChildren(el("div", { class: "doc" },
    el("div", { class: "eyebrow" }, el("span", { html: icon(CATEGORY_ICONS[op.category], 14) }), op.category),
    el("h1", {}, op.name),
    el("p", { class: "lede" }, op.blurb),
    el("div", { class: "doc-actions" },
      el("button", { class: "btn primary", onclick: () => document.dispatchEvent(new CustomEvent("pf:try", { detail: op.name })) },
        el("span", { html: icon("play", 15) }), "Try it on your image")),
    el("div", { class: "prose", html: renderMarkdown(op.theory) }),
    op.params.length > 0 && el("section", { class: "doc-params" }, el("h2", {}, "Settings"),
      el("table", {}, el("thead", {}, el("tr", {}, ["Setting", "Range", "Default"].map((h) => el("th", {}, h)))),
        el("tbody", {}, op.params.map((p) => el("tr", {},
          el("td", {}, p.label),
          el("td", {}, p.kind === "select" ? p.options.join(", ") : p.kind === "bool" ? "on / off" : `${p.min} to ${p.max}`),
          el("td", {}, p.kind === "bool" ? (p.default ? "on" : "off") : String(p.default))))))),
    el("nav", { class: "doc-pager" },
      i > 0 ? pager(ops[i - 1], "Previous") : el("span"),
      i < ops.length - 1 ? pager(ops[i + 1], "Next") : el("span"))));
}

const pager = (name, label) =>
  el("button", { class: "pager", onclick: () => go({ type: "op", name }) }, el("small", {}, label), el("b", {}, name));

function renderExperiment(host) {
  const exp = EXPERIMENTS[topic.name];
  const specs = exp.controls();
  expParams[topic.name] ||= Object.fromEntries(specs.map((s) => [s.key, s.default]));
  const values = expParams[topic.name];
  host.replaceChildren(el("div", { class: "doc wide" },
    el("div", { class: "eyebrow" }, el("span", { html: icon("flask", 14) }), "Under the hood"),
    el("h1", {}, exp.title),
    el("p", { class: "lede" }, exp.intro),
    specs.length > 0 && el("div", { class: "cmp-controls" }, specs.map((s) =>
      control(s, values[s.key], (v) => { values[s.key] = v; reload(); }))),
    el("div", { id: "exp-body" }, el("div", { class: "exp-panels" }, [0, 1, 2].map(() => el("div", { class: "cmp-card ghost" }, el("div", { class: "cmp-img" })))))));
  reload.now();
}

async function loadExperiment() {
  if (!state.image) return;
  const mine = ++seq;
  try {
    const res = await api.scratch({ image: state.image.id, kind: topic.name, params: expParams[topic.name] });
    if (mine !== seq || topic.type !== "exp") return;
    paintExperiment(res);
  } catch (err) { toast(err.message, { tone: "error" }); }
}

function paintExperiment(res) {
  const body = $("#exp-body");
  if (!body) return;
  const parts = [
    el("div", { class: "exp-panels" }, res.panels.map((p) => el("figure", { class: "exp-fig" },
      el("img", { src: p.src, alt: p.title }), el("figcaption", {}, el("b", {}, p.title), el("small", {}, p.sub))))),
    el("dl", { class: "fact-row" }, res.facts.map(([k, v]) => el("div", {}, el("dt", {}, k), el("dd", {}, v)))),
  ];
  if (res.kernel) {
    parts.push(el("section", { class: "exp-sec" }, el("h2", {}, "The kernel"),
      el("table", { class: "kernel" }, el("tbody", {}, res.kernel.map((row) =>
        el("tr", {}, row.map((v) => el("td", { style: { "--w": Math.min(1, Math.abs(v) / Math.max(...res.kernel.flat().map(Math.abs))) } }, v))))))));
  }
  if (res.lut) {
    parts.push(el("section", { class: "exp-sec two" },
      el("div", {}, el("h2", {}, "The mapping"),
        el("div", { class: "chart-box", html: lineChart([{ values: res.lut, color: "#e2502a", width: 2.4 },
          { values: Array.from({ length: 256 }, (_, i) => i), color: "#8a8173", width: 1, dash: true }], { yMax: 255 }) }),
        legend([["#e2502a", "equalization curve"], ["#8a8173", "identity", true]])),
      el("div", {}, el("h2", {}, "Histogram before and after"),
        el("div", { class: "chart-box", html: lineChart([{ values: res.hist.before, color: "#17150f", fill: true, opacity: 0.12 },
          { values: res.hist.after, color: "#e2502a", fill: true, opacity: 0.25 }]) }),
        legend([["rgba(23,21,15,.35)", "before"], ["#e2502a", "after"]]))));
  }
  if (res.otsu) {
    const o = res.otsu;
    const peakH = Math.max(...o.hist), peakS = Math.max(...o.sigma, 1e-9);
    parts.push(el("section", { class: "exp-sec" }, el("h2", {}, "Histogram and between-class variance"),
      el("div", { class: "chart-box", html: lineChart([
        { values: o.hist.map((v) => v / peakH), color: "#17150f", fill: true, opacity: 0.12 },
        { values: o.sigma.map((v) => v / peakS), color: "#c2820c", width: 2 }],
        { yMax: 1, marks: [{ x: o.t_mine, color: "#e2502a" }, ...(o.t_cv !== o.t_mine ? [{ x: o.t_cv, color: "#3b6fd8", dash: true }] : [])] }) }),
      legend([["rgba(23,21,15,.35)", "histogram"], ["#c2820c", "between-class variance"], ["#e2502a", `chosen T = ${o.t_mine}`]])));
  }
  parts.push(el("section", { class: "exp-sec" }, el("div", { class: "sec-head" }, el("h2", {}, "The source"),
    el("button", { class: "text-btn", onclick: () => navigator.clipboard?.writeText(res.source).then(() => toast("Source copied")) },
      el("span", { html: icon("copy", 14) }), "Copy")),
    el("pre", { class: "code" }, el("code", {}, res.source))));
  body.replaceChildren(...parts);
}

const reload = debounce(loadExperiment, 160);
reload.now = loadExperiment;
