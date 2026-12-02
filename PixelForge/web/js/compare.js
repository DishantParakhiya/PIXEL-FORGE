// The Compare workspace: rival algorithms on one image, scored and charted.

import { $, el, icon, control, debounce, toast } from "./ui.js";
import { api } from "./api.js";
import { state } from "./store.js";

const params = {};          // kind -> {key: value}
let kind = "Filters";
let seq = 0;

export function renderCompare() {
  const host = $("#compare");
  const shoot = state.catalogue.shootouts;
  params[kind] ||= Object.fromEntries(shoot[kind].controls.map((c) => [c.key, c.default]));

  const tabs = el("div", { class: "cmp-tabs", role: "tablist" }, Object.keys(shoot).map((k) =>
    el("button", { role: "tab", "aria-selected": String(k === kind), onclick: () => { kind = k; renderCompare(); } }, k)));

  const controls = el("div", { class: "cmp-controls" }, shoot[kind].controls.map((spec) =>
    control(spec, params[kind][spec.key], (v) => { params[kind][spec.key] = v; refresh(); })));

  host.replaceChildren(
    el("header", { class: "page-head" },
      el("div", {}, el("div", { class: "eyebrow" }, "Compare"),
        el("h1", {}, "Let the scores decide."),
        el("p", { class: "lede" }, "Run rival algorithms on the same image and measure them. ", el("b", {}, shoot[kind].blurb))),
      el("div", { class: "page-image" }, state.image && el("img", { src: state.image.original, alt: "" }),
        el("span", {}, state.image?.info.name || ""))),
    tabs, controls,
    el("div", { class: "cmp-board", id: "cmp-board" }, skeleton()),
    el("div", { class: "cmp-caption", id: "cmp-caption" }));
  refresh.now();
}

const skeleton = () => Array.from({ length: 6 }, () => el("div", { class: "cmp-card ghost" }, el("div", { class: "cmp-img" })));

async function load() {
  if (!state.image) return;
  const mine = ++seq;
  $("#cmp-board")?.classList.add("loading");
  try {
    const res = await api.compare({ image: state.image.id, kind, params: params[kind] });
    if (mine !== seq) return;                     // a newer request has already been sent
    paint(res);
  } catch (err) {
    toast(err.message, { tone: "error" });
  } finally {
    if (mine === seq) $("#cmp-board")?.classList.remove("loading");
  }
}

function paint(res) {
  const valued = res.items.filter((it) => it.value != null);
  const peak = Math.max(1e-9, ...valued.map((it) => it.value));
  const low = Math.min(...valued.map((it) => it.value));
  const board = $("#cmp-board");
  board.replaceChildren(...res.items.map((it, i) => {
    const best = i === res.best;
    const pct = it.value == null ? 0 : peak === low ? 100 : 18 + ((it.value - low) / (peak - low)) * 82;
    return el("article", { class: `cmp-card${best ? " best" : ""}${it.value == null ? " input" : ""}` },
      el("div", { class: "cmp-img" }, el("img", { src: it.src, alt: it.label, loading: "lazy" }),
        best && el("span", { class: "badge" }, el("span", { html: icon("trophy", 13) }), res.best_label),
        it.value == null && el("span", { class: "badge muted" }, "input")),
      el("div", { class: "cmp-body" },
        el("div", { class: "cmp-title" }, el("b", {}, it.label), it.value_label && el("span", {}, it.value_label)),
        it.value != null && el("div", { class: "bar" }, el("i", { style: { width: `${pct}%` } })),
        el("small", {}, it.sub)));
  }));
  $("#cmp-caption").replaceChildren(el("span", { html: icon("info", 16) }), el("p", {}, res.caption));
}

const refresh = debounce(load, 160);
refresh.now = load;
