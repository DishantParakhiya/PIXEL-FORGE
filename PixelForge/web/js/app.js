// Boot, the welcome screen, mode switching, the image library, export, sharing and shortcuts.

import { $, $$, el, icon, hydrateIcons, toast, debounce } from "./ui.js";
import { api, saveBlob } from "./api.js";
import {
  state, on, openImage, undo, redo, canUndo, canRedo, payloadSteps, selectedStep, removeStep, toggleStep,
  requestRun, addStep,
} from "./store.js";
import { initEditor, setView, fitView, zoomBy, zoomActual, peek, stepSelection } from "./editor.js";
import { renderCompare } from "./compare.js";
import { openLearn, renderLearn } from "./learn.js";

const FOURIER_DEMO = [{ op: "Fourier Filter", params: { band: "Band-stop", profile: "Ideal", cutoff: 37, width: 4 } }];

// ==================================================================== images
async function loadSample(key, { steps = null, view = null } = {}) {
  enterStudio();
  try {
    if (steps) state.pendingSteps = steps;
    await openImage(() => api.sample(key), { sampleKey: key });
    if (view) setView(view);
  } catch (err) { toast(err.message, { tone: "error" }); }
}

async function loadFile(file) {
  if (!file) return;
  if (!/^image\/(png|jpeg)$/.test(file.type) && !/\.(png|jpe?g)$/i.test(file.name || "")) {
    toast("Only JPG and PNG images can be opened.", { tone: "error" });
    return;
  }
  enterStudio();
  try {
    await openImage(() => api.upload(file, file.name || "pasted.png"), { file });
    toast(`Opened ${file.name || "image"}`);
  } catch (err) { toast(err.message, { tone: "error" }); }
}

function chooseFile() { $("#file-input").click(); }

// =================================================================== welcome
async function initWelcome() {
  const cat = state.catalogue;
  $$("[data-count]").forEach((n) => {
    const v = { operations: Object.keys(cat.ops).length, categories: cat.categories.length,
                presets: Object.keys(cat.presets).length }[n.dataset.count];
    if (v != null) n.textContent = v;
  });
  const grid = (host, compact) => host.replaceChildren(...cat.samples.map((s) =>
    el("button", { class: "sample", onclick: () => { $("#library").close?.(); loadSample(s.key); } },
      el("span", { class: "sample-img" }, el("img", { src: `/api/samples/${s.key}.jpg`, alt: "", loading: "lazy" })),
      el("span", { class: "sample-text" }, el("b", {}, s.name), !compact && el("small", {}, s.hint),
        el("em", {}, s.try)))));
  grid($("#w-samples"), false);
  grid($("#lib-samples"), true);

  try {
    const show = await api.showcase();
    $("#w-prints").replaceChildren(...show.prints.map((p, i) =>
      el("figure", { class: `print p${i + 1}` }, el("img", { src: p.src, alt: "" }),
        el("figcaption", {}, p.title, el("span", {}, p.tag)))));
    $("#w-strip").replaceChildren(...show.strip.map((f, i) => [
      i > 0 && el("span", { class: "strip-arrow", html: icon("arrowRight", 18) }),
      el("figure", { class: "strip-frame" }, el("span", { class: "frame-no" }, `${String(i + 1).padStart(2, "0")}A`),
        el("img", { src: f.src, alt: f.title }), el("figcaption", {}, el("b", {}, f.title), el("small", {}, f.sub)))]).flat().filter(Boolean));
  } catch { /* the welcome screen still works without the showcase */ }
}

function enterStudio(mode = "edit") {
  if (!$("#studio").hidden && state.mode === mode) return;
  $("#welcome").hidden = true;
  $("#studio").hidden = false;
  document.body.classList.add("in-studio");
  setMode(mode);
}

// ====================================================================== modes
function setMode(mode) {
  state.mode = mode;
  $$(".modes [data-mode]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.mode === mode)));
  $$(".view").forEach((v) => { v.hidden = v.dataset.view !== mode; });
  document.body.dataset.mode = mode;
  if (mode === "edit") { requestRun(); requestAnimationFrame(() => fitView(false)); }
  if (mode === "compare") state.image ? renderCompare() : needImage();
  if (mode === "learn") renderLearn();
}

function needImage() {
  $("#compare").replaceChildren(el("div", { class: "empty-state" },
    el("span", { html: icon("image", 28) }), el("h2", {}, "Open an image to compare algorithms"),
    el("button", { class: "btn primary", onclick: openLibrary }, "Choose an image")));
}

// ==================================================================== library
function openLibrary(tab = "upload") {
  const dlg = $("#library");
  switchTab(typeof tab === "string" ? tab : "upload");
  dlg.showModal();
}

function switchTab(tab) {
  $$("#library [data-tab]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
  $$("#library [data-pane]").forEach((p) => { p.hidden = p.dataset.pane !== tab; });
  if (tab !== "camera") stopCamera();
}

let stream = null;
async function startCamera() {
  const msg = $("#cam-msg");
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" }, audio: false });
    const video = $("#cam-video");
    video.srcObject = stream;
    await video.play();
    $("#cam-shot").disabled = false;
    msg.textContent = "Frame your shot, then press Capture.";
  } catch {
    msg.textContent = "The camera could not be opened. Check the browser's permission for this site.";
  }
}
function stopCamera() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  if ($("#cam-shot")) $("#cam-shot").disabled = true;
}
function capture() {
  const video = $("#cam-video");
  const canvas = Object.assign(document.createElement("canvas"), { width: video.videoWidth, height: video.videoHeight });
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob((blob) => {
    stopCamera();
    $("#library").close();
    loadFile(new File([blob], "camera.png", { type: "image/png" }));
  }, "image/png");
}

// ===================================================================== export
let exportFormat = "PNG";
function toggleExport(force) {
  const pop = $("#export-pop");
  const open = force ?? pop.hidden;
  pop.hidden = !open;
  if (open) {
    const r = $("#export-btn").getBoundingClientRect();
    pop.style.top = `${r.bottom + 8}px`;
    pop.style.right = `${Math.max(12, window.innerWidth - r.right)}px`;
  }
}

async function exportImage() {
  const full = $("#exp-full").getAttribute("aria-checked") === "true";
  const btn = $("#exp-image");
  btn.disabled = true;
  btn.lastChild.textContent = full ? "Rendering full resolution…" : "Preparing…";
  try {
    const { blob, name } = await api.exportImage({ image: state.image.id, steps: payloadSteps(), format: exportFormat, full });
    saveBlob(blob, name || `pixelforge.${exportFormat.toLowerCase()}`);
    toast(`Saved ${name} · ${(blob.size / 1024 / 1024).toFixed(blob.size > 1048576 ? 1 : 2)} MB`);
    toggleExport(false);
  } catch (err) { toast(err.message, { tone: "error" }); }
  finally { btn.disabled = false; btn.lastChild.textContent = "Download image"; }
}

async function exportCode() {
  const res = await api.code(payloadSteps(), `${state.image?.info.name || "PixelForge"} pipeline`);
  saveBlob(new Blob([res.script], { type: "text/x-python" }), res.filename);
  toast("Python script downloaded. Run it with: python pixelforge_pipeline.py photo.jpg out.png", { ms: 5200 });
  toggleExport(false);
}

async function copyRecipe() {
  const res = await api.code(payloadSteps(), "recipe");
  await navigator.clipboard.writeText(res.recipe);
  toast("Recipe copied to the clipboard");
  toggleExport(false);
}

async function shareLink() {
  const { token } = await api.share(payloadSteps());
  const url = `${location.origin}${location.pathname}?chain=${token}`;
  history.replaceState(null, "", `?chain=${token}`);
  try { await navigator.clipboard.writeText(url); toast("Share link copied. It carries the recipe, never your image."); }
  catch { toast("Your link is in the address bar"); }
  toggleExport(false);
}

// Keep ?chain= in step with the pipeline, so the address bar is always the share link.
const syncUrl = debounce(async () => {
  if (!state.image) return;
  const steps = payloadSteps();
  if (!steps.length) { history.replaceState(null, "", location.pathname); return; }
  try { const { token } = await api.share(steps); history.replaceState(null, "", `?chain=${token}`); } catch { /* best effort */ }
}, 700);

// ================================================================== top bar
function renderChip() {
  if (!state.image) return;
  $("#chip-thumb").src = state.image.original;
  $("#chip-name").textContent = state.image.info.name;
  $("#chip-dims").textContent = `${state.image.info.width} × ${state.image.info.height}`;
}
function renderHistory() {
  $("#undo").disabled = !canUndo();
  $("#redo").disabled = !canRedo();
}

// ================================================================= shortcuts
const typing = (e) => e.target.closest?.("input, textarea, select, [contenteditable]");

function onKey(e) {
  if (e.key === "Escape") { toggleExport(false); document.body.classList.remove("tools-open"); return; }
  const mod = e.ctrlKey || e.metaKey;
  if (mod && e.key.toLowerCase() === "z") { e.preventDefault(); (e.shiftKey ? redo : undo)(); return; }
  if (mod && e.key.toLowerCase() === "y") { e.preventDefault(); redo(); return; }
  if (typing(e) || mod || e.altKey || $("#studio").hidden) return;
  const inEdit = state.mode === "edit";
  switch (e.key) {
    case "\\": if (inEdit) { e.preventDefault(); peek(true); } break;
    case "b": case "B": if (inEdit) setView(state.view === "split" ? "result" : "split"); break;
    case "d": case "D": if (inEdit) setView(state.view === "difference" ? "split" : "difference"); break;
    case "f": case "F": if (inEdit) fitView(); break;
    case "0": if (inEdit) zoomActual(); break;
    case "+": case "=": if (inEdit) zoomBy(1.25); break;
    case "-": case "_": if (inEdit) zoomBy(0.8); break;
    case "/": e.preventDefault(); setMode("edit"); document.body.classList.add("tools-open"); $("#tool-search")?.focus(); break;
    case "[": if (inEdit) stepSelection(-1); break;
    case "]": if (inEdit) stepSelection(1); break;
    case "h": case "H": if (inEdit && selectedStep()) toggleStep(selectedStep().uid); break;
    case "Delete": case "Backspace": if (inEdit && selectedStep()) { e.preventDefault(); removeStep(selectedStep().uid); } break;
    case "e": case "E": if (state.image) toggleExport(); break;
    case "?": $("#shortcuts").showModal(); break;
    default:
  }
}

// ======================================================================= boot
async function boot() {
  hydrateIcons();
  try {
    state.catalogue = await api.catalogue();
  } catch {
    document.body.replaceChildren(el("p", { class: "fatal" }, "PixelForge could not reach its server. Refresh to try again."));
    return;
  }

  const token = new URLSearchParams(location.search).get("chain");
  if (token) {
    try {
      const { steps } = await api.readShare(token);
      if (steps.length) {
        state.pendingSteps = steps;
        const box = $("#w-shared");
        box.hidden = false;
        box.replaceChildren(el("span", { html: icon("link", 16) }),
          el("span", {}, el("b", {}, `A shared pipeline is waiting: ${steps.length} stage${steps.length > 1 ? "s" : ""}.`),
            " Open a photo or pick a sample and it will run."));
      }
    } catch { /* an unreadable link just means an empty pipeline */ }
  }

  initWelcome();
  initEditor();

  // welcome actions
  $("#w-open").addEventListener("click", chooseFile);
  $("#w-demo").addEventListener("click", () => loadSample("interference", { steps: FOURIER_DEMO, view: "split" }));
  $$("[data-enter]").forEach((b) => b.addEventListener("click", async () => {
    if (!state.image) await loadSample("studio_scene");
    enterStudio(b.dataset.enter);
  }));
  $("#file-input").addEventListener("change", (e) => { loadFile(e.target.files[0]); e.target.value = ""; });

  // top bar
  $$(".modes [data-mode]").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  $("#image-chip").addEventListener("click", () => openLibrary("upload"));
  $("#undo").addEventListener("click", undo);
  $("#redo").addEventListener("click", redo);
  $("#help").addEventListener("click", () => $("#shortcuts").showModal());
  $("#share-btn").addEventListener("click", shareLink);
  $("#export-btn").addEventListener("click", (e) => { e.stopPropagation(); toggleExport(); });
  $("#tools-toggle").addEventListener("click", () => document.body.classList.toggle("tools-open"));

  // export popover
  $$("#exp-format button").forEach((b) => b.addEventListener("click", () => {
    exportFormat = b.dataset.v;
    $$("#exp-format button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
  }));
  $("#exp-full").addEventListener("click", (e) => {
    const sw = e.currentTarget;
    sw.setAttribute("aria-checked", String(sw.getAttribute("aria-checked") !== "true"));
  });
  $("#exp-image").addEventListener("click", exportImage);
  $("#exp-code").addEventListener("click", exportCode);
  $("#exp-recipe").addEventListener("click", copyRecipe);
  $("#exp-link").addEventListener("click", shareLink);
  document.addEventListener("click", (e) => {
    if (!$("#export-pop").hidden && !e.target.closest("#export-pop, #export-btn")) toggleExport(false);
    // on phones the tools are a drawer: a tap anywhere outside it closes it
    if (document.body.classList.contains("tools-open") && !e.target.closest("#tools, #tools-toggle, .tl-add")) {
      document.body.classList.remove("tools-open");
    }
  });

  // library
  $$("#library [data-tab]").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  $("#lib-drop").addEventListener("click", () => { $("#library").close(); chooseFile(); });
  $("#cam-start").addEventListener("click", startCamera);
  $("#cam-shot").addEventListener("click", capture);
  $("#library").addEventListener("close", stopCamera);

  // drop anywhere, paste anywhere
  let depth = 0;
  window.addEventListener("dragenter", (e) => {
    if (![...(e.dataTransfer?.types || [])].includes("Files")) return;
    depth++; $("#drop-overlay").hidden = false;
  });
  window.addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth) $("#drop-overlay").hidden = true; });
  window.addEventListener("dragover", (e) => { if ([...(e.dataTransfer?.types || [])].includes("Files")) e.preventDefault(); });
  window.addEventListener("drop", (e) => {
    if (![...(e.dataTransfer?.types || [])].includes("Files")) return;
    e.preventDefault(); depth = 0; $("#drop-overlay").hidden = true;
    $("#library").close?.();
    loadFile(e.dataTransfer.files[0]);
  });
  window.addEventListener("paste", (e) => {
    const file = [...(e.clipboardData?.files || [])].find((f) => f.type.startsWith("image/"));
    if (file) { e.preventDefault(); loadFile(new File([file], file.name || "pasted.png", { type: file.type })); }
  });

  window.addEventListener("keydown", onKey);
  window.addEventListener("keyup", (e) => { if (e.key === "\\") peek(false); });

  // cross-module events
  on("image", () => { renderChip(); if (state.mode === "compare") renderCompare(); });
  on("history", renderHistory);
  on("structure", syncUrl);
  on("params", syncUrl);
  on("undo", undo);
  on("learn", (name) => { setMode("learn"); openLearn(name); });
  document.addEventListener("pf:try", async (e) => {
    if (!state.image) await loadSample("studio_scene");
    setMode("edit");
    addStep(e.detail);
  });
  renderHistory();
  hydrateIcons();
}

boot();
