// Application state, undo history and the render scheduler.
//
// The pipeline is a list of steps {uid, op, params, on}. Only steps that are
// switched on are sent to the server; `selected` is a step uid, or null for
// the original image.

import { api, ApiError } from "./api.js";
import { toast } from "./ui.js";

export const state = {
  catalogue: null,
  image: null,          // {id, name, info, original, size, sampleKey?, file?}
  steps: [],
  selected: null,
  view: "split",        // split | result | before | difference | spectrum
  compare: "original",  // original | previous
  mode: "edit",
  result: null,
  stageMeta: {},        // uid -> {thumb, ms, note, error, size}
  pendingSteps: null,   // from a share link, waiting for an image
};

// ------------------------------------------------------------------ events
const listeners = new Map();
export function on(event, fn) {
  if (!listeners.has(event)) listeners.set(event, new Set());
  listeners.get(event).add(fn);
}
export function emit(event, detail) {
  for (const fn of listeners.get(event) || []) fn(detail);
}

// ------------------------------------------------------------------ history
const past = [], future = [];
const LIMIT = 100;
const snapshot = () => JSON.stringify({ steps: state.steps, selected: state.selected });

export function checkpoint() {
  past.push(snapshot());
  if (past.length > LIMIT) past.shift();
  future.length = 0;
  emit("history");
}

function restore(snap) {
  const data = JSON.parse(snap);
  state.steps = data.steps;
  state.selected = data.selected;
  structureChanged();
}

export function undo() {
  if (!past.length) return false;
  future.push(snapshot());
  restore(past.pop());
  emit("history");
  return true;
}

export function redo() {
  if (!future.length) return false;
  past.push(snapshot());
  restore(future.pop());
  emit("history");
  return true;
}

export const canUndo = () => past.length > 0;
export const canRedo = () => future.length > 0;

// ------------------------------------------------------------------ pipeline
let counter = 0;
const uid = () => `s${Date.now().toString(36)}${(counter++).toString(36)}`;

export function defaults(opName) {
  const op = state.catalogue.ops[opName];
  return Object.fromEntries(op.params.map((p) => [p.key, p.default]));
}

export function structureChanged() {
  emit("structure");
  requestRun();
}

export function addStep(opName, params = null) {
  checkpoint();
  const step = { uid: uid(), op: opName, params: { ...defaults(opName), ...(params || {}) }, on: true };
  const at = state.selected ? state.steps.findIndex((s) => s.uid === state.selected) + 1 : state.steps.length;
  state.steps.splice(at, 0, step);
  state.selected = step.uid;
  structureChanged();
  return step;
}

export function setSteps(list, { record = true } = {}) {
  if (record) checkpoint();
  state.steps = list.map((s) => ({ uid: uid(), op: s.op, params: { ...defaults(s.op), ...s.params }, on: true }));
  state.selected = state.steps.length ? state.steps[state.steps.length - 1].uid : null;
  structureChanged();
}

export function removeStep(id) {
  const i = state.steps.findIndex((s) => s.uid === id);
  if (i < 0) return;
  checkpoint();
  state.steps.splice(i, 1);
  if (state.selected === id) state.selected = state.steps[i - 1]?.uid ?? state.steps[i]?.uid ?? null;
  structureChanged();
}

export function moveStep(id, toIndex) {
  const from = state.steps.findIndex((s) => s.uid === id);
  if (from < 0 || from === toIndex) return;
  checkpoint();
  const [step] = state.steps.splice(from, 1);
  state.steps.splice(Math.max(0, Math.min(toIndex, state.steps.length)), 0, step);
  structureChanged();
}

export function toggleStep(id) {
  const step = state.steps.find((s) => s.uid === id);
  if (!step) return;
  checkpoint();
  step.on = !step.on;
  structureChanged();
}

export function select(id) {
  if (state.selected === id) return;
  state.selected = id;
  emit("selection");
  requestRun();
}

export function setParam(id, key, value) {
  const step = state.steps.find((s) => s.uid === id);
  if (!step) return;
  step.params[key] = value;
  emit("params");
  requestRun();
}

export function resetParams(id) {
  const step = state.steps.find((s) => s.uid === id);
  if (!step) return;
  checkpoint();
  step.params = defaults(step.op);
  structureChanged();
}

export const selectedStep = () => state.steps.find((s) => s.uid === state.selected) || null;
export const activeSteps = () => state.steps.filter((s) => s.on);

function focusIndex() {
  if (!state.selected) return -1;
  const active = activeSteps();
  const idx = active.findIndex((s) => s.uid === state.selected);
  if (idx >= 0) return idx;
  // a switched-off stage shows whatever reaches it: the nearest active stage before it
  const all = state.steps.findIndex((s) => s.uid === state.selected);
  for (let i = all - 1; i >= 0; i--) {
    const j = active.indexOf(state.steps[i]);
    if (j >= 0) return j;
  }
  return -1;
}

export const payloadSteps = () => activeSteps().map((s) => ({ op: s.op, params: s.params }));

// ------------------------------------------------------------------ running
// Requests are serialised: while one is in flight, further changes only mark
// the state dirty, and a single follow-up request carries the latest state.
let inflight = false, dirty = false, frame = 0, busyTimer = 0;

export function requestRun() {
  if (!state.image || state.mode !== "edit") return;
  if (frame) return;
  frame = requestAnimationFrame(() => { frame = 0; run(); });
}

async function run() {
  if (inflight) { dirty = true; return; }
  inflight = true; dirty = false;
  busyTimer = setTimeout(() => emit("busy", true), 140);
  const active = activeSteps();
  try {
    const res = await api.run({
      image: state.image.id, steps: payloadSteps(), focus: focusIndex(),
      compare: state.compare, view: state.view === "difference" ? "difference" : "split",
    });
    active.forEach((s, i) => { state.stageMeta[s.uid] = res.stages[i]; });
    state.result = res;
    emit("result", res);
  } catch (err) {
    if (err instanceof ApiError && err.code === "image_missing" && await recoverImage()) dirty = true;
    else toast(err.message || "Something went wrong", { tone: "error" });
  } finally {
    clearTimeout(busyTimer);
    emit("busy", false);
    inflight = false;
    if (dirty) run();
  }
}

// The server keeps images in a bounded memory cache. If ours was evicted,
// put it back from what the browser still holds.
async function recoverImage() {
  const img = state.image;
  try {
    const fresh = img.sampleKey ? await api.sample(img.sampleKey)
      : img.file ? await api.upload(img.file, img.name) : null;
    if (!fresh) return false;
    state.image = { ...img, id: fresh.id };
    return true;
  } catch { return false; }
}

export async function openImage(loader, extra = {}) {
  const data = await loader();
  state.image = { ...data, ...extra };
  state.stageMeta = {};
  emit("image");
  if (state.pendingSteps) {
    setSteps(state.pendingSteps, { record: false });
    state.pendingSteps = null;
  } else {
    structureChanged();
  }
}
