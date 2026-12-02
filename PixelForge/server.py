"""PixelForge Studio: the web interface.

A small JSON API over ``core/`` plus the single-page editor in ``web/``.

    uvicorn server:app --port 8000

Design notes
- Images live in memory, keyed by id, in a bounded LRU. Samples get stable
  ids (``s-<key>``) so every visitor shares their cached results.
- Pipelines are cached per *stage*: a stage's key is a hash of the image id
  and every step up to and including it. Dragging a slider on stage 4
  recomputes stage 4 onward and serves stages 1-3 from memory.
- Every pipeline from the browser goes through ``share.sanitize``: unknown
  operations are dropped and every value is clamped to its declared range,
  exactly as for share links.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from urllib.parse import unquote

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core import arena, codegen, detection, frequency, histograms, metrics, samples, scratch, share, utils
from core.registry import CATEGORIES, OPS, PRESETS, apply_op, ops_in

WEB = Path(__file__).resolve().parent / "web"
MAX_UPLOAD_BYTES = 40 * 1024 * 1024
MAX_STORED_PIXELS = 16_000_000      # bigger uploads are scaled down once, on arrival
COMPARE_WIDTH = 520
SCRATCH_WIDTH = 480
THUMB_WIDTH = 220


class LRU:
    """A thread-safe least-recently-used map with a fixed number of entries."""

    def __init__(self, size: int):
        self.size = size
        self._data: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            if key not in self._data:
                return None
            self._data.move_to_end(key)
            return self._data[key]

    def put(self, key, value) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.size:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)


IMAGES = LRU(24)
STAGES = LRU(160)
BLOBS = LRU(64)                     # small encoded assets: thumbnails, showcase

app = FastAPI(title="PixelForge Studio", docs_url=None, redoc_url=None)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def uri(img: np.ndarray, width: int | None = None, quality: int = 88) -> str:
    return utils.to_data_uri(utils.make_preview(img, width) if width else img, quality)


def store(img: np.ndarray, name: str, image_id: str | None = None) -> dict:
    h, w = img.shape[:2]
    if w * h > MAX_STORED_PIXELS:
        scale = (MAX_STORED_PIXELS / (w * h)) ** 0.5
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    record = {"id": image_id or uuid.uuid4().hex, "name": name, "orig": img,
              "preview": utils.make_preview(img)}
    IMAGES.put(record["id"], record)
    return record


def image_or_404(image_id: str) -> dict:
    record = IMAGES.get(image_id) if isinstance(image_id, str) else None
    if record is None and image_id.startswith("s-"):
        name = SAMPLE_BY_KEY.get(image_id[2:])
        if name:                                        # samples can always be rebuilt
            record = store(samples.load(name), samples.filename(name), image_id)
    if record is None:
        raise HTTPException(404, detail={"code": "image_missing",
                                         "message": "That image is no longer on the server. Load it again."})
    return record


def describe(record: dict) -> dict:
    preview = record["preview"]
    info = utils.image_info(record["orig"], record["name"])
    return {"id": record["id"], "name": record["name"], "info": info,
            "original": uri(preview, quality=90),
            "size": [int(preview.shape[1]), int(preview.shape[0])]}


def hist_payload(img: np.ndarray) -> dict:
    if utils.is_color(img):
        chans = histograms.channel_histograms(img)
        return {"mode": "rgb", **{k: chans[k].astype(int).tolist() for k in "BGR"}}
    return {"mode": "gray", "L": histograms.gray_histogram(img).astype(int).tolist()}


def stage_key(parent: str, name: str, params: dict) -> str:
    blob = json.dumps([parent, name, params], sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()


def run_pipeline(record: dict, steps: list[tuple[str, dict]], full: bool = False) -> list[dict]:
    """Run every step, reusing cached stages. Returns one dict per stage."""
    current = record["orig"] if full else record["preview"]
    key = record["id"] + (":full" if full else "")
    results = []
    for name, params in steps:
        key = stage_key(key, name, params)
        hit = None if full else STAGES.get(key)
        if hit is None:
            start = time.perf_counter()
            try:
                out, note = apply_op(OPS[name], current, params)
                error = False
            except Exception as exc:                    # one bad stage must not kill the pipeline
                out, note, error = current, f"failed: {exc}", True
            hit = {"image": out, "note": note, "ms": (time.perf_counter() - start) * 1000,
                   "error": error, "input": current}
            if not full:
                STAGES.put(key, hit)
        results.append({**hit, "op": name, "params": params})
        current = hit["image"]
    return results


def _attach(fname: str, data: bytes, mime: str) -> Response:
    return Response(data, media_type=mime,
                    headers={"Content-Disposition": f'attachment; filename="{fname}"'})


SAMPLE_BY_KEY = {samples.key(name): name for name in samples.SAMPLE_NAMES}


# --------------------------------------------------------------------------- #
# Request bodies
# --------------------------------------------------------------------------- #
class Step(BaseModel):
    op: str
    params: dict = Field(default_factory=dict)


class RunBody(BaseModel):
    image: str
    steps: list[Step] = Field(default_factory=list)
    focus: int = -1                 # stage index to inspect; -1 is the original
    compare: str = "original"       # "original" or "previous"
    view: str = "split"             # "difference" adds a delta map


class ExportBody(BaseModel):
    image: str
    steps: list[Step] = Field(default_factory=list)
    format: str = "PNG"
    full: bool = False


class StepsBody(BaseModel):
    steps: list[Step] = Field(default_factory=list)
    title: str = "PixelForge pipeline"


class SampleBody(BaseModel):
    key: str


class CompareBody(BaseModel):
    image: str
    kind: str = "Filters"
    params: dict = Field(default_factory=dict)


class ScratchBody(BaseModel):
    image: str
    kind: str = "convolution"
    params: dict = Field(default_factory=dict)


def clean_steps(steps: list[Step]) -> list[tuple[str, dict]]:
    return share.sanitize([s.model_dump() for s in steps])


# --------------------------------------------------------------------------- #
# Catalogue
# --------------------------------------------------------------------------- #
def param_spec(p) -> dict:
    return {"key": p.key, "label": p.label, "kind": p.kind, "default": p.default,
            "min": p.min, "max": p.max, "step": p.step, "options": list(p.options), "help": p.help}


@app.get("/api/catalogue")
def catalogue() -> dict:
    return {
        "categories": [{"name": c, "icon": icon, "ops": [o.name for o in ops_in(c)]} for c, icon in CATEGORIES],
        "ops": {o.name: {"name": o.name, "category": o.category, "blurb": o.blurb, "theory": o.theory,
                         "params": [param_spec(p) for p in o.params]} for o in OPS.values()},
        "presets": {name: [{"op": op, "params": params} for op, params in steps]
                    for name, steps in PRESETS.items()},
        "samples": [{"key": samples.key(n), "name": n, **{k: v for k, v in samples.SAMPLES[n].items() if k != "fn"}}
                    for n in samples.SAMPLE_NAMES],
        "shootouts": {kind: {"blurb": spec["blurb"], "controls": [param_spec(p) for p in spec["controls"]]}
                      for kind, spec in arena.SHOOTOUTS.items()},
        "kernels": list(scratch.KERNEL_NAMES),
    }


@app.get("/api/samples/{key}.jpg")
def sample_thumb(key: str) -> Response:
    name = SAMPLE_BY_KEY.get(key)
    if name is None:
        raise HTTPException(404, "unknown sample")
    cached = BLOBS.get(f"thumb:{key}")
    if cached is None:
        ok, buf = cv2.imencode(".jpg", utils.make_preview(samples.load(name), 480), [cv2.IMWRITE_JPEG_QUALITY, 84])
        cached = buf.tobytes()
        BLOBS.put(f"thumb:{key}", cached)
    return Response(cached, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/showcase")
def showcase() -> dict:
    """Real results for the welcome screen, computed once."""
    cached = BLOBS.get("showcase")
    if cached:
        return cached
    studio = samples.studio_scene()
    spectrum = frequency.log_magnitude(frequency.forward(utils.to_gray(samples.interference())))
    coins = apply_op(OPS["Contours"], samples.coins(), {"draw": "Bounding boxes", "label": False,
                                                         "min_area": 0.3})[0]
    cartoon = apply_op(OPS["Cartoon"], studio, {"levels": 7, "edge_block": 9})[0]
    chain = [("Original", studio, "input")]
    cur = studio
    for label, name, params in (("Grayscale", "Grayscale", {}), ("Gaussian blur", "Gaussian Blur", {"ksize": 7}),
                                ("Canny edges", "Canny", {"low": 40, "high": 120}),
                                ("Closing", "Morphology", {"operation": "Closing", "ksize": 5,
                                                           "binarize": "None"})):
        cur = apply_op(OPS[name], cur, params)[0]
        chain.append((label, cur, name))
    payload = {
        "prints": [{"title": t, "tag": g, "src": uri(i, 520)} for t, g, i in
                   (("Fourier spectrum", "frequency", spectrum), ("Contours", "detect", coins),
                    ("Cartoon", "effects", cartoon))],
        "strip": [{"title": t, "sub": s, "src": uri(i, 300)} for t, i, s in chain],
        "counts": {"operations": len(OPS), "categories": len(CATEGORIES), "presets": len(PRESETS)},
    }
    BLOBS.put("showcase", payload)
    return payload


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #
@app.post("/api/image")
async def upload(request: Request) -> dict:
    data = await request.body()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Files over 40 MB are not accepted.")
    try:
        img = utils.decode_image(data)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    name = unquote(request.headers.get("x-filename") or "upload.png")[:120]
    return describe(store(img, name))


@app.post("/api/sample")
def load_sample(body: SampleBody) -> dict:
    name = SAMPLE_BY_KEY.get(body.key)
    if name is None:
        raise HTTPException(404, "unknown sample")
    record = IMAGES.get(f"s-{body.key}") or store(samples.load(name), samples.filename(name), f"s-{body.key}")
    return describe(record)


# --------------------------------------------------------------------------- #
# The editor
# --------------------------------------------------------------------------- #
@app.post("/api/run")
def run(body: RunBody) -> dict:
    record = image_or_404(body.image)
    steps = clean_steps(body.steps)
    started = time.perf_counter()
    stages = run_pipeline(record, steps)
    focus = max(-1, min(body.focus, len(stages) - 1))

    original = record["preview"]
    out = stages[focus]["image"] if focus >= 0 else original
    base = original if (body.compare != "previous" or focus <= 0) else stages[focus - 1]["image"]

    score = metrics.scorecard(base, out)
    reply = {
        "stages": [{"op": s["op"], "thumb": uri(s["image"], THUMB_WIDTH, 80), "ms": round(s["ms"], 2),
                    "note": s["note"], "error": s["error"],
                    "size": [int(s["image"].shape[1]), int(s["image"].shape[0])]} for s in stages],
        "focus": focus,
        "image": uri(out, quality=90),
        "size": [int(out.shape[1]), int(out.shape[0])],
        "base": None if base is original else uri(base, quality=90),
        "base_size": [int(base.shape[1]), int(base.shape[0])],
        "metrics": {**{k: (None if isinstance(v, float) and np.isinf(v) else round(float(v), 4))
                       for k, v in score.items()},
                    "sharpness_ratio": round(score["sharpness_out"] / max(score["sharpness_in"], 1e-6), 3)},
        "hist": {"base": hist_payload(base), "out": hist_payload(out)},
        "total_ms": round(sum(s["ms"] for s in stages), 2),
        "server_ms": round((time.perf_counter() - started) * 1000, 1),
    }

    if body.view == "difference":
        diff = cv2.absdiff(utils.to_gray(base), utils.to_gray(metrics.align(base, out))).astype(np.float32)
        heat = cv2.applyColorMap(np.clip(diff * 3, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        reply["difference"] = uri(heat, quality=88)
        reply["mean_delta"] = round(float(diff.mean()), 2)

    if focus >= 0:
        stage = stages[focus]
        if stage["op"] == "Fourier Filter":
            p = {pp.key: stage["params"].get(pp.key, pp.default) for pp in OPS["Fourier Filter"].params}
            spec = frequency.analyse(stage["input"], **p)
            reply["spectrum"] = {"spectrum": uri(spec["spectrum"]), "mask": uri(spec["mask"]),
                                 "filtered": uri(spec["filtered_spectrum"]), "phase": uri(spec["phase"]),
                                 "energy_kept": round(spec["energy_kept"], 2),
                                 "roundtrip": frequency.roundtrip_error(utils.to_gray(stage["input"]))}
        if stage["op"] == "Contours":
            p = stage["params"]
            reply["measure"] = detection.measure(stage["input"], p.get("method", "Otsu"),
                                                 p.get("min_area", 0.2), p.get("invert", False))
    return reply


@app.post("/api/export")
def export(body: ExportBody) -> Response:
    record = image_or_404(body.image)
    fmt = body.format if body.format in utils.FORMATS else "PNG"
    stages = run_pipeline(record, clean_steps(body.steps), full=body.full)
    final = stages[-1]["image"] if stages else (record["orig"] if body.full else record["preview"])
    data, extension, mime = utils.encode_image(final, fmt)
    stem = "pixelforge_" + ("_".join(samples.key(s["op"]) for s in stages[-3:]) or "original")
    return _attach(stem + extension, data, mime)


@app.post("/api/code")
def code(body: StepsBody) -> dict:
    steps = [(OPS[n], p) for n, p in clean_steps(body.steps)]
    return {"script": codegen.script(steps, body.title, "pixelforge_pipeline.py"),
            "recipe": codegen.recipe(steps), "filename": "pixelforge_pipeline.py"}


@app.post("/api/share")
def make_share(body: StepsBody) -> dict:
    return {"token": share.encode([(OPS[n], p) for n, p in clean_steps(body.steps)])}


@app.get("/api/share/{token}")
def read_share(token: str) -> dict:
    return {"steps": [{"op": n, "params": p} for n, p in share.decode(token)]}


# --------------------------------------------------------------------------- #
# Compare and Learn
# --------------------------------------------------------------------------- #
@app.post("/api/compare")
def compare(body: CompareBody) -> dict:
    if body.kind not in arena.SHOOTOUTS:
        raise HTTPException(400, "unknown shootout")
    src = utils.make_preview(image_or_404(body.image)["orig"], COMPARE_WIDTH)
    result = arena.run(body.kind, src, body.params)
    return {**result, "items": [{**{k: v for k, v in it.items() if k != "image"}, "src": uri(it["image"], 440)}
                                for it in result["items"]]}


@app.post("/api/scratch")
def scratch_lab(body: ScratchBody) -> dict:
    gray = utils.to_gray(utils.make_preview(image_or_404(body.image)["orig"], SCRATCH_WIDTH))
    p = body.params
    if body.kind == "convolution":
        name = p.get("kernel") if p.get("kernel") in scratch.KERNEL_NAMES else "Gaussian"
        k = utils.odd(min(max(int(p.get("k", 5)), 3), 15))
        sigma = min(max(float(p.get("sigma", 1.2)), 0.3), 5.0)
        kernel = scratch.named_kernel(name, k, sigma)
        t0 = time.perf_counter()
        mine = scratch.conv2d(gray, kernel)
        t_mine = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        ref = cv2.filter2D(gray, cv2.CV_64F, kernel, borderType=cv2.BORDER_REFLECT_101)
        t_cv = (time.perf_counter() - t0) * 1000
        diff = np.abs(mine - ref)
        return {"panels": [{"title": "From scratch", "sub": f"{t_mine:.1f} ms", "src": uri(scratch.to_display(mine, kernel))},
                           {"title": "OpenCV filter2D", "sub": f"{t_cv:.1f} ms", "src": uri(scratch.to_display(ref, kernel))},
                           {"title": "Difference ×50", "sub": f"max {diff.max():.1e}",
                            "src": uri(np.clip(diff * 50, 0, 255).astype(np.uint8))}],
                "facts": [["kernel", f"{kernel.shape[0]}×{kernel.shape[1]} {name}"],
                          ["max difference", f"{diff.max():.2e}"],
                          ["verdict", "identical to OpenCV" if diff.max() < 1e-6 else "differs from OpenCV"],
                          ["speed", f"OpenCV is {t_mine / max(t_cv, 1e-6):.0f}× faster"]],
                "kernel": np.round(kernel, 4).tolist() if kernel.shape[0] <= 7 else None,
                "source": inspect.getsource(scratch.conv2d)}
    if body.kind == "equalization":
        lut = scratch.equalize_lut(gray)
        mine, ref = lut[gray], cv2.equalizeHist(gray)
        diff = int(np.abs(mine.astype(int) - ref.astype(int)).max())
        return {"panels": [{"title": "Input", "sub": "grayscale", "src": uri(gray)},
                           {"title": "From scratch", "sub": "CDF mapping", "src": uri(mine)},
                           {"title": "OpenCV equalizeHist", "sub": f"max level difference {diff}", "src": uri(ref)}],
                "facts": [["max level difference", str(diff)]],
                "lut": lut.astype(int).tolist(),
                "hist": {"before": histograms.gray_histogram(gray).astype(int).tolist(),
                         "after": histograms.gray_histogram(mine).astype(int).tolist()},
                "source": inspect.getsource(scratch.equalize_lut)}
    if body.kind == "otsu":
        t_mine, sigma_b = scratch.otsu_threshold(gray)
        t_cv, ref = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mine = scratch.threshold(gray, t_mine)
        return {"panels": [{"title": "Input", "sub": "grayscale", "src": uri(gray)},
                           {"title": "From scratch", "sub": f"T = {t_mine}", "src": uri(mine)},
                           {"title": "OpenCV Otsu", "sub": f"T = {t_cv:.0f}", "src": uri(ref)}],
                "facts": [["scratch T", str(t_mine)], ["OpenCV T", f"{t_cv:.0f}"],
                          ["pixels that differ", f"{(mine != ref).mean() * 100:.3f}%"]],
                "otsu": {"hist": histograms.gray_histogram(gray).astype(int).tolist(),
                         "sigma": [round(float(v), 3) for v in sigma_b], "t_mine": t_mine, "t_cv": int(t_cv)},
                "source": inspect.getsource(scratch.otsu_threshold)}
    raise HTTPException(400, "unknown experiment")


# --------------------------------------------------------------------------- #
# The page
# --------------------------------------------------------------------------- #
@app.exception_handler(HTTPException)
async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
    detail = exc.detail if isinstance(exc.detail, dict) else {"code": "error", "message": str(exc.detail)}
    return JSONResponse(detail, status_code=exc.status_code)


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "images": len(IMAGES), "stages": len(STAGES)}


app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})
