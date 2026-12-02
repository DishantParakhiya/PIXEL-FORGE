"""The web API behind PixelForge Studio, driven through FastAPI's test client."""
import ast
import base64
import io

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import server
from core import utils
from core.registry import OPS, PRESETS

client = TestClient(server.app)


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)).save(buf, "PNG")
    return buf.getvalue()


def _decode_uri(uri: str) -> np.ndarray:
    assert uri.startswith("data:image/jpeg;base64,")
    return cv2.imdecode(np.frombuffer(base64.b64decode(uri.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)


@pytest.fixture(scope="module")
def studio_id():
    return client.post("/api/sample", json={"key": "studio_scene"}).json()["id"]


def steps_of(preset):
    return [{"op": n, "params": p} for n, p in PRESETS[preset]]


# ------------------------------------------------------------------- page
def test_index_and_assets_are_served():
    page = client.get("/")
    assert page.status_code == 200 and "PixelForge" in page.text
    for asset in ("/static/styles.css", "/static/js/app.js", "/static/js/editor.js", "/static/js/store.js",
                  "/static/js/ui.js", "/static/js/api.js", "/static/js/compare.js", "/static/js/learn.js"):
        assert client.get(asset).status_code == 200, asset


def test_catalogue_describes_everything():
    cat = client.get("/api/catalogue").json()
    assert len(cat["ops"]) == len(OPS)
    assert sum(len(c["ops"]) for c in cat["categories"]) == len(OPS)
    assert set(cat["presets"]) == set(PRESETS)
    assert {"key", "name", "hint", "try"} <= set(cat["samples"][0])
    assert set(cat["shootouts"]) == {"Filters", "Edges", "Thresholds", "Morphology", "Enhancement"}
    blur = cat["ops"]["Gaussian Blur"]
    assert blur["theory"] and blur["params"][0]["kind"] == "int"


def test_sample_thumbnails_and_showcase():
    for s in client.get("/api/catalogue").json()["samples"]:
        res = client.get(f"/api/samples/{s['key']}.jpg")
        assert res.status_code == 200 and res.headers["content-type"] == "image/jpeg"
    assert client.get("/api/samples/nope.jpg").status_code == 404
    show = client.get("/api/showcase").json()
    assert len(show["prints"]) == 3 and len(show["strip"]) == 5


# ----------------------------------------------------------------- images
def test_samples_get_stable_shared_ids():
    a = client.post("/api/sample", json={"key": "coins"}).json()
    b = client.post("/api/sample", json={"key": "coins"}).json()
    assert a["id"] == b["id"] == "s-coins"
    assert client.post("/api/sample", json={"key": "../etc"}).status_code == 404


def test_upload_roundtrip_and_rejections():
    res = client.post("/api/image", content=_png(utils.demo_image(200, 120)),
                      headers={"X-Filename": "my%20photo.png"})
    body = res.json()
    assert res.status_code == 200 and body["info"]["name"] == "my photo.png"
    assert body["info"]["width"] == 200
    assert client.post("/api/image", content=b"not an image").status_code == 400
    too_big = client.post("/api/image", content=b"0" * (server.MAX_UPLOAD_BYTES + 1))
    assert too_big.status_code == 413


def test_huge_uploads_are_scaled_down_once():
    big = np.zeros((4500, 4500, 3), np.uint8)
    record = server.store(big, "big.png")
    h, w = record["orig"].shape[:2]
    assert w * h <= server.MAX_STORED_PIXELS


# ----------------------------------------------------------------- editor
def test_run_returns_every_stage_and_the_focused_image(studio_id):
    res = client.post("/api/run", json={"image": studio_id, "steps": steps_of("Edge hunter"), "focus": 2})
    body = res.json()
    assert res.status_code == 200
    assert [s["op"] for s in body["stages"]] == [n for n, _ in PRESETS["Edge hunter"]]
    assert body["focus"] == 2
    assert _decode_uri(body["image"]).shape[:2] == (body["size"][1], body["size"][0])
    assert {"ssim", "psnr", "changed", "sharpness_ratio"} <= set(body["metrics"])
    assert body["hist"]["base"]["mode"] == "rgb" and len(body["hist"]["out"]["L"]) == 256


def test_focus_minus_one_is_the_untouched_original(studio_id):
    body = client.post("/api/run", json={"image": studio_id, "steps": steps_of("Edge hunter"), "focus": -1}).json()
    assert body["metrics"]["psnr"] is None and body["metrics"]["ssim"] == pytest.approx(1.0)


def test_compare_against_previous_stage(studio_id):
    body = client.post("/api/run", json={"image": studio_id, "steps": steps_of("Edge hunter"),
                                         "focus": 1, "compare": "previous"}).json()
    assert body["base"] is not None                      # the grayscale stage, not the original


def test_hostile_pipelines_are_sanitised(studio_id):
    evil = [{"op": "rm -rf", "params": {}}, {"op": "Gaussian Blur", "params": {"ksize": 10 ** 9, "evil": 1}}]
    body = client.post("/api/run", json={"image": studio_id, "steps": evil, "focus": 0}).json()
    assert [s["op"] for s in body["stages"]] == ["Gaussian Blur"]


def test_missing_image_reports_a_recoverable_code():
    res = client.post("/api/run", json={"image": "deadbeef", "steps": []})
    assert res.status_code == 404 and res.json()["code"] == "image_missing"


def test_evicted_samples_are_rebuilt_transparently():
    server.IMAGES._data.pop("s-coins", None)
    assert client.post("/api/run", json={"image": "s-coins", "steps": []}).status_code == 200


def test_stages_are_cached_so_only_the_tail_recomputes(studio_id):
    steps = steps_of("Edge hunter")
    client.post("/api/run", json={"image": studio_id, "steps": steps, "focus": 2})
    before = len(server.STAGES)
    steps[2]["params"]["low"] = 33                       # change only the last stage
    client.post("/api/run", json={"image": studio_id, "steps": steps, "focus": 2})
    assert len(server.STAGES) == before + 1


def test_difference_view_adds_a_heat_map(studio_id):
    body = client.post("/api/run", json={"image": studio_id, "steps": steps_of("Edge hunter"),
                                         "focus": 2, "view": "difference"}).json()
    assert body["difference"].startswith("data:image/jpeg") and body["mean_delta"] > 0


def test_fourier_stage_exposes_its_spectrum():
    iid = client.post("/api/sample", json={"key": "interference"}).json()["id"]
    body = client.post("/api/run", json={"image": iid, "steps": steps_of("Ripple remover"), "focus": 0}).json()
    spec = body["spectrum"]
    assert {"spectrum", "mask", "filtered", "phase"} <= set(spec) and 0 < spec["energy_kept"] <= 100
    assert spec["roundtrip"] < 1e-6


def test_contours_stage_returns_measurements():
    iid = client.post("/api/sample", json={"key": "coins"}).json()["id"]
    body = client.post("/api/run", json={"image": iid, "steps": steps_of("Object counter"), "focus": 1}).json()
    assert body["measure"] and "circularity" in body["measure"][0]


def test_a_failing_stage_does_not_break_the_pipeline(studio_id, monkeypatch):
    def boom(img, **_):
        raise RuntimeError("kaboom")
    original = OPS["Sepia"]
    monkeypatch.setitem(OPS, "Sepia", original.__class__(**{**original.__dict__, "fn": boom}))
    body = client.post("/api/run", json={"image": studio_id, "focus": 1,
                                         "steps": [{"op": "Sepia"}, {"op": "Negative"}]}).json()
    assert body["stages"][0]["error"] and not body["stages"][1]["error"]


# ------------------------------------------------------- export and share
@pytest.mark.parametrize("fmt,mime", [("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WebP", "image/webp")])
def test_export_formats(studio_id, fmt, mime):
    res = client.post("/api/export", json={"image": studio_id, "steps": steps_of("Edge hunter"), "format": fmt})
    assert res.status_code == 200 and res.headers["content-type"] == mime
    assert "attachment" in res.headers["content-disposition"]
    assert cv2.imdecode(np.frombuffer(res.content, np.uint8), cv2.IMREAD_UNCHANGED) is not None


def test_full_resolution_export_uses_the_original():
    iid = client.post("/api/image", content=_png(utils.demo_image(1400, 900))).json()["id"]
    small = client.post("/api/export", json={"image": iid, "steps": [{"op": "Grayscale"}]})
    full = client.post("/api/export", json={"image": iid, "steps": [{"op": "Grayscale"}], "full": True})
    w_small = cv2.imdecode(np.frombuffer(small.content, np.uint8), cv2.IMREAD_UNCHANGED).shape[1]
    w_full = cv2.imdecode(np.frombuffer(full.content, np.uint8), cv2.IMREAD_UNCHANGED).shape[1]
    assert w_small == utils.PREVIEW_WIDTH and w_full == 1400


def test_code_export_is_valid_python():
    body = client.post("/api/code", json={"steps": steps_of("Document scanner")}).json()
    ast.parse(body["script"])
    assert body["recipe"].startswith("1. Grayscale")


def test_share_token_roundtrip():
    token = client.post("/api/share", json={"steps": steps_of("Retro cartoon")}).json()["token"]
    back = client.get(f"/api/share/{token}").json()["steps"]
    assert [s["op"] for s in back] == [n for n, _ in PRESETS["Retro cartoon"]]
    assert client.get("/api/share/garbage!!").json()["steps"] == []


# ---------------------------------------------------------- compare/learn
@pytest.mark.parametrize("kind", ["Filters", "Edges", "Thresholds", "Morphology", "Enhancement"])
def test_every_shootout(studio_id, kind):
    body = client.post("/api/compare", json={"image": studio_id, "kind": kind, "params": {}}).json()
    assert len(body["items"]) == 6 and body["caption"]
    assert all(it["src"].startswith("data:image/jpeg") for it in body["items"])


def test_filters_shootout_crowns_median_on_salt_and_pepper(studio_id):
    body = client.post("/api/compare", json={"image": studio_id, "kind": "Filters",
                                             "params": {"noise": "Salt & pepper"}}).json()
    assert body["items"][body["best"]]["label"] == "Median"


def test_unknown_shootout_is_rejected(studio_id):
    assert client.post("/api/compare", json={"image": studio_id, "kind": "Nope"}).status_code == 400


@pytest.mark.parametrize("kind", ["convolution", "equalization", "otsu"])
def test_scratch_experiments(studio_id, kind):
    body = client.post("/api/scratch", json={"image": studio_id, "kind": kind,
                                             "params": {"kernel": "Sharpen", "k": 99}}).json()
    assert len(body["panels"]) == 3 and "def " in body["source"]


def test_convolution_from_scratch_matches_opencv(studio_id):
    body = client.post("/api/scratch", json={"image": studio_id, "kind": "convolution",
                                             "params": {"kernel": "Gaussian"}}).json()
    assert dict(body["facts"])["verdict"] == "identical to OpenCV"
