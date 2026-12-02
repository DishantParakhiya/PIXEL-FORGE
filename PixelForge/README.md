# PixelForge — developer notes

The overview, screenshots, catalogue and deployment steps live in the
[repository README](../README.md). This file covers the things a developer or an examiner needs
that do not belong on the landing page.

## Quick start

```bash
pip install -r requirements.txt
python -m uvicorn server:app --port 8000      # PixelForge Studio, the main interface
streamlit run app.py                          # the classic interface
```

Tests: `pip install -r requirements-dev.txt && pytest`

## The two interfaces

Both sit on the same `core/` engine, which imports neither web framework.

- **PixelForge Studio** (`server.py` + `web/`) is the main interface: a FastAPI JSON API and a
  single-page editor written as plain ES modules with no build step. `web/js/store.js` owns the
  pipeline, undo history and the render scheduler; everything else renders from it.
- **The classic interface** (`app.py` + `ui/`) is the original Streamlit app, kept working and tested.

Server design points worth knowing:

- Pipelines are cached per stage, keyed by a hash of the image id and every step up to that stage, so
  editing stage *n* recomputes only stages *n* onward.
- The browser never has more than one render request in flight. While one runs, further edits only mark
  the state dirty, and a single follow-up request carries the latest state.
- Images live in a bounded in-memory LRU. If the server drops one, the API answers `image_missing` and
  the browser re-sends it from the copy it still holds, without the user noticing.
- Every pipeline from the browser goes through `share.sanitize`, the same validator that guards share
  links.

Regenerate the README banner after changing an algorithm: `python tools/make_banner.py`

## How it maps to the project plan

All three levels are implemented: Level 1 (upload, resize, grayscale, brightness/contrast, Gaussian
and median filters, Canny, thresholding, download), Level 2 (bilateral, Sobel, Laplacian, morphology,
histograms, stage comparison) and Level 3 (pencil sketch, cartoon, K-means, processing chain,
comparison dashboard).

Changes from the written plan, and why:

- **Independent Mode and Pipeline Mode both exist.** Lab always processes the original. Forge Chain is
  the explicit pipeline mode.
- **Morphology binarizes first** (Otsu, fixed, or none), so the threshold-then-morphology demo works
  inside one module.
- **A draggable reveal slider was added** even though the plan called it optional.
- **From Scratch mode was added** because viva examiners ask what happens underneath `cv2.something()`.
- **Frequency-domain and feature-detection work was added** beyond the plan: the DFT, transfer
  functions and their ringing behaviour, plus contours, Hough transforms, corner detectors and
  watershed. These are standard syllabus units that the original plan left out.
- **The syllabus unit mappings from the plan are not in the app.** Check them against your actual
  syllabus before putting them in the report.

## Design rules

- Images are `uint8` NumPy arrays in OpenCV's BGR order; conversion to RGB happens only in
  `utils.to_display_rgb`, at the display boundary.
- The original upload is never modified. Live processing uses a copy downscaled to
  `utils.PREVIEW_WIDTH` (860 px); export can run on the full-resolution original.
- `core/` imports no Streamlit, so every algorithm is testable without a browser.
- Even kernel sizes are prevented by the slider step and forced odd inside the functions
  (`utils.odd`).
- Uploads are validated: JPG or PNG only, corrupted files and images over 60 MP are rejected with a
  clear message, EXIF rotation is applied, and transparency is flattened onto white.
- Results are cached with `st.cache_data`, keyed on the image and the parameter tuple. The measured
  duration is cached with the image, so the reported time stays the real cost of the first run instead
  of collapsing to 0 ms on a cache hit.

## Adding an operation

Write the function in the right `core/` module as a pure `fn(img, **params) -> img` (or
`-> (img, note)`), then add one `Op(...)` entry to `core/registry.py`. It then appears in Lab, Forge
Chain, the Codex, the Python exporter, the share-link validator and the test suite without any further
wiring.

Two things the registry test will hold you to: the function must work on colour, grayscale and
odd-sized images, and it must not modify its input.

## Things worth knowing before you change them

- `core/codegen.py` builds the exported script by parsing `core/` with `ast` and copying the real
  source of each function it needs, resolving dependencies through the defining module and then
  `utils`. If you move a helper somewhere those two lookups cannot see, export breaks — and
  `test_generated_script_is_valid_python` will say so.
- `detection.hough_lines` and `hough_circles` normalise OpenCV's return shape: version 4 returns
  `(N, 1, 4)` and version 5 returns `(N, 4)`.
- `segmentation.remove_background` solves the graph cut at `GRABCUT_WIDTH` and scales the mask back
  up. Full resolution costs tens of seconds for a boundary that moves a pixel or two.
- The "Ripple remover" preset uses an **ideal** band-stop, not a Gaussian one. At the same radius the
  Gaussian ring is too soft to notch out the interference spikes: it gains about 0.4 dB where the
  ideal ring gains about 14 dB.

## Revision material

`docs/VIVA_NOTES.md` has the likely examiner questions. The Codex mode inside the app carries the
derivation for every operation and is searchable.
