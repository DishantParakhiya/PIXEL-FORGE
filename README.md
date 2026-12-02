<div align="center">

![PixelForge](PixelForge/docs/banner.png)

**An image editor built on classical computer vision.** Stack 55 algorithms into a pipeline, watch every
stage develop, score every result, and export the whole thing as runnable Python.

[![tests](https://github.com/DishantParakhiya/PIXEL-FORGE/actions/workflows/ci.yml/badge.svg)](https://github.com/DishantParakhiya/PIXEL-FORGE/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![FastAPI](https://img.shields.io/badge/server-FastAPI-009688)
![License](https://img.shields.io/badge/license-MIT-green)
![Operations](https://img.shields.io/badge/operations-55-e2502a)

</div>

> **Live demo:** _not deployed yet._ Follow [Put it online](#put-it-online), then replace this line with your link.

![The PixelForge Studio editor](PixelForge/docs/screenshot-editor.png)

---

## What it is

PixelForge Studio is a browser-based image editor whose every tool is a classical computer-vision
algorithm: 55 of them across nine categories, and no neural networks anywhere. It runs on the machine
serving the page, with no database, no paid API, no GPU, and no stored uploads.

It is built to be *understood*, not just used. Every result carries the numbers that justify it, every
pipeline exports as a Python script that runs without PixelForge installed, every recipe fits in a URL,
and every operation comes with the mathematics behind it.

## How it works

The interface follows the layout people already know from photo editors.

| Area | What it does |
|---|---|
| **Tools** (left) | All 55 operations, grouped and searchable (press <kbd>/</kbd>). Each shows a one-line description. Twelve **recipes** above them load a finished pipeline in one click. |
| **Canvas** (centre) | The image on a dark pasteboard. Drag the split to compare, hold <kbd>\\</kbd> to see the original, scroll to zoom, drag to pan. Switch between split, after, before, a **difference** heat map and, for frequency filters, the **spectrum** view. |
| **Inspector** (right) | The selected stage's settings, plus a live scorecard (SSIM, PSNR, pixels moved, sharpness), a histogram, and, where relevant, the object measurements or the Fourier energy readout. |
| **Pipeline** (bottom) | Every stage as a card with its own thumbnail and timing. Click to inspect, drag to reorder, switch a stage off without deleting it, or remove it. Undo and redo cover all of it. |

Two more workspaces sit beside the editor:

- **Compare** runs rival algorithms on the same image and charts their scores: five denoisers against
  injected noise ranked by PSNR, five edge detectors, five thresholds, five morphological operations,
  five ways to lift contrast.
- **Learn** is a searchable reference: every operation's theory with typeset maths, its settings, and a
  *Try it on your image* button. Its *Under the hood* section runs convolution, histogram equalization
  and Otsu thresholding written in bare NumPy next to OpenCV, with the difference measured.

## What makes it worth a look

**Export the pipeline as real Python.** Build a pipeline, open Export, and download a self-contained
script that needs nothing but `cv2` and `numpy`:

```bash
python pixelforge_pipeline.py photo.jpg result.png
```

The script is not a hand-written approximation. Each function's source is lifted out of `core/` by
parsing the module, so the exported code *is* the code that ran, and a test asserts it reproduces the
app's output pixel for pixel.

**Share a recipe in a URL.** The address bar always holds `?chain=…` for the current pipeline. Send it and
the other person gets every stage and every setting rebuilt. Only the recipe travels, never your image,
and incoming links are rebuilt against the registry rather than trusted.

**Numbers, not vibes.** SSIM, PSNR, pixels moved and sharpness on every result turn "this filter is
better" into a claim you can check. Compare's scores are honest: median wins salt-and-pepper noise,
and the test suite holds it to that.

**Fast where it matters.** Results are cached per pipeline stage, so dragging a slider on stage four
recomputes stage four onward and serves the rest from memory. Requests are serialised, so a fast drag
never queues up stale work.

**Seven sample images, drawn in code.** No photographs are shipped. Each sample is built to make one
family of algorithms obviously succeed or fail: a lit document that defeats a global threshold,
touching coins that defeat contour counting, a ripple that defeats every blur ever written. The
**Watch the Fourier demo** button on the welcome page removes that ripple in one click.

## The catalogue

| Category | Operations |
|---|---|
| **Basic** | Grayscale, Resize, Rotate, Free Rotate, Flip, Crop, Colour Spaces |
| **Enhance** | Brightness & Contrast, Histogram Equalization, CLAHE, Gamma, Unsharp Mask, Sharpen, White Balance, Saturation |
| **Filters** | Gaussian, Median, Bilateral, Average, Non-local Means, Motion Blur, Add Noise |
| **Edges** | Canny, Sobel, Laplacian, Scharr, Difference of Gaussians |
| **Segment** | Threshold, Adaptive Threshold, K-Means, Colour Mask, Background Removal |
| **Morphology** | Erosion, Dilation, Opening, Closing, Gradient, Top-hat, Black-hat |
| **Frequency** | Fourier Filter (low / high / band-pass / band-stop × ideal / Gaussian / Butterworth) |
| **Detect** | Contours, Hough Lines, Hough Circles, Harris Corners, Shi-Tomasi Corners, ORB Keypoints, Watershed |
| **Effects** | Pencil Sketch, Cartoon, Sepia, Negative, Outline, Vignette, Pixelate, Posterize, Solarize, Emboss, Oil Paint, Halftone, Stylize, Detail Enhance |

## Keyboard

| Key | Action |
|---|---|
| <kbd>\\</kbd> (hold) | Show the original |
| <kbd>B</kbd> / <kbd>D</kbd> | Split view / difference map |
| <kbd>F</kbd> / <kbd>0</kbd> / <kbd>+</kbd> <kbd>−</kbd> | Fit / 100% / zoom |
| <kbd>/</kbd> | Search tools |
| <kbd>[</kbd> <kbd>]</kbd> | Previous / next stage |
| <kbd>H</kbd> / <kbd>Del</kbd> | Switch the stage off / remove it |
| <kbd>Ctrl</kbd> <kbd>Z</kbd> | Undo (add <kbd>Shift</kbd> to redo) |
| <kbd>E</kbd> / <kbd>?</kbd> | Export / all shortcuts |

Images can also be dropped anywhere on the page or pasted with <kbd>Ctrl</kbd> <kbd>V</kbd>.

## Run it locally

Python 3.11 or newer.

```bash
git clone https://github.com/DishantParakhiya/PIXEL-FORGE
cd PIXEL-FORGE/PixelForge

python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m uvicorn server:app --port 8000
```

Then open <http://localhost:8000>. Or just double-click `run.bat` on Windows, or run `bash run.sh`.

## Put it online

The Studio is a small FastAPI server, so it deploys anywhere that runs a container. A `Dockerfile` is
included at the repository root and installs only what the Studio needs.

**Render (free tier, simplest):**

1. Push this repository to GitHub.
2. At [render.com](https://render.com), choose **New → Web Service** and connect the repository.
3. Render detects the `Dockerfile`. Pick the free instance type and deploy.

**Hugging Face Spaces (free):** create a Space with the **Docker** SDK, push this repository to it, and
make sure the Space's README header contains `sdk: docker` and `app_port: 7860`.

The free tiers sleep when idle, so the first visit after a quiet spell takes a few seconds to wake.

### The classic interface

The original Streamlit interface is still here, unchanged in behaviour, as `app.py`:

```bash
streamlit run app.py
```

It can be deployed on [Streamlit Community Cloud](https://share.streamlit.io) with main file path
`PixelForge/app.py`.

## Architecture

```
Dockerfile              Container for the Studio (Render, Hugging Face, Fly.io …)
PixelForge/
  server.py             FastAPI: the JSON API over core/, with per-stage caching
  web/                  The Studio front end. Plain ES modules, no build step.
    index.html          Welcome screen, editor shell, dialogs
    styles.css          The whole visual design
    js/app.js           Boot, workspaces, image library, export, sharing, shortcuts
    js/store.js         Pipeline state, undo history, the render scheduler
    js/editor.js        Tools, canvas (zoom, pan, split), inspector, timeline
    js/compare.js       The scored comparison board
    js/learn.js         Theory reader and the NumPy-vs-OpenCV experiments
    js/ui.js            Icons, controls, maths renderer, SVG charts
  core/                 Pure functions: image in, image out. No web or UI imports.
    registry.py         One declarative table of every operation, parameter and proof
    arena.py            The Compare shootouts, with their controls declared as data
    frequency.py        DFT, spectra and transfer functions
    detection.py        Contours, Hough transforms, corners, keypoints, watershed
    metrics.py          MSE, PSNR, SSIM, sharpness
    codegen.py          Pipeline -> standalone Python, by parsing core/
    share.py            Pipeline <-> URL token; also validates every pipeline the API receives
    samples.py          Seven procedural test images
    scratch.py          NumPy-only implementations
    basic · enhancement · filters · edges · segmentation · morphology · effects · histograms · utils
  app.py, ui/           The classic Streamlit interface
  tests/                Algorithms, API, both interfaces
  tools/make_banner.py  Regenerates the banner from the current code
  docs/VIVA_NOTES.md    Revision notes and likely examiner questions
```

Rules the code sticks to:

- `core/` imports neither FastAPI nor Streamlit, so both interfaces share one engine and every algorithm
  is testable on its own.
- Images are `uint8` NumPy arrays in OpenCV's BGR order. The original upload is never modified; live
  work runs on a copy 860 px wide, and export can run on the full-resolution original.
- Everything arriving from a browser, whether a share link or an API call, goes through one validator
  that drops unknown operations and clamps every value to its declared range.
- Adding an operation to `registry.py` makes it appear in the tools panel, Learn, the exporter, both
  interfaces and the test suite at once.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite asserts behaviour, not just absence of crashes: that median blur beats Gaussian on
salt-and-pepper noise, that an ideal frequency cut rings where a Gaussian one does not, that watershed
separates two discs that contour finding reports as one, that the exported script reproduces the app
pixel for pixel, that only the changed tail of a pipeline is recomputed, and that a hostile pipeline
can produce a boring result but never an unexpected call.

## License

MIT. See [LICENSE](LICENSE).
