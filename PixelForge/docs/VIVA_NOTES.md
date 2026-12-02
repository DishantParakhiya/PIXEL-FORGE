# PixelForge viva notes

Use the **From Scratch** and **Codex** tabs in the app while you revise. Each answer below is short on purpose: say it in your own words.

## The 60-second project pitch

PixelForge is an interactive image-processing studio with 55 classical algorithms and no neural networks. The algorithms are pure Python/OpenCV functions in `core/`, completely separate from the Streamlit interface, so they can be unit-tested. A registry describes every operation once (function, parameters, theory), and that one table drives the single-algorithm Lab, the multi-stage Forge Chain, the documentation, the Python exporter and the tests. I also re-implemented convolution, histogram equalization and Otsu thresholding in NumPy and verified them against OpenCV, and a pipeline built in the browser can be exported as a standalone script that reproduces the result exactly.

## Per-module questions

**Image representation.** An image is a NumPy array: height x width x channels, dtype uint8. OpenCV stores channels as BGR, not RGB, so I convert only at the display boundary.

**Grayscale.** $Y = 0.299R + 0.587G + 0.114B$. Green gets the largest weight because the eye is most sensitive to it.

**Interpolation (resize).** Each output pixel maps back to a non-integer source position. Nearest copies a pixel, linear averages 4 neighbours, cubic uses 16, area averages covered pixels and is best for shrinking.

**Brightness and contrast.** Point operation $g = \alpha f + \beta$. Alpha changes spread, beta shifts the mean. Values saturate at 0 and 255.

**Histogram equalization.** Map level $k$ through the normalised cumulative histogram: $s_k = \text{round}(255 \cdot (\text{cdf}(k) - \text{cdf}_{min}) / (N - \text{cdf}_{min}))$. It flattens the histogram. For colour images I equalize only luminance (Y of YCrCb); doing each RGB channel separately shifts the colours. The mapping curve is plotted in From Scratch.

**CLAHE.** Equalizes in tiles and clips each tile's histogram so noise in flat areas is not amplified.

**Gaussian blur.** Convolution with $G(x,y) \propto e^{-(x^2+y^2)/2\sigma^2}$. Separable into two 1-D passes. Good for Gaussian-like noise, blurs edges.

**Median blur.** Non-linear rank filter. An outlier pixel is never the median, so salt-and-pepper noise disappears while edges survive.

**Bilateral filter.** Weights neighbours by spatial distance and intensity difference, so smoothing does not cross strong edges. Slower than the others.

**Convolution vs correlation.** `cv2.filter2D` actually computes correlation (the kernel is not flipped). For symmetric kernels such as Gaussian they are identical. My `conv2d` does the same and matched OpenCV exactly (maximum difference 0) on every kernel I tested.

**Canny, four stages.** (1) Gaussian smoothing. (2) Gradient magnitude and direction with Sobel. (3) Non-maximum suppression keeps only ridge pixels along the gradient direction. (4) Hysteresis: above the high threshold is an edge; between the thresholds survives only if connected to a strong edge.

**Sobel vs Laplacian.** Sobel is a first derivative (gradient strength and direction). Laplacian is a second derivative (zero-crossing at edges), so it is much more noise sensitive. Both run in 64-bit float because negative responses would be clipped in uint8.

**Global vs adaptive thresholding.** Global uses one T for the whole image and fails under uneven lighting. Adaptive computes T from each pixel's neighbourhood mean or Gaussian-weighted mean minus C.

**Otsu.** Choose T that maximises between-class variance $\sigma_b^2 = w_0 w_1 (\mu_0 - \mu_1)^2$, equivalent to minimising within-class variance. Works best when the histogram is bimodal. The variance curve is plotted in From Scratch.

**K-means segmentation.** Alternate between assigning pixels to the nearest colour centre and moving each centre to the mean of its pixels. Minimises the sum of squared distances. I fit on a 120,000-pixel sample for speed and assign all pixels afterwards. The random seed is fixed so results repeat.

**Morphology.** Erosion keeps a pixel only if the structuring element fits inside the foreground; dilation keeps it if the element touches the foreground. Opening (erode then dilate) removes specks; closing (dilate then erode) fills holes; gradient (dilate minus erode) outlines. Morphology works on binary images, so my module binarizes first.

**Pencil sketch.** Gray, invert, Gaussian blur, then colour dodge: $S = 256 G / (255 - B)$, clipped. Flat areas go white, edges stay dark.

## Frequency domain

**Why bother with the DFT?** Convolution in space is multiplication in frequency: $g = \mathcal{F}^{-1}\{H \cdot \mathcal{F}\{f\}\}$. A filter that costs a $k \times k$ kernel per pixel becomes one array multiply. More importantly, some filters only exist here — a band-stop that removes one ring of frequencies has no spatial equivalent.

**Why the log when displaying a spectrum?** DC is typically millions of times larger than the high frequencies. On a linear scale you see one white dot. $\log(1 + |F|)$ compresses that range.

**Why is DC in the middle?** It is not, naturally — `fftshift` puts it there because that is how textbooks draw it, and it makes the radial symmetry of a filter obvious.

**Ideal vs Gaussian vs Butterworth.** An ideal filter cuts with a vertical wall. A sharp edge in one domain is a $\mathrm{sinc}$ ripple in the other, so the result rings — the Gibbs phenomenon, visible as ghost echoes beside strong edges. Gaussian has no sharp corner anywhere and never rings. Butterworth, $H = 1/(1 + (D/D_0)^{2n})$, interpolates: order 1 is gentle, order 10 is nearly ideal, and you can watch the ringing appear as you raise $n$.

**Periodic noise.** A repeating ripple is a tight pair of bright spikes in the spectrum. No blur removes it without destroying the picture, but a narrow band-stop ring through those spikes does. On the Interference sample that is worth about 14 dB of PSNR — and a *soft* Gaussian ring at the same radius is worth about 0.4 dB, because it is too fuzzy to cut the spikes without taking the image with them.

**Magnitude vs phase.** Magnitude says which frequencies are present; phase says where they line up. Phase carries most of what you would call content: swap two images' phases and each result follows its phase, not its magnitude.

**Is the transform lossy?** No. The app reports the round-trip error of a forward then inverse DFT, and it sits at floating-point dust ($10^{-11}$ or so). Everything you see changed came from the mask.

## Detection

**Contours.** The border-following algorithm (Suzuki and Abe) walks each connected region's boundary once and stores it as a point list, so a blob of thousands of pixels becomes a few hundred coordinates. Area and perimeter follow from Green's theorem, the centroid from image moments $\bar{x} = M_{10}/M_{00}$, and circularity is $4\pi A / P^2$ — 1 for a perfect circle, about 0.79 for a square. Everything depends on the binary image you feed it.

**Hough lines.** Every edge pixel votes for all lines through it. A line is parameterised as $\rho = x\cos\theta + y\sin\theta$ rather than $y = mx + c$ so vertical lines stay finite. Each pixel traces a sinusoid in $(\rho, \theta)$ space, and crossings are agreement. Because it is a vote, broken and partly occluded lines still win.

**Hough circles.** A circle needs $(a, b, r)$, so a brute-force accumulator would be 3-D and enormous. OpenCV's gradient method has edge pixels vote only along their own gradient direction, which is where a centre must lie; centres first, radii second.

**Harris corners.** Shifting a window by $(u,v)$ changes the patch by $[u\,v] M [u\,v]^T$, where $M$ is the windowed covariance of gradients. Both eigenvalues small is flat, one large is an edge, both large is a corner. Harris scores it as $R = \det(M) - k\,\mathrm{tr}(M)^2$ to avoid an eigendecomposition; Shi-Tomasi uses $\min(\lambda_1, \lambda_2)$ directly, which needs no $k$.

**ORB.** Detection alone cannot match two photos; each point needs a descriptor. ORB is FAST corners plus BRIEF — 256 brightness comparisons in 32 bytes, compared by Hamming distance. FAST has no orientation and BRIEF is not rotation invariant, so ORB adds an intensity-centroid angle and rotates the sampling pattern to match.

**Watershed.** Treat intensity as height and flood from seeds; dams form where floods meet. The seeds come from a distance transform, so the deep interior of each object is a local peak even when two objects are fused into one blob. That is why it separates touching coins where contour finding reports one object. Seeded this way it is reliable; run on raw gradients it over-segments badly.

## Measuring quality

**PSNR.** $10\log_{10}(255^2/\text{MSE})$. Simple, but it only knows pixel error: a one-pixel shift wrecks the score while looking identical.

**SSIM.** Compares local luminance, contrast and structure over an 11×11 Gaussian window, so it tracks what the eye notices. 1.0 is identical. I implemented it in `core/metrics.py` rather than importing scikit-image, to keep the dependency list at five packages.

**A low score is not a bad result.** A heavy effect is *meant* to move far from the original. The metrics answer "how far did this move it", not "was it good".

## Design questions

**Why does the project have two interfaces?** The Streamlit app was the first one. Streamlit reruns the whole script on every interaction and lays every page out as a vertical stack, which is fine for a lab notebook and wrong for an editor. PixelForge Studio replaces it with a FastAPI server and a hand-written single-page front end: a real canvas with zoom, pan and split comparison, a pipeline timeline you can drag to reorder, undo and redo, and keyboard shortcuts. Because the algorithms live in `core/`, which imports neither framework, both interfaces run the same engine and nothing was rewritten.

**How does the Studio stay responsive while you drag a slider?** Two mechanisms. The server caches every pipeline *stage*, keyed by a hash of the image and all the steps before it, so changing stage four recomputes stage four onward and serves the rest from memory. And the browser keeps at most one request in flight: edits made while it runs only mark the state dirty, and one follow-up request carries the newest state, so a fast drag never builds a queue of stale work.

**Is it safe to accept pipelines from a browser?** Every incoming pipeline, whether from the API or a share link, goes through one validator that drops unknown operation names and unknown keys and clamps every value to its declared range. Uploads are size-limited, decoded through Pillow's validation, and kept only in memory.

**Why separate core and UI?** So algorithms are testable without a browser, and so the same function serves the Lab, the Chain and the tests.

**Why a registry?** Adding an algorithm is one entry; the controls, the chain, the documentation page and the smoke test all pick it up.

**Why does Lab use a downscaled preview?** Streamlit reruns the script on every slider move. Processing 860 px wide keeps it interactive; export can use the full-resolution original.

**How do you know it works?** 261 tests. 92 on the algorithms (every operation on colour, gray and odd-sized inputs, and a check that none of them modifies its input), 118 on the newer modules, 51 that drive the real Streamlit app through every mode and preset, and 16 on the HTML the UI injects. They assert behaviour, not just absence of crashes: that median blur really beats Gaussian on salt-and-pepper noise, that an ideal frequency cut rings where a Gaussian one does not, that watershed splits two discs that contour finding reports as one, and that the exported Python script reproduces the app's output pixel for pixel.

**How does the code export work?** `core/codegen.py` parses the `core` modules with `ast` and copies the real source of each function the pipeline uses, resolving dependencies through the defining module and then `utils`. So the exported script *is* the code that ran, not a hand-written imitation that can drift out of date. A test runs the generated file in a subprocess and compares its output with the app's.

**Is the share link safe?** The URL carries only the recipe, never the image. Incoming tokens are rebuilt against the registry rather than trusted: unknown operation names are dropped, unknown parameter keys are dropped, and every value is coerced to its declared type and clamped to its declared range. A hostile link can produce a boring pipeline, never an unexpected call.

**Why cache, and why does the timing still look honest?** Streamlit reruns the whole script on every widget change, so without a cache a 900 ms operation would run again whenever an unrelated slider moved. The measured duration is cached alongside the image, so the number shown stays the real cost of the first run instead of collapsing to 0 ms on a cache hit.

**What are the limitations?** Cropping uses percentages rather than a drag box; parameters measured in pixels (kernel sizes) are applied as-is at full resolution, so a full-size export looks relatively less blurred than the preview; background removal solves its graph cut at 360 px and scales the mask up, because full resolution costs tens of seconds; no GPU acceleration anywhere.

## Things to try live during the demo

1. **Fourier, Interference sample.** Point out the two bright spikes in the spectrum, apply an ideal band-stop at cutoff 37 / width 4, and watch the ripple vanish. Then switch the profile to Gaussian at the same radius and show that it barely works — that contrast is the whole lesson about transition sharpness.
2. **Lab, Detect, Watershed on the Coins sample.** Run Contours first: touching coins come back as one object. Then Watershed separates them.
3. **Arena, Filters** with salt-and-pepper noise injected: point out that median wins on PSNR and say why an outlier can never be the median.
4. **Arena, Thresholds** on the Lit document sample: a global threshold loses outright to the adaptive ones, which is what the shadowed corner is there to prove.
5. **Forge Chain:** load **Document scanner**, drag the inspect slider across the stages, then open the Python export and point out that the functions are the real source, not a retyped copy.
6. **From Scratch, Convolution:** show the "Difference x50" frame is black, then open the source.
7. **Lab, Segment, Threshold:** switch between Binary and Otsu and read the computed T in the film-edge strip.
8. **Share the link.** Copy the address bar on a built chain, open it in a new tab, and show every slider restored.
