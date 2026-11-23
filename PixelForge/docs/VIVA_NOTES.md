# PixelForge viva notes

Use the **From Scratch** and **Codex** tabs in the app while you revise. Each answer below is short on purpose: say it in your own words.

## The 60-second project pitch

PixelForge is an interactive image-processing studio. The algorithms are pure Python/OpenCV functions in `core/`, completely separate from the Streamlit interface, so they can be unit-tested. A registry describes every operation once (function, parameters, theory), and that one table drives the single-algorithm Lab, the multi-stage Forge Chain, the documentation and the tests. I also re-implemented convolution, histogram equalization and Otsu thresholding in NumPy and verified them against OpenCV.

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

## Design questions

**Why separate core and UI?** So algorithms are testable without a browser, and so the same function serves the Lab, the Chain and the tests.

**Why a registry?** Adding an algorithm is one entry; the controls, the chain, the documentation page and the smoke test all pick it up.

**Why does Lab use a downscaled preview?** Streamlit reruns the script on every slider move. Processing 860 px wide keeps it interactive; export can use the full-resolution original.

**How do you know it works?** 64 unit tests (every operation on colour, gray and odd-sized inputs; scratch implementations vs OpenCV; invalid-file handling) and 21 tests that drive the real Streamlit app through every mode.

**What are the limitations?** Rotation is 90-degree steps only; cropping uses percentages rather than a drag box; parameters measured in pixels (kernel sizes) are applied as-is at full resolution, so a full-size export looks relatively less blurred than the preview; no GPU acceleration.

## Things to try live during the demo

1. Lab, Filters: Add Noise (salt and pepper), then switch the Arena to Filters and point out which filter scores the highest PSNR and why.
2. Forge Chain: load **Document scanner**, then drag the inspect slider across the stages.
3. Lab, Segment, Threshold: switch mode between Binary and Otsu and read the computed T in the film-edge strip.
4. From Scratch, Convolution: show the "Difference x50" frame is black, then open the source.
5. Lab, any operation: switch the view to Delta map to show exactly where pixels changed.
