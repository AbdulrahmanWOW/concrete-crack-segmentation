# 4 Data preparation and baselines (Hazem)

**Loading** (`src/data.py`). There is one loader for the whole project: `load_image`
reads a JPEG with EXIF orientation applied and returns gray `uint8`, and `load_mask`
returns a binary 0/1 mask at the same size. Both are resized to the working scale, the
image with area averaging and the mask with nearest neighbour, so mask values stay
0/1. Every evaluation checks that image and mask have the same shape and raises an
error otherwise; a mask is never resized to fit its image, because that silently
hides a wrong pairing.

**Working scale: 1/4 (1008 × 756).** We shrank every development image by 1, 2, 4 and
8 and enlarged the ground truth back the same way. At 1/4 the mask keeps a mean IoU of
0.87 with the full-resolution mask (worst image 0.73); at 1/8 it falls to 0.75 (worst
0.51), as thin cracks break up. The threshold-127 IoU does not drop with scale (0.4398
at 1/1, 0.4521 at 1/4; this study scores the enlarged mask at full resolution, while the
baseline's 0.4493 below is scored at 1/4). 1/4 is therefore the smallest scale that keeps the cracks, with
16 times fewer pixels than the original. Gray levels are kept at 256: thresholding at
127 gives the same IoU at 256, 64, 16 and 4 levels, but 4 levels drop the PSNR to 16.6 dB
and add false edges (Fig. 1).

**NumPy implementations.**

- **`bgr_to_gray`** computes `Y = 0.299 R + 0.587 G + 0.114 B`. For `uint8` input it uses
  OpenCV's 15-bit fixed point, `(3735 B + 19235 G + 9798 R + 2^14) >> 15`. It equals
  `cv2.cvtColor(…, COLOR_BGR2GRAY)` (`np.array_equal`) for all 16.7 million colours.
  This is a pixel-wise operation, so it has no border.
- **`area_downscale`** averages non-overlapping `f × f` blocks. It equals
  `cv2.resize(…, INTER_AREA)` (`np.array_equal`) for `uint8` at factors 1–5 and 8, and
  is within 1e-5 for float input. **Border:** it uses no padding; rows and columns that
  do not fill a whole block are dropped. **Hand-worked example** (`tests/test_data.py`):
  the 4 × 4 image with rows 1–4, 5–8, 9–12, 13–16 at `f = 2` gives the block means
  (1+2+5+6)/4 = 3.5, 5.5, 11.5 and 13.5. OpenCV rounds an exact half up when
  `f = 2` (`(sum + 2) >> 2`), giving 4, 6, 12 and 14; for other factors it rounds half to
  even, so 2.5 → 2 and 3.5 → 4.

**Metrics** (`src/metrics.py`). IoU is the primary metric, because it counts both
missed cracks and false alarms and is not inflated by the large background. Dice is
reported as well, and PSNR measures restoration quality. Two empty masks score 1 by
convention.

**Controlled degradation** (`degrade`, used for the robustness tests in Section 4). The function adds Gaussian, speckle,
Poisson or salt-and-pepper noise with a fixed seed, reusing the restoration module's
noise models. The real photos have a noise of only about 1.2 gray levels. The three
levels of Gaussian, speckle and Poisson are therefore set to the same noise std at
mid-gray, 5 / 15 / 25 gray levels, so that the noise types can be compared;
salt-and-pepper uses 1 / 5 / 10 % of pixels.

**Baselines** (311 development pairs, 1/4 scale):

| Baseline | Mean IoU | Std | Worst / best image | Mean Dice |
|---|---|---|---|---|
| Trivial: global threshold 127 | 0.4493 | 0.1852 | 0.0141 / 0.8498 | 0.5933 |
| Simple: Otsu + one 3 × 3 opening | 0.0632 | 0.1354 | 0.0067 / 0.8278 | 0.0986 |

The two parameters are the ones the specification fixes for the baselines: a global
threshold at 127, and Otsu followed by a single 3 × 3 opening. Otsu fails because the
crack is a tiny fraction of each image, so its two-class split falls inside the
background texture. It marks 43.8 % of the pixels as crack on average, and 116 of the
311 images get more than half of their pixels marked. The opening only removes 5.1
points of that, so the error comes from the threshold, not the morphology. A first
run without EXIF orientation had scored 0.2629 and 0.0400; both runs are kept in
`experiments/log.csv`.

*Fig. 1.* One development image (011): source, ground truth, the four scales with the IoU
of the enlarged mask against the full-resolution mask, and the four gray-level counts
with their PSNR (`report/figures/04_resolution_gray_levels.jpg`).
