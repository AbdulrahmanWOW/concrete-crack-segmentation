# Experiments

- `log.csv`: one row per run (run ID, date, author, pipeline, stage, method, parameters,
  seed, time, split, metric). Baseline and image-study rows are appended by
  `src.baselines`.
- `figures/`: saved figures referenced in the report.
- `results/`: development-only per-image baseline scores, predicted-area audit,
  resolution/gray-level scores, and a compact comparison JPEG. The study uses the
  fixed threshold-127 baseline and identifies the lowest tested settings that retain
  nonzero IoU on its development example: 1/8 resolution and 4 gray levels.

All tuning uses the development split only.

## Segmentation development study

From the repository root with the organized dataset available, run
`python -m src.segmentation_study --author YOUR_GITHUB_USERNAME`. A separate
organized copy can be used via `--data-root PATH`. The command writes
[summary.csv](results/segmentation/summary.csv) and
[per_image.csv](results/segmentation/per_image.csv) and logs each development
setting in [log.csv](log.csv) using the shared evaluator. It only reads the
frozen development manifest at the configured working scale.

- Roberts uses compact 2×2 diagonal differences. Prewitt and Sobel use 3×3
  gradients. Sobel's weights smooth across the difference direction.
- Laplacian measures curvature with a four-neighbor stencil. LoG first smooths
  texture with a configurable Gaussian, set to 5×5 and sigma 1 in this study.
- Four 3×3 line masks compare on-line and off-line intensities to detect dark
  centers. The detectors use reflected borders. See `segment` for response
  normalization before thresholding.
- The detector grid adds 60 and 80 for Roberts, Prewitt and Sobel, 5 for line
  masks, and 1, 2 and 5 for LoG to test beyond the original best cutoffs.
- Global cutoffs 96, 127 and 160 bracket the existing baseline. Otsu maximizes
  between-class variance and takes the lowest cutoff on numerical ties.
- Adaptive mean and Gaussian compare 15- and 31-pixel neighborhoods to cover
  different amounts of nearby background at quarter scale. Offsets cover
  5, 10, 15, 20, 25, 30, 40 and 50 gray levels.

### Development results at quarter scale

All 64 settings use the same 311 image/mask pairs. Mean IoU weights each image
equally. The table shows the best tested setting for each method.

| Method | Best tested setting | Mean IoU |
| --- | --- | ---: |
| Global threshold | threshold = 127 | 0.4493 |
| Otsu | Per-image cutoff | 0.0605 |
| Adaptive mean | block_size = 31, c = 40 | 0.4636 |
| Adaptive Gaussian | block_size = 31, c = 30 | 0.4037 |
| Roberts | threshold = 40 | 0.2976 |
| Prewitt | threshold = 40 | 0.3668 |
| Sobel | threshold = 40 | 0.3581 |
| Laplacian | threshold = 20 | 0.1668 |
| LoG | threshold = 5 | 0.2569 |
| Line masks | threshold = 10 | 0.2000 |

- **Pipeline A** — Global threshold 127 (mean dev IoU 0.4493 versus 0.0605 for
  Otsu).
- **Pipeline B** — Adaptive mean with block size 31 and C = 40 (0.4636).
  At the same block size, C = 30 scored 0.4594 and C = 50 scored 0.4239.
  Prewitt at 40 remains the strongest tested detector (0.3668).

These are standalone segmentation scores on development data. Evaluate the
chosen settings again after connecting the preceding pipeline stages.

### In-pipeline segmentation ablations (Pipeline B reference, dev split only)

Reproduce with `python -m src.segmentation_ablation --author nouramma`. Starting from
`configs/pipeline_b.yaml` (3×3 median denoising → 3×3 Gaussian smoothing with σ = 0.8 at
1/4 scale), only the `segment` stage changes on all 311 development pairs (summary in
[results/segmentation_ablation/summary.csv](results/segmentation_ablation/summary.csv),
per-image CSVs in `results/segmentation_ablation/`, and all runs in `log.csv`).

#### Ablation 1: Threshold method (fixed Pipeline B preprocessing)

| Setting | Mean IoU | Std | Mean Dice | Time / image | Mean area (%) |
|---|---:|---:|---:|---:|---:|
| `global` (threshold = 127) | 0.4508 | 0.1975 | 0.5914 | 0.102 s | 3.92 |
| `otsu` | 0.0640 | 0.1475 | 0.0967 | 0.105 s | 45.20 |
| `adaptive_mean` (151, C = 30, ref. B) | **0.5794** | 0.1271 | **0.7248** | 0.103 s | 1.16 |
| `adaptive_gaussian` (151, C = 30) | 0.5676 | 0.1172 | 0.7164 | 0.137 s | 1.00 |
| `adaptive_gaussian` (31, C = 30) | 0.4103 | 0.1014 | 0.5739 | 0.107 s | 0.60 |

Adaptive mean (151, C = 30) wins inside Pipeline B (0.5794 IoU), slightly ahead of adaptive
Gaussian at the same window (0.5676 IoU) and 34 ms/image faster; Global 127 (0.4508) fails
under shadows and uneven illumination across photos, while Otsu (0.0640) splits the bimodal
background illumination instead of the tiny (~1–2 %) crack class, marking 45.2 % of each
image as crack on average.

#### Ablation 2: Sobel vs LoG as the segment stage (with optional closing)

| Setting | Mean IoU | Std | Mean Dice | Time / image | Mean area (%) |
|---|---:|---:|---:|---:|---:|
| `sobel` (threshold = 10) | 0.2127 | 0.1085 | 0.3380 | 0.118 s | 6.23 |
| `sobel` (threshold = 20) | 0.3996 | 0.0995 | 0.5634 | 0.118 s | 1.76 |
| `sobel` (threshold = 40) | 0.3531 | 0.1152 | 0.5102 | 0.118 s | 0.67 |
| `log` (5×5, σ = 1.0, threshold = 2) | 0.2394 | 0.0856 | 0.3784 | 0.106 s | 3.67 |
| `log` (5×5, σ = 1.0, threshold = 5) | 0.2796 | 0.0709 | 0.4320 | 0.106 s | 0.80 |
| `log` (5×5, σ = 1.0, threshold = 10) | 0.0967 | 0.0703 | 0.1690 | 0.106 s | 0.13 |
| `sobel` (20) + 5×5 ellipse closing | 0.4660 | 0.1230 | 0.6256 | 0.120 s | 2.15 |
| `sobel` (40) + 5×5 ellipse closing | **0.4943** | 0.1562 | **0.6448** | 0.120 s | 0.89 |
| `log` (5) + 5×5 ellipse closing | 0.4197 | 0.1089 | 0.5823 | 0.108 s | 1.13 |

Both derivative detectors trail adaptive thresholding (best raw edge IoU 0.3996 for Sobel 20
and 0.2796 for LoG 5 vs 0.5794 for adaptive mean) because derivatives fire on the two crack
walls—producing hollow double-edge ridges that miss the dark crack interior—while LoG's
extra 5×5 (σ = 1.0) Gaussian smoothing on top of Pipeline B's median and Gaussian stages
attenuates thin 1–3 px cracks. Appending a 5×5 elliptical closing bridges the double-edge
walls and boosts Sobel (40) from 0.3531 to 0.4943 IoU (and LoG 5 from 0.2796 to 0.4197),
confirming the hollow-interior effect, yet still remains 0.085 IoU below direct local
intensity thresholding.

## Morphology development study (Pipeline C)

**Recommendation: do not apply an opening to the segmentation mask.** On all 311
development images, every structuring element lowers the mean IoU of the best
segmentation output, and the larger ones damage every image: an opening removes thin
crack pixels faster than it removes texture false positives.

Input mask: `segment(gray, "adaptive_mean", block_size=31, c=40)`, the best setting
of the segmentation study (mean IoU 0.4636). Each structuring element is applied as an
opening at 1/4 scale and scored against the 1/4 mask.

| Structuring element | Mean IoU after (± std) | Images better / worse |
|---|---|---|
| none (input) | 0.4636 | – |
| line 3, 0° | 0.4540 ± 0.1040 | 122 / 189 |
| line 3, 90° | 0.4420 ± 0.1161 | 98 / 213 |
| ellipse 3 = cross 3 | 0.4331 ± 0.1210 | 76 / 235 |
| rect 3 | 0.3873 ± 0.1364 | 32 / 279 |
| line 5, 0° | 0.3723 ± 0.1324 | 31 / 280 |
| rect 5 | 0.1656 ± 0.1327 | 0 / 311 |
| rect 7 | 0.0503 ± 0.0735 | 0 / 311 |

The other settings are in
[morphology_study_dev.csv](results/morphology_study_dev.csv), and the per-image
scores are in
[morphology_study_dev_per_image.csv](results/morphology_study_dev_per_image.csv).
OpenCV's 3×3 ellipse is the same kernel as its 3×3 cross. Horizontal and vertical lines
hurt less than diagonal ones, because they keep cracks that run in their own direction.

For Pipeline C (#24), false positives should be removed by component size
(`remove_small_objects`) rather than by shape, and `closing` with a short line can
reconnect broken cracks. Neither has been measured yet; #24 should compare them
against no refinement. The measurement step is `measure`: 8-connected components,
crack area %, and *inspect* above the 0.5 % threshold in `configs/default.yaml`.

Reproduce with `structuring_element_study(pipeline_fn, "data/splits/dev.txt")` in
`src/morphology.py`, with `pipeline_fn` as above.
