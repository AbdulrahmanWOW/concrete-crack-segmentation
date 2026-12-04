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
