# Experiments

- `log.csv`: one row per run (run ID, date, author, pipeline, stage, method, parameters,
  seed, time, split, metric). Baseline and image-study rows are appended by
  `src.baselines`.
- `figures/`: saved figures referenced in the report.
- `results/`: development-only per-image baseline scores, predicted-area audit,
  resolution/gray-level scores, and a compact comparison JPEG. Resolution variants
  include threshold-127 IoU; gray-level variants include PSNR against the original
  256-level image because threshold-127 IoU is invariant under these quantization
  settings.

All tuning uses the development split only.

## Segmentation development study

From the repository root with the organized dataset available, run
`python -m src.segmentation_study`. Results go to
`experiments/results/segmentation/` and each setting is logged in
`experiments/log.csv`. A separate organized copy can be used via
`--data-root PATH`. The test split is excluded.

- Roberts uses compact 2×2 diagonal differences. Prewitt and Sobel use 3×3
  gradients, with Sobel weighting the central row or column to smooth across
  the difference direction. Magnitude combines both directions.
- Laplacian measures local curvature with a four-neighbor stencil. LoG adds
  a 5×5 Gaussian (sigma 1) to reduce texture responses. The detector cutoffs
  10, 20, and 40 span weak to strong responses.
- Four 3×3 line masks compare on-line and off-line averages, detecting dark
  centers in horizontal, vertical, and diagonal directions. Filters use
  reflected borders.
- Global cutoffs 96, 127, and 160 span strict to permissive dark-pixel
  classification around the existing 127 baseline. Otsu selects one cutoff
  per image by maximizing between-class variance. Our NumPy implementation
  chooses the lowest cutoff when scores tie within numerical roundoff.
- Adaptive mean and Gaussian use 15- and 31-pixel neighborhoods at working
  scale. Offsets of 5 and 10 test weak and strong local darkening.

### Development results at quarter scale

Each of the 30 settings was evaluated on the same 311 frozen development image/mask
pairs. IoU is averaged per image. See [summary.csv](results/segmentation/summary.csv)
and [per_image.csv](results/segmentation/per_image.csv) for all settings and scores.

| Method | Best tested setting | Mean IoU |
| --- | --- | ---: |
| Global threshold | threshold 127 | 0.4493 |
| Otsu | Per-image cutoff | 0.0605 |
| Adaptive mean | block size 15, C = 10 | 0.1442 |
| Adaptive Gaussian | block size 15, C = 10 | 0.1606 |
| Roberts | threshold 40 | 0.2976 |
| Prewitt | threshold 40 | 0.3668 |
| Sobel | threshold 40 | 0.3581 |
| Laplacian | threshold 20 | 0.1668 |
| LoG | threshold 10 | 0.2066 |
| Line masks | threshold 10 | 0.2000 |

- **Pipeline A** uses the global threshold at 127 as its segmentation starting
  point. It scored 0.4493 versus 0.0605 for Otsu in this comparison.
- **Pipeline B** uses Prewitt at threshold 40 as its starting point. It led the
  tested edge and adaptive methods, ahead of Sobel at 40 (0.3581) and the best
  adaptive setting (Gaussian, block size 15 and C = 10, at 0.1606). Prewitt
  highlights crack boundaries, so evaluate edge linking and region recovery
  when integrating it with the other stages.

These scores are for the standalone segmentation stage on the development split.
Prewitt 40 was the highest tested cutoff, so the recommendation applies to the
settings compared here.
