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
  per image by maximizing between-class variance.
- Adaptive mean and Gaussian use 15- and 31-pixel neighborhoods at working
  scale. Offsets of 5 and 10 test weak and strong local darkening.

For Pipeline A, select between global and Otsu using mean dev IoU. For Pipeline
B, compare the highest-scoring adaptive and detector settings using the same
metric. If scores are similar, favor adaptive thresholding or line masks
because they predict crack regions directly. Confirm each choice after
including the preceding pipeline stages.
