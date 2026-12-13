# 4 Segmentation (Nour Eldeen Mohamed)

**Role and operators** (`src/segmentation.py`). Each operator maps a 2-D grayscale `uint8`
image (`[0, 255]`) to a same-shape binary `uint8` mask (`{0, 1}`, crack = 1). We compare ten
classical methods—four thresholds (`global`, `otsu`, `adaptive_mean`, `adaptive_gaussian`)
and six discontinuity detectors (`roberts`, `prewitt`, `sobel`, `laplacian`, `log`, `line`)—first
standalone on the 311 quarter-scale development pairs (`src/segmentation_study.py`) and then
inside Pipeline B (`src/segmentation_ablation.py`, #48) after fixed `3 × 3` median denoising
and `3 × 3` Gaussian smoothing (`σ = 0.8`).

- **Gradients (Roberts, Prewitt, Sobel):** Roberts uses `2 × 2` diagonal differences (gain
  `1`) to preserve 1 px steps; Prewitt (`3 × 3` uniform, divided by `3`) and Sobel (`[1, 2, 1]`
  transverse smoothing, divided by `4`) damp surface grit. Gains `1, 3, 4` normalize
  `threshold` (`10–80`) into grayscale contrast units rather than raw kernel sums.
- **Second-order and line masks (Laplacian, LoG, line):** Laplacian applies the 4-neighbour
  stencil divided by `2`. LoG adds a `5 × 5` Gaussian (`σ = 1.0`)—the smallest odd filter
  wider than `3 × 3` that suppresses fine aggregate grit before second differentiation—and
  thresholds `|Laplacian| / 2` (`2, 5, 10` bracket its peak). Four `3 × 3` directional line
  masks (`0°, 45°, 90°, 135°`; centre `−2`, off-line `+1`, divided by `6`) take the maximum
  positive response to favour dark crack centres.
- **Thresholds:** `global` uses `gray <= 127` to match the project baseline; `otsu` is
  parameter-free and maximizes two-class histogram variance; `adaptive_mean` and
  `adaptive_gaussian` test `gray < local_average − C`. Inside Pipeline B, `block_size = 151`
  (~1/5 of image height at 1/4 scale) tracks illumination gradients without swallowing the
  crack, while `C = 30` rejects residual texture (`block_size = 31, C = 40` won standalone
  before upstream smoothing removed fine grit).

**NumPy implementations, library checks and borders** (`tests/test_segmentation.py`).

- **`sobel_magnitude_numpy`** pads by 1 px with `mode="reflect"` (`BORDER_REFLECT_101`),
  evaluates `3 × 3` derivatives via slicing, and returns `np.hypot(dx, dy)`, matching
  `cv2.Sobel` + `cv2.magnitude` within `max |diff| <= 2e-4`. **Hand-worked `3 × 3` example:**
  on `[[0, 10, 20], [10, 20, 30], [20, 30, 40]]`, centre `dx = (20 + 2·30 + 40) − (0 + 2·10 + 20) = 80`
  and `dy = 80`, giving raw magnitude `sqrt(12800) ≈ 113.14` and scaled response `28.28`
  (kept at `20`, dropped at `40`); reflected borders cancel normal derivatives (`80` at
  edges, `0` at corners).
- **`otsu_threshold_numpy`** accumulates a 256-bin histogram (`np.bincount`) and maximizes
  `w0(t)·w1(t)·(μ0(t) − μ1(t))^2` in `float64`, picking the lowest cutoff within `8·eps` on
  ties (`[[0, 0, 0], [0, 1, 9], [9, 9, 9]]` scores `1095.2` at `t = 0` vs `1548.8` at
  `t = 1..8`, selecting `t = 1`); masks match OpenCV Otsu via `np.array_equal`.
- **Border summary:** all spatial detectors use `BORDER_REFLECT_101` to avoid artificial step
  edges; `adaptiveThreshold` uses `BORDER_REPLICATE`; `global` and `otsu` are pointwise.

**Standalone study vs in-pipeline ablations (311 dev pairs, 1/4 scale).** Standalone
(`experiments/results/segmentation/summary.csv`), peak mean IoUs were adaptive mean `(31, 40)`
`0.4636`, global `127` `0.4493`, adaptive Gaussian `(31, 30)` `0.4037`, Prewitt `40` `0.3668`,
Sobel `40` `0.3581`, Roberts `40` `0.2976`, LoG `5` `0.2569`, line `10` `0.2000`, Laplacian
`20` `0.1668`, and Otsu `0.0605`. Table 1 isolates `segment` inside Pipeline B:

*Table 1.* In-pipeline segmentation ablations on 311 development pairs (`configs/pipeline_b.yaml`
preprocessing fixed; full rows in `experiments/results/segmentation_ablation/summary.csv`).

| Group | Segment stage (+ optional refine) | Mean IoU | Std | Mean Dice | Time/img | Area (%) |
|---|---|---:|---:|---:|---:|---:|
| Threshold | `global` (`127`) | 0.4508 | 0.1975 | 0.5914 | 0.102 s | 3.92 |
| Threshold | `otsu` | 0.0640 | 0.1475 | 0.0967 | 0.105 s | 45.20 |
| Threshold | `adaptive_mean` (`151, C = 30`, ref. B) | **0.5794** | 0.1271 | **0.7248** | 0.103 s | 1.16 |
| Threshold | `adaptive_gaussian` (`151, C = 30`) | 0.5676 | 0.1172 | 0.7164 | 0.137 s | 1.00 |
| Threshold | `adaptive_gaussian` (`31, C = 30`) | 0.4103 | 0.1014 | 0.5739 | 0.107 s | 0.60 |
| Edges | `sobel` (`10 / 20 / 40`; peak **20** stats) | 0.2127 / **0.3996** / 0.3531 | 0.0995 | 0.5634 | 0.118 s | 1.76 |
| Edges | `log` (`5×5, σ=1`, `2 / 5 / 10`; peak **5** stats) | 0.2394 / **0.2796** / 0.0967 | 0.0709 | 0.4320 | 0.106 s | 0.80 |
| Edge+close | `sobel` (`40`) + `5 × 5` ellipse closing | **0.4943** | 0.1562 | **0.6448** | 0.120 s | 0.89 |
| Edge+close | `log` (`5`) + `5 × 5` ellipse closing | 0.4197 | 0.1089 | 0.5823 | 0.108 s | 1.13 |

**Why global, Otsu and edge detectors trail adaptive thresholding.** Our 20-pair audit
(`data/README.md`) showed that cracks cover only `0.87%–4.61%` of an image (median `1.16%`)
with `0.367` histogram overlap against shaded concrete. Global `127` (`0.4508` IoU) floods
dark slabs and misses cracks on bright walls, while Otsu (`0.0640`) partitions concrete
illumination modes and marks `45.20%` of each photo (Fig. 1). Adaptive mean `(151, 30)`
tracks local illumination (`0.5794` IoU), edging out adaptive Gaussian (`0.5676`, whose
center-peaked weights pull the local reference toward the crack itself) in less time.
Sobel (`0.3996`) and LoG (`0.2796`) fire on both intensity walls of a multi-pixel crack,
leaving hollow double-edge ridges that miss the crack interior while LoG's extra `5 × 5`
blur weakens thin 1–3 px branches (Fig. 2). Appending `5 × 5` closing bridges those double
walls (`0.3531 -> 0.4943` on Sobel 40; `0.2796 -> 0.4197` on LoG 5), confirming the
mechanism, yet direct adaptive mean remains `0.085` IoU higher and is kept for Pipeline C.
*(AI tools assisted with ablation scripting and prose editing; all numbers come from `experiments/`.)*

*Fig. 1.* Threshold comparison inside Pipeline B on unevenly lit dev image `361` (RGB input,
ground truth, Global 127, Otsu, Adaptive mean `151/30`, Adaptive Gaussian `151/30`;
`report/figures/04_segmentation_thresholds.png`).

*Fig. 2.* `110 × 110` px RGB zoom on dev image `053` showing Sobel hollow double edges,
`5 × 5` closing recovery, and LoG thin-crack attenuation vs Adaptive mean
(`report/figures/04_segmentation_edges_zoom.png`).
