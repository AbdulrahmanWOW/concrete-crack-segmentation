# Issue #49 — development per-image comparison

Analysis of Pipelines A, B and C on the 311 development images. The comparison and worst-image tables use the committed per-image CSVs. The stage inspection and the order ablation reran the pipelines on dev only.

| Pipeline | Images | Mean IoU | Std IoU | Mean Dice | Time / image (s) |
|---|---:|---:|---:|---:|---:|
| A | 311 | 0.4617 | 0.1929 | 0.6034 | 0.0440 |
| B | 311 | 0.5794 | 0.1271 | 0.7248 | 0.1430 |
| C | 311 | 0.6006 | 0.1412 | 0.7393 | 0.1580 |

## Pipeline B vs Pipeline C

- C wins on 266 images; B wins on 45; ties: 0.
- Largest C regression: image 030; B IoU 0.199613, C IoU 0.032792, delta C−B -0.166821.
- The comparison uses matching image IDs from all three committed per-image CSVs (311 each).

## Five lowest-IoU development images per pipeline

| Pipeline | Rank | Image | IoU | Dice | Predicted area (%) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| A | 1 | 357 | 0.014417 | 0.028424 | 66.931479 | 0.047746 |
| A | 2 | 112 | 0.015840 | 0.031186 | 65.992431 | 0.046397 |
| A | 3 | 123 | 0.016042 | 0.031578 | 66.950245 | 0.046432 |
| A | 4 | 364 | 0.016188 | 0.031860 | 62.115247 | 0.047247 |
| A | 5 | 130 | 0.016616 | 0.032690 | 62.134144 | 0.047689 |
| B | 1 | 236 | 0.176777 | 0.300443 | 1.758944 | 0.142619 |
| B | 2 | 030 | 0.199613 | 0.332796 | 0.092908 | 0.143980 |
| B | 3 | 032 | 0.201623 | 0.335585 | 0.207861 | 0.151756 |
| B | 4 | 143 | 0.225638 | 0.368197 | 2.347227 | 0.141866 |
| B | 5 | 377 | 0.232634 | 0.377458 | 2.350246 | 0.144169 |
| C | 1 | 030 | 0.032792 | 0.063502 | 0.013910 | 0.163843 |
| C | 2 | 031 | 0.094199 | 0.172178 | 0.062332 | 0.170232 |
| C | 3 | 032 | 0.125622 | 0.223204 | 0.170068 | 0.169782 |
| C | 4 | 011 | 0.154217 | 0.267223 | 0.077694 | 0.106584 |
| C | 5 | 297 | 0.166892 | 0.286046 | 0.114940 | 0.097728 |

## Stage-level failure inspection

The five worst development images of each pipeline were rerun with `keep_intermediates=True` (`python -m src.morphology_ablation --save-failure-examples`). Each panel was then inspected to find the first stage where the result goes wrong. The panels are in `failure_examples_dev/` (input, ground truth, then every stage). Every row, with its stage and reason, is in `morphology_failure_cases_dev.csv`, and the counts are in `morphology_failure_categories_dev.csv` (from `failure_category_table`).

| Pipeline | Failure category | Stage | Images |
|---|---|---|---|
| A | Uneven illumination: the background falls below 127 | segment (global 127) | 357, 112, 123, 364, 130 |
| B | Thin crack fragmented | segment (adaptive mean) | 030, 032 |
| B | Dark non-crack regions (shadow, stains, holes) labelled | segment (adaptive mean) | 143, 377 |
| B | Spalling labelled as crack in the ground truth | ground truth | 236 |
| C | Thin crack fragmented, then the fragments removed | refine (remove_small_objects < 32 px) | 030, 031, 032, 011, 297 |

**Most common failure: thin, low-contrast cracks (7 of 15).** The adaptive threshold returns them as short dashes. B keeps the dashes and still scores some overlap. In C, the 5 px elliptical closing cannot bridge the gaps, so `remove_small_objects` deletes most of the pieces. This is why C marks less crack than B on exactly these images (030: 0.093 % → 0.014 %), and why 030 is C's largest loss against B. A's five failures all come from one global threshold under uneven light: a flash hotspot or a brightness gradient leaves most of the background below 127.

**Proposed fixes (not yet measured; to be checked on dev before #50):**
- For C, keep fragments that line up with the crack instead of filtering by area alone. For example, use a closing with a short line element along the crack, or filter components by elongation rather than size.
- For thin cracks in B and C, try a smaller adaptive `block_size` or a lower `C` on low-contrast images.
- For A's failure, the adaptive threshold of B and C already fixes it.

## Morphology order ablation

All three settings start from `configs/pipeline_c.yaml` and change only the order of the refine operations. The structuring element (ellipse 5) and the small-object removal (32 px) are fixed. They were run on all 311 development images at 1/4 scale, and each setting is logged with `log_run` (`stage = morphology_order_ablation`). Per-image results are in `morphology_order_<setting>_dev.csv`, and the summary is in `morphology_order_ablation_dev_summary.csv`.

| Setting | Mean IoU | Std | Mean Dice | Time / image (s) |
|---|---:|---:|---:|---:|
| opening → closing → removal | 0.4710 | 0.1916 | 0.6141 | 0.181 |
| closing → opening → removal | 0.4747 | 0.1900 | 0.6180 | 0.174 |
| **closing → removal (current C)** | **0.6006** | 0.1412 | **0.7393** | 0.186 |

**Closing only is clearly best; any opening costs about 0.13 IoU, whichever order it comes in.** Against the current Pipeline C, opening → closing is worse on 278 of 311 images and closing → opening on 289. Closing only reproduces Pipeline C (per-image IoU equal up to floating-point rounding, largest difference 1e-16), which confirms the ablation runs the same pipeline. This agrees with the structuring-element study (#23): an opening removes thin crack pixels faster than texture. Times were measured on a 2-core laptop with two chunks in parallel.

## Files

- `morphology_b_vs_c_dev_comparison.csv`: per-image A/B/C IoU and C−B delta.
- `morphology_worst5_dev.csv`: the five worst images for each pipeline.
- `morphology_failure_cases_dev.csv`: those 15 images with failure stage, category and reason.
- `morphology_failure_categories_dev.csv`: category counts per pipeline (`failure_category_table`).
- `morphology_order_*_dev.csv`, `morphology_order_ablation_dev_summary.csv`: the order ablation.
- `failure_examples_dev/pipeline_*/<image>_stages.jpg`: stage panels (2400 px wide; `--save-failure-examples` regenerates the full-size PNGs).

All source rows are from the development split. No test-split data was read.
