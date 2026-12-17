# Issue #49 — development per-image comparison

Post-hoc analysis of the already committed 311-image development per-image CSVs for Pipelines A, B and C. No new pipeline run was performed for this report.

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

The per-image CSVs do not contain intermediate predictions, so no stage cause or visual category is claimed from the metric table alone. The new development-only exporter uses `keep_intermediates=True` and writes the input, ground truth, and output after each configured stage for the five worst images in A, B and C. Generate those panels with `python -m src.morphology_ablation --save-failure-examples` after the dataset has been installed. Inspect the panels before assigning a failure category; then annotate the resulting 15 rows in a failure CSV and summarize them with `failure_category_table`.

The committed scores identify image 030 as C's worst image (IoU 0.0328), followed by 031 (0.0942) and 032 (0.1256). The reviewer noted that their predicted crack areas are much smaller in C than B, which is consistent with possible over-removal during refinement, but the intermediate panels are needed to confirm the exact stage and reason. For A, the five worst images have predicted crack areas around 62–67%, consistent with a likely global-threshold over-segmentation failure; verify against their stage panels before categorizing.

## Morphology order ablation

A development-only runner has been added. It starts from `configs/pipeline_c.yaml` and holds the structuring element (ellipse 5) and small-object threshold (32 px) fixed while comparing opening → closing → removal, closing → opening → removal, and closing → removal. Run `python -m src.morphology_ablation --run-ablations` to create the per-image CSVs, the summary table, and one `log_run` record per setting (author `Rahma22-AI`). The numeric table is intentionally not populated until these runs are executed against the local dataset; no scores are fabricated.

## Files

- `morphology_b_vs_c_dev_comparison.csv`: per-image A/B/C IoU and C−B delta.
- `morphology_worst5_dev.csv`: the five worst images for each pipeline.

All source rows are from the development split. No test-split data was read.
