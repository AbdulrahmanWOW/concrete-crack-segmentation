# Failure analysis of the final pipeline on the test split (#49, part 2)

Final pipeline: `configs/final.yaml` (3x3 mean, Gaussian 3x3 σ 0.8, adaptive mean
threshold block 151 c 30, closing + removal of objects under 32 px, ellipse 5). Test
result from the single run in #50: mean IoU 0.6307 over 134 images.

The 20 worst images are the ones in `final_test_worst20.csv` (rank 1 = image 328, IoU
0.050; rank 20 = image 144, IoU 0.510). Nothing was re-run on the test split to score or
choose anything: the images were only drawn stage by stage, and the pixels kept or lost
at each stage were counted to say *where* each image fails. The proposed fix was tested
on the development split only.

## Files

| File | Content |
| --- | --- |
| `failure_examples_test/<image>_stages.jpg` | Input, ground truth, then the image after denoise, enhance, segment and refine (`keep_intermediates`). |
| `final_test_failure_cases.csv` | One row per image: IoU, Dice, precision and recall after segment and after refine (rounded to 3 decimals), the share of found crack pixels that refine removed, the failing stage, the category and the reason. |
| `final_test_failure_categories.csv` | Count per category (`src.evaluate.failure_category_table`). |
| `hysteresis_dev_per_image.csv` | Development check of the proposed fix, per image. |

Reproduce the panels with `python -m src.failure_analysis --final`; the stage counts
come from `src.failure_analysis.stage_errors` and the dev check from
`src.failure_analysis.hysteresis_dev_check`.

## Categories

| Category | Images | Count | Mean IoU | Mean precision | Mean recall |
| --- | --- | ---: | ---: | ---: | ---: |
| Faint or thin crack missed | 328, 324, 001, 017, 037, 281, 211, 109, 581 | 9 | 0.382 | 0.854 | 0.418 |
| Dark stains or texture detected | 306, 278, 082, 425, 051, 144 | 6 | 0.406 | 0.517 | 0.629 |
| Crack wider in ground truth than detected | 293, 549, 124, 188, 230 | 5 | 0.396 | 0.861 | 0.428 |

Over the 20 images, mean precision is 0.754 and mean recall 0.484; recall is the lower
of the two on 15 of 20 images. The pipeline mostly **misses** crack pixels rather than
adding wrong ones.

## Examples

- **328 (IoU 0.050), faint hairline, fails at refine.** The crack is a few grey levels
  darker than the concrete. The threshold keeps 12 % of it in short pieces, and
  `remove_small_objects` (< 32 px) deletes 59 % of those, leaving three fragments. This
  is the only image where refine is the main cause; it is also the one test image the
  decision rule marks "no action".
- **306 (0.154), dark object.** A dark rectangle at the right edge is far below its
  151-px local mean and becomes the largest region (precision 0.21). The thin left part
  of the crack breaks into pieces.
- **549 (0.288), wide spalled area.** The annotation fills a wide spalled opening. Its
  interior is not 30 grey levels darker than the local mean, so only the rim is kept
  (recall 0.30, precision 0.91).
- **082 (0.430) and 051 (0.506), rough texture.** The crack is found (recall 0.70 and
  0.76), but dark pits and aggregate become many small regions that survive the 32 px
  filter.
- **109 (0.502), clean but faint.** Precision is 0.99; the faint middle part of the crack
  is simply below the threshold.

`final_test_failure_cases.csv` gives a reason for each of the 20 images.

## Most common failure and the stage that causes it

The most common failure is a **faint or thin crack that is missed or broken into pieces**
(9 of 20). Together with the "wider in ground truth" group, 14 of 20 images fail mainly by
missing crack pixels.

The stage is **segment** (the adaptive threshold with c = 30). Recall after segment is
almost the same as after refine: 0.497 against 0.484 on average. Refine removes more than
10 % of the crack pixels that segment found on only 3 images (328, 017, 324). A pixel is
kept only if it is 30 grey levels darker than the mean of its 151 x 151 neighbourhood. A
hairline crack, or the lighter inside of a wide opening, is not that dark.

The same strictness is what keeps texture out. Lowering c for the whole image would trade
the first group for the second, as the block and c study already showed (#24).

## Proposed fix and dev check

**Fix:** hysteresis on the adaptive threshold. The c = 30 mask is used as seeds. Every
connected region of a looser mask (c = 25, 20 or 15) that touches a seed is added, so the
faint continuation of a crack that is already found should be kept, while isolated faint
texture is not. Refine stays unchanged.

**Development split, 311 images** (`hysteresis_dev_per_image.csv`, logged with
`log_run`):

| Setting | Mean IoU | Std | Mean Dice | Gain vs final | Better / worse images | Time / image |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Final (c = 30) | 0.6208 | | | | | |
| Hysteresis c 30 → 25 | 0.6074 | 0.1355 | 0.7462 | −0.0134 (SE 0.0030) | 137 / 174 | 0.10 s |
| Hysteresis c 30 → 20 | 0.5673 | 0.1483 | 0.7117 | −0.0535 (SE 0.0058) | 78 / 233 | 0.10 s |
| Hysteresis c 30 → 15 | 0.4934 | 0.1596 | 0.6447 | −0.1274 (SE 0.0078) | 36 / 275 | 0.10 s |

The fix **does not help** on dev, and it gets worse as the low threshold drops. The
looser regions are connected to the crack, but they spread sideways into the darker
concrete beside it and into stains that touch it. This widens the mask more than it
lengthens it. The final configuration therefore stays as frozen. A fix for thin cracks
needs a cue for *shape*, not only darkness: for example, an oriented line or ridge filter
(Hessian or Frangi) used as the seed or the loose mask. This is left as future work and
was not tested.
