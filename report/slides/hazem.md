# Slide: Data and baselines (Hazem, about 1.5 minutes)

## On the slide

**Title:** Data, working scale and baselines

- **445 image/mask pairs**, split once: 311 development / 134 test (seed 42); the test
  split is used once
- **EXIF fix:** 109 of the 311 dev photos were stored rotated → the masks did not line up
- **Working scale 1/4:** 16× fewer pixels; the crack shape keeps IoU 0.87 (1/8: 0.75)
- **Baselines on dev:** threshold 127 → **IoU 0.449**; Otsu + 3×3 opening → **IoU 0.063**

**Figure:** `report/figures/04_resolution_gray_levels.jpg` (crop to the top row: source,
truth, 1/1, 1/2, 1/4).

## Speaker notes (timing)

- **0:00–0:20** — The dataset is Özgenel's concrete crack set. 445 pairs are usable;
  we split them once, and every number until the final run comes from the 311
  development images.
- **0:20–0:45** — The first surprise: our baselines looked bad because a third of the
  photos are stored sideways and rely on EXIF to rotate. Without it, their masks were
  stretched onto the wrong orientation. Fixing the loader moved the trivial baseline
  from 0.26 to 0.45.
- **0:45–1:05** — We work at a quarter of the resolution. Shrinking the ground truth
  itself shows the cost: at 1/4 the crack shape keeps 0.87 IoU, at 1/8 thin cracks
  break apart. A quarter is the smallest scale that keeps the cracks, and it makes
  every filter 16 times cheaper.
- **1:05–1:30** — The two baselines set the bar. A fixed threshold already reaches
  0.45; Otsu scores 0.06, because the crack is so small that its split lands in the
  background texture and marks 44 % of each image. Everything after this is measured
  against 0.45.
