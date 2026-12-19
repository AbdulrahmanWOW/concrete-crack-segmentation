# 5 Results on the test set (Abdulrahman)

The 134 test images were processed once, with the frozen `configs/final.yaml` and the two
baselines, by `python -m src.pipeline --config configs/final.yaml --split test --final`;
nothing was changed after this run. Table 1 gives the result.

*Table 1.* Test split, 134 images: mean IoU ± std over images, the best and worst image
(IoU), mean Dice, and time per image without loading.

| Method | IoU | Best / worst | Dice | Time |
|---|---|---|---|---|
| Trivial: gray ≤ 127 | 0.434 ± 0.212 | 290 (0.847) / 359 (0.022) | 0.570 | 0.001 s |
| Otsu + 3×3 opening | 0.074 ± 0.164 | 250 (0.811) / 017 (0.007) | 0.109 | 0.002 s |
| **Final** | **0.631 ± 0.136** | 290 (0.887) / 328 (0.050) | **0.764** | 0.121 s |

**Accuracy.** The final pipeline reaches a mean IoU of 0.631 and Dice of 0.764. It beats
the trivial threshold on 129 of the 134 images, by 0.197 IoU on average (Fig. 1), and
half of the images score 0.64 or more; 5 score below 0.3. The test score agrees with
the development score of 0.621 within its standard error (about 0.012), so choosing every
setting on the development split did not overfit it. Otsu's threshold [5] fails as on the
development split: the gray-level histogram of a concrete photograph separates light from
dark concrete, not crack from background.

*Fig. 1.* {small} Per-image test IoU of the final pipeline against the trivial threshold. Points
above the diagonal are images the final pipeline improves (129 of 134)
(`report/figures/06_test_iou_scatter.png`).

**Examples.** Fig. 2 shows the best, the median and the worst test image. On the best
image (290) the crack is wide and dark against even concrete, and the mask follows it
almost exactly. On the median image (517) the main crack is found, but its faint
branches and the widest parts of the annotation are missed. On the worst image (328) the
crack is a hairline only a few gray levels darker than the concrete: the threshold keeps
short pieces of it and the 32-pixel filter removes most of those.

*Fig. 2.* {small} Best (290), median (517) and worst (328) test image: input, ground truth and the
final mask; green marks correct crack pixels, red false crack pixels and blue missed crack
pixels (`report/figures/06_test_examples.jpg`).

**Decision.** 133 of the 134 test images, all of which contain a crack, are marked
*inspect*. Image 328 gets *no action*: its predicted crack area is 0.026 %, below
*T* = 0.05 %. It is the only test image under *T*; the next smallest predicted area is
0.28 %.

**Robustness.** With the noise grid of Section 4, the test IoU falls from 0.631 to 0.610
(Gaussian), 0.608 (Poisson) and 0.605 (speckle) at the high level, and to 0.537 under
10 % salt-and-pepper noise, the same pattern as on the development split. The standard
deviation over the three seeds is at most 0.0012 IoU.

**Speed.** In one process on a laptop CPU the pipeline takes 0.121 s per image (denoise
0.054 s, enhance 0.054 s, segment 0.002 s, refine 0.011 s) plus 0.005 s for the
measurement, and 0.32 s with JPEG loading. The whole test set takes 43 s, far below the
10-minute limit of the specification.
