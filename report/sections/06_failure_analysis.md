# 5.1 Failure analysis (Rahma Hamdy)

We inspected the 20 worst test images of the final pipeline (IoU 0.050 to 0.510). Each
image was drawn after every stage (`keep_intermediates`; Fig. 3), and we counted where
crack pixels are lost or added. The masks after the segment stage and after refine were
compared with the ground truth. Nothing was re-scored or tuned on the test split
(`experiments/results/final_test_failure_analysis.md`).

*Table 2.* Failure categories of the 20 worst test images; precision and recall are
means over the images of the category.

| Category | Images | IoU | Precision | Recall |
|---|---:|---:|---:|---:|
| Faint or thin crack missed | 9 | 0.382 | 0.854 | 0.418 |
| Dark stains or texture marked as crack | 6 | 0.406 | 0.517 | 0.629 |
| Crack wider in the ground truth than found | 5 | 0.396 | 0.861 | 0.428 |

**Most common failure: missed crack pixels at the segment stage.** Over the 20 images,
mean precision is 0.754 and mean recall 0.484. Recall is the lower of the two on 15
images, so the pipeline mostly misses crack rather than inventing it. The loss happens
when the image is thresholded: recall is 0.497 after the segment stage and 0.484 after
refinement. A pixel is kept only if it is 30 gray levels below the mean of its 151 × 151
window. A hairline crack, or the lighter inside of a wide spalled opening, is not that
dark. Refinement is the main cause on one image only: on 328 it removes 59 % of the
crack pixels the threshold found, as short pieces under 32 pixels (Fig. 3, top). On the
development split, thin cracks were also the largest group of failures (7 of the 15
worst images of Pipelines A, B and C, #49).

**Examples (Fig. 3).** On 328 the hairline is found only in pieces, and refinement removes
most of them. On 306 a dark rectangular object is far below its local mean and becomes
the largest component (precision 0.21). On 549 the annotation fills a wide spalled area;
its interior is not dark enough, so only the rim is kept (recall 0.30).

**Proposed fix, checked on the development split only.** Hysteresis on the adaptive
threshold keeps the c = 30 mask as seeds. It adds every region of a looser mask
(c = 25, 20 or 15) that touches a seed, so the faint continuation of a found crack
should be kept and isolated faint texture should not. It lowers the development IoU from
0.6208 to 0.6074, 0.5673 and 0.4934. The looser regions spread sideways into the darker
concrete beside the crack and into stains that touch it, so the mask widens more than
it lengthens. The final pipeline therefore stays as frozen. A shape cue is needed, not a
darker or lighter cutoff, for example an oriented ridge filter as the seed (Section 7).

*Fig. 3.* Test images 328, 306 and 549: input, ground truth and the image after each
stage of the final pipeline (`report/figures/06_failure_stages.jpg`).
