# Slide: Morphology, Failure Analysis and Demo (Rahma Hamdy, ~1.5 minutes)

## On the slide

**Title:** Cleaning the Mask, Where It Fails, and the Demo

- **No opening, ever:** every opening lowers IoU (best: 3-px line 0.454 vs 0.464 before;
  rectangle 7: **0.050**). Cracks are 1–2 px wide, so opening erases them
- **Closing (ellipse 5) + removing objects < 32 px:** **+0.021 IoU**, better on
  **266/311** dev images; NumPy erosion, dilation and hole filling are `np.array_equal` to
  OpenCV and SciPy
- **Decision:** *inspect* if crack area > **0.05 %**; 133/134 test images inspected
- **Most common failure (20 worst test images):** faint or thin cracks missed **at the
  threshold** (recall 0.50 after segment, 0.48 after refine); hysteresis fix tested on dev
  **lowers** IoU (−0.013 to −0.127), so the config stays frozen
- **Demo:** `python -m app.app`; **0.34 s per photo** (0.22 s of it is JPEG loading)

**Figures on slide:**
- Top: `report/figures/06_failure_stages.jpg`, the 328 row only (hairline lost in pieces)
- Bottom: `report/figures/07_demo_examples.jpg` (unseen photos, 328 and 530)

## Speaker notes (timing: 1 min 30 s)

- **0:00–0:30 — Morphology:** After the threshold, the mask has broken cracks and
  speckle. Opening is the textbook cleanup, but every opening we tried lowered IoU,
  because our cracks are only one or two pixels wide. So we close with a 5-pixel ellipse
  to join the pieces and remove objects under 32 pixels. That adds 0.021 IoU and helps
  266 of 311 images. Our NumPy erosion, dilation and hole filling match OpenCV and SciPy
  exactly. An image is marked "inspect" if more than 0.05 percent of it is crack.
- **0:30–1:00 — Failures:** In the 20 worst test images, the pipeline mostly misses
  crack pixels, and it loses them at the threshold: faint hairlines, or the lighter inside
  of wide openings, are not dark enough. On image 328 the small pieces are then removed.
  We tried a hysteresis threshold on the development set, and it made things worse, so
  the frozen pipeline stays.
- **1:00–1:30 — Demo:** The demo runs on any photo. It shows every stage, the mask, the
  boxes, the decision and the time, about a third of a second per photo. On unseen photos
  the crack is found, but dark joints and gravel are marked too: the pipeline expects
  close-ups of plain concrete.
