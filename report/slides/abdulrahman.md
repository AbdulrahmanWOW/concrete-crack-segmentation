# Slide: Problem and decision (Abdulrahman Alseady, about 45 seconds)

## On the slide

**Title:** Find the crack, measure it, decide whether to inspect

- **User:** a building inspection engineer with a survey of concrete photographs
- **Output per photo:** binary crack mask, crack area %, number of segments, bounding
  boxes, and a decision: *inspect* or *no action*
- **A missed crack is the expensive error;** a false alarm costs a second look
- **Metric: IoU** of predicted and true crack pixels (cracks are only 1.35 % of a
  photo, so pixel accuracy would be 98.6 % for an empty mask); Dice as second metric
- **Decision:** *inspect* if the crack area is above **0.05 %** of the photo
- **Classical only:** no machine learning; every setting chosen on 311 development
  images, the 134 test images used once

**Figure on slide:** `report/figures/06_test_examples.jpg` (top row only: test image
290, its ground truth and our mask).

## Speaker notes (timing: 0:00–0:45)

- **0:00–0:15:** We are six students in CSE281, and we built a crack detector for
  concrete photographs with classical image processing only.
- **0:15–0:35:** Our user is an inspection engineer. For every photo we return the crack
  mask, its area, the segments and their boxes, and a decision: inspect or no action.
  Missing a crack is the costly mistake, so the threshold for "inspect" is low: 0.05
  percent of the image.
- **0:35–0:45:** We score with IoU, because cracks are about one percent of a photo and
  pixel accuracy would reward an empty mask. Hazem starts with the data.

# Slide: Pipelines and the test result (Abdulrahman Alseady, about 1 minute)

## On the slide

**Title:** Three pipelines, one final choice, one test run

- **Development IoU:** threshold 0.449 → A 0.462 → B (median, adaptive threshold)
  0.579 → C (+ morphology) 0.601 → **final 0.621**
- **Final = C with a 3×3 mean** instead of the median: **+0.020 ± 0.001** IoU, better
  on **281 of 311** images; a stronger blur did not help, so it was rejected
- **Test set, run once (134 images):** **IoU 0.631**, Dice 0.764; fixed threshold
  0.434, Otsu 0.074; better than the threshold on **129 of 134** images
- **One missed crack** (image 328, a faint hairline): 133 of 134 photos marked *inspect*
- **0.12 s per image** on a laptop; the whole test set takes **43 s**
- **Noise:** at most −0.026 IoU under heavy Gaussian, Poisson and speckle noise;
  −0.094 under 10 % salt-and-pepper, where Pipeline C's median is better

**Figures on slide:** `report/figures/final_block_diagram.png` (top) and
`report/figures/06_test_iou_scatter.png` (bottom).

## Speaker notes (timing: 6:45–7:45)

- **6:45–7:05:** These stages make three pipelines. Each step adds one idea and raises
  development IoU: smoothing, then noise removal and a local threshold, then morphology.
- **7:05–7:25:** Ablations on Pipeline B showed the mean filter beats the median on our
  almost noise-free photos. Inside C it gains 0.02 IoU on 281 of 311 images, so the
  final pipeline is C with a mean filter. We froze it and only then opened the test set.
- **7:25–7:45:** On the 134 test images it reaches 0.631 IoU, close to the development
  score, so we did not overfit. It beats the fixed threshold on 129 images, misses one
  faint crack, and takes 43 seconds for the whole set. Rahma shows where it fails.

# Slide: Lessons (Abdulrahman Alseady, about 25 seconds)

## On the slide

**Title:** What we learned

- **Check the data first:** reading EXIF orientation moved the baseline from 0.26 to
  0.45 IoU before any method changed
- **Local beats global:** uneven light defeats one threshold (−0.13 IoU) and Otsu
  (−0.52); a 151-pixel local mean follows it
- **Textbook defaults can hurt thin structures:** opening (−0.13), histogram
  equalisation (0.095 IoU) and edge detectors (−0.085) all lost to simpler steps
- **Choose on development, test once:** 0.621 on development, 0.631 on test
- **Limits:** faint cracks, impulse noise, and no crack-free photos to measure false
  alarms

**Figure on slide:** none.

## Speaker notes (timing: 9:15–9:40)

- **9:15–9:40:** Three lessons. Check the data before tuning methods: one loader fix
  was worth more than any filter. Light varies across a photo, so thresholds must be
  local. And the textbook cleanups, opening and equalisation, destroy cracks one or two
  pixels wide. We chose everything on development data and ran the test once. Thank you.
