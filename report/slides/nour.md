# Slide: Segmentation & In-Pipeline Ablations (Nour Eldeen Mohamed, ~1.5 minutes)

## On the slide

**Title:** Segmentation: Local Thresholding vs Global Cutoffs and Edge Detectors

- **10 classical methods tested on 311 dev pairs** (1/4 scale), including from-scratch
  NumPy **Sobel** (`max |diff| <= 2e-4` vs OpenCV) and **Otsu** (`np.array_equal`)
- **Why global & Otsu fail:** cracks cover a median **1.16% of pixels** (0.87–4.61%,
  20-image audit) with **0.367** crack/background histogram overlap → Otsu splits concrete shadows (**45.2% area**,
  **IoU 0.064**); Global 127 reaches **0.451** with high spread (`std 0.198`)
- **In-pipeline threshold winner (fixed Pipeline B prep):** **Adaptive mean (151, C = 30)**
  reaches **IoU 0.579 / Dice 0.725** (beats Adaptive Gaussian **0.568**, 34 ms faster)
- **Sobel vs LoG ablation:** raw edges fire on both crack walls (**hollow double edges**)
  and LoG's extra `5×5` blur damps thin cracks (**Sobel 20: 0.400** vs **LoG 5: 0.280**);
  `5×5` closing bridges walls to **0.494**, still **0.085 IoU** below adaptive mean

**Figures on slide:**
- Top strip: `report/figures/04_segmentation_thresholds.png` (dev `361`: RGB, GT, Global
  0.028, Otsu 0.021, Adaptive Mean 0.677)
- Bottom-right zoom: `report/figures/04_segmentation_edges_zoom.png` (dev `053`: Sobel
  double edge 0.466 → closed 0.699 vs Adaptive Mean 0.793)

## Speaker notes (timing: 1 min 30 s)

- **0:00–0:22 — Scope & NumPy checks:** After median denoising and Gaussian smoothing in
  Pipeline B, the segmentation stage turns the grayscale image into a binary crack mask.
  We compared ten classical operators—including our own NumPy implementations of 3×3
  reflected Sobel magnitude and Otsu thresholding, both verified against OpenCV in unit
  tests—strictly on the 311 development images.
- **0:22–0:50 — Threshold ablation (Global vs Otsu vs Adaptive):** Our ground-truth audit
  showed why single-cutoff methods fail: cracks cover a median of just 1.16 percent of an image while
  uneven lighting creates a 37 percent histogram overlap with dark concrete. Inside
  Pipeline B, Otsu splits bright versus shaded concrete, marking 45 percent of the photo
  and scoring 0.064 IoU, while Global 127 stalls at 0.451. Switching to a 151-pixel local
  adaptive mean with C = 30 tracks the lighting gradient and jumps to **0.579 IoU**,
  edging out adaptive Gaussian at 0.568 in less time.
- **0:50–1:30 — Sobel vs LoG & double-edge diagnosis:** When we swap thresholding for
  edge detection inside the exact same pipeline, Sobel peaks at 0.400 IoU and LoG at
  0.280. As the zoomed crop of image 053 shows, derivatives respond to the two intensity
  walls of a crack, leaving a hollow double ridge that misses the crack interior, while
  LoG's extra 5×5 smoothing weakens thin branches. Adding a 5×5 closing reconnects those
  two walls and lifts Sobel to 0.494 IoU—proving the double-edge diagnosis—but direct
  adaptive thresholding is still 8.5 points higher, so we carry Adaptive Mean (151, 30)
  forward into Pipeline C.
