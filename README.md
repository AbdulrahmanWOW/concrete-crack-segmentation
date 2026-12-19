# Concrete Crack Segmentation with Classical Image Processing

![CI](https://github.com/AbdulrahmanWOW/concrete-crack-segmentation/actions/workflows/ci.yml/badge.svg)

CSE281 Digital Image Processing — course project, Alamein International University.

A classical (no machine learning) image-processing pipeline that finds cracks in photos of
concrete surfaces, outputs a crack mask, measures the cracked area and decides whether the
surface needs inspection.

**Live demo:** [huggingface.co/spaces/HazemOraby/concrete-crack-segmentation](https://huggingface.co/spaces/HazemOraby/concrete-crack-segmentation).
It runs this repository's `src/run_pipeline.py` and `configs/final.yaml` from tag `v1.0`
inside the browser (Pyodide), so a photo never leaves the visitor's device. The first load
takes about 30 s. The local demo is `python -m app.app`.

**Demo video:** [crackscan_demo.mp4](https://huggingface.co/spaces/HazemOraby/concrete-crack-segmentation/blob/main/crackscan_demo.mp4),
a recorded run of the demo.

## Problem statement

**User:** a building inspection engineer who photographs concrete walls, columns and slabs
during a routine survey and has to decide which surfaces need a closer look.

**Output:** for each photo, a binary crack mask, the cracked area as a percentage of the
image, the number of crack segments, and a decision: *inspect* or *no action*.

**Cost of errors:** a missed crack (false negative) can leave structural damage unreported
and is the more expensive error. A false alarm (false positive, e.g. a stain, joint or
shadow marked as crack) costs an engineer's time to re-check the photo.

**Primary metric:** Intersection over Union (IoU) between the predicted and the
ground-truth crack mask, `IoU = |A ∩ B| / |A ∪ B|`. It penalises both missed crack pixels
and false-alarm pixels, and unlike pixel accuracy it is not inflated by the large
background area. Because cracks are only a few pixels wide, IoU is harsh on one-pixel
misalignment, so Dice/F1 is reported as a secondary metric.

**Decision rule:** *inspect* if the predicted crack area is above **T = 0.05 %** of the
image (about 380 pixels at the working scale, e.g. a 2-pixel-wide crack a quarter of the
image long), otherwise *no action*. A missed crack is the more expensive error, so T is
set from Pipeline C's predicted areas on the development set, where every image contains
a crack: at T = 0.05 % one of the 311 images gets *no action* (image 030, which Pipeline C
barely finds, IoU 0.03), while the first choice of 0.5 % would miss 23. The smallest
annotated crack covers 0.39 % of its image, but the pipeline under-segments the hardest
images, so T must sit well below that. Going lower than 0.05 % approaches the 32-pixel
speckle filter of Pipeline C, so a few leftover specks would trigger an inspection. T is
stored in `configs/default.yaml` and `configs/final.yaml`. With the final pipeline no
development image falls below T (smallest predicted area 0.087 %), and on the test split
one of 134 cracked images does (image 328, 0.026 %). The dataset was built for segmentation and every image
contains a crack, so the false-alarm rate on crack-free surfaces cannot be measured here;
this is a stated limitation.

## Input and output

| | Description |
|---|---|
| Input | RGB JPEG photo, 8-bit per channel; mostly 4032 × 3024 px |
| Working format | Grayscale `uint8` 0–255 at 1/4 scale, with aspect ratio preserved |
| Ground truth | Binary crack mask, `uint8` 0/1 after binarisation |
| Output | Binary mask `uint8` 0/1, crack area %, segment count, decision |

## Dataset

Çağlar Fırat Özgenel, *Concrete Crack Segmentation Dataset*, Mendeley Data, 2019.
DOI: [10.17632/jwsn7tfbrp.1](https://doi.org/10.17632/jwsn7tfbrp.1). Licence: CC BY 4.0
(verified on the Mendeley record). The record describes 458 images with alpha
maps, taken in buildings at Middle East Technical University. The downloaded
archive in this checkout yielded 445 usable pairs; see `data/README.md` and
`data/pairing_report.csv` for the source-archive discrepancy.

The raw data is not stored in this repository. See [`data/README.md`](data/README.md) to
download it. The development / test split is fixed in `data/splits/` (70 / 30, seed 42);
the test set is used once, for the final evaluation.

## Results

### Test set (final evaluation, run once)

The test split (134 images) was used once, after `configs/final.yaml` was frozen on the
development split (#44). Nothing was changed after this run. One command reproduces the
final pipeline's test metrics:

```bash
python -m src.pipeline --config configs/final.yaml --split test --final
```

| Method | Mean IoU | Std | Best image | Worst image | Mean Dice | Time / image |
|---|---|---|---|---|---|---|
| Trivial baseline (threshold 127) | 0.4340 | 0.2120 | 290 (0.8467) | 359 (0.0218) | 0.5700 | 0.001 s |
| Simple baseline (Otsu + 3×3 opening) | 0.0740 | 0.1642 | 250 (0.8106) | 017 (0.0074) | 0.1094 | 0.003 s |
| **Final pipeline** | **0.6307** | **0.1362** | 290 (0.8869) | 328 (0.0505) | **0.7636** | 0.121 s |

- **The final pipeline beats the trivial baseline on 129 of the 134 test images**
  (mean gain +0.197 IoU); half the images score 0.64 or more, and 5 score below 0.3.
- **Test agrees with development** (0.6307 vs 0.6208 IoU, standard error about 0.012 on
  134 images), so choosing every setting on the development split did not overfit it.
- **One missed crack:** image 328 gets *no action*. Its predicted crack area is 0.026 %,
  below T = 0.05 %, and its IoU is 0.05. It is the only test image under T (the next
  smallest area is 0.28 %). The 20 worst images go to the failure analysis (#49):
  [`experiments/results/final_test_worst20.csv`](experiments/results/final_test_worst20.csv).
- **Failure analysis of the 20 worst test images**
  ([`final_test_failure_analysis.md`](experiments/results/final_test_failure_analysis.md)):
  - Categories: faint or thin crack missed 9, dark stains or texture detected 6, crack
    wider in the ground truth than detected 5.
  - The pipeline mostly misses crack pixels (mean recall 0.48, precision 0.75), and the
    loss happens at the **segment** stage. A crack pixel must be 30 grey levels below its
    local mean.
  - The proposed fix, hysteresis from c 30 down to c 25, 20 or 15, lowers dev IoU by
    0.013 to 0.127, so the final configuration stays as frozen.
- **Speed (CPU, one process):** 0.121 s per image for the pipeline (denoise 0.054,
  enhance 0.054, segment 0.002, refine 0.011 s) plus 0.005 s for the measurement; with
  JPEG loading 0.32 s. **The whole test set takes 43 s**, far below the 10-minute limit.
- **Output for every test image** in
  [`final_test_per_image.csv`](experiments/results/pipelines/final_test_per_image.csv):
  IoU, Dice, crack count, crack area %, bounding boxes (`[x, y, width, height]` at the
  1/4 working scale) and the decision from `src.morphology.measure`, and the time of
  each stage. Summaries: `final_test_summary.csv` and
  `experiments/results/test_summary.csv`.

Noise robustness on the test set, with the same grid as on development
(`python -m src.robustness --configs configs/final.yaml --split test --final`). Mean IoU
± std over 3 seeds:

| Noise | Low | Medium | High |
|---|---|---|---|
| none | 0.6307 | | |
| Gaussian (σ 5 / 15 / 25) | 0.6300 ± 0.0002 | 0.6232 ± 0.0001 | 0.6103 ± 0.0004 |
| Poisson | 0.6297 ± 0.0002 | 0.6219 ± 0.0003 | 0.6083 ± 0.0005 |
| Speckle | 0.6298 ± 0.0000 | 0.6213 ± 0.0001 | 0.6047 ± 0.0003 |
| Salt-and-pepper (1 / 5 / 10 %) | 0.6246 ± 0.0005 | 0.5939 ± 0.0004 | 0.5369 ± 0.0012 |

The pattern is the one seen on development: at most −0.026 IoU under heavy Gaussian,
Poisson and speckle noise, and −0.094 under 10 % salt-and-pepper, the known weak point
of the mean filter (see Noise robustness below).

### Development set

All numbers are reproducible from `experiments/log.csv`.

| Pipeline | Mean IoU | Std | Mean Dice | Time / image |
|---|---|---|---|---|
| Trivial baseline (threshold 127) | 0.4493 | 0.1852 | 0.5933 | 0.0003 s |
| Simple baseline (Otsu + 3×3 opening) | 0.0632 | 0.1354 | 0.0986 | 0.0012 s |
| Pipeline A: Gaussian 3×3 → global 127 | 0.4617 | 0.1929 | 0.6034 | 0.044 s |
| Pipeline B: median 3×3 → Gaussian 3×3 → adaptive mean (151, C = 30) | 0.5794 | 0.1271 | 0.7248 | 0.143 s |
| Pipeline C: B → closing (ellipse 5) → remove objects < 32 px | 0.6006 | 0.1412 | 0.7393 | 0.158 s |
| **Final** (`configs/final.yaml`): C with a 3×3 mean instead of the median | **0.6208** | 0.1332 | **0.7568** | 0.107 s |

Baselines use 311 development pairs at 1/4 scale, with the image and its mask loaded at
the same scale and never resized to fit each other. Trivial threshold IoU ranges from
0.0141 to 0.8498; Otsu plus opening ranges from 0.0067 to 0.8278. Time / image is the
thresholding step only, without loading. Per-image predicted crack area before and
after opening is reported in `experiments/results/baseline_per_image.csv` to show
whether errors come from thresholding or the morphology step.

These numbers replace the first run (trivial 0.2629, Otsu 0.0400; both kept in
`experiments/log.csv`). 109 of the 311 development photos are stored rotated and rely
on their EXIF orientation tag; the first run ignored it and stretched those masks onto
the rotated image, so their ground truth was misaligned. With the EXIF-correct loader all 445 pairs
have matching image and mask shapes. The Otsu areas below did not change, because a
rotation does not change the histogram.

Otsu marks an average 43.8% of pixels as crack before opening and 38.7%
afterward; 116 of 311 images exceed 50% before opening. This points to the
threshold classifying large background regions as crack. Opening reduces the
area but does not resolve the threshold error.

### Pipelines A, B and C (development split only)

Each pipeline is a list of stages in `configs/pipeline_<x>.yaml`, run by `src/pipeline.py`
from the stage entry points `enhance`, `denoise`, `segment` and (Pipeline C) `refine`;
every parameter and the reason for it is in the config. Block diagrams with the data type
and range between stages are in `report/figures/`. Time / image above is the pipeline
alone; with JPEG loading it is about 0.2 s (A) and 0.3 s (B, C), so the 134-image test
set takes well under a minute.

The stage studies tuned one stage at a time, but chained stages interact, so
`python -m src.pipeline_study` scored 100 whole pipelines on all 311 development pairs
(results in `experiments/results/pipelines/study_summary.csv`, every run in
`experiments/log.csv`). Each chosen setting lies inside its grid:

- **A:** Gaussian σ 0.8 beat 0.5 and 1.2, and threshold 127 beat 117 and 137. Smoothing
  adds 0.012 IoU over the threshold-only baseline (0.4493). The gain is small and not
  uniform: image by image, A beats the trivial baseline on 209 of 311 development images
  and loses on 102 (by up to 0.18 IoU). It beats Otsu + opening on 295 of 311.
- **B:** the 3×3 median and the Gaussian both help (0.5466 without the Gaussian at the
  same threshold). The adaptive mean threshold peaks at block 151 (101: 0.5768, 201:
  0.5782) and C = 30 (25: 0.5526, 40: 0.5628). A block much larger than the
  segmentation study's best (31) works because the median and Gaussian already remove
  the fine texture; the 151 px window (a fifth of the image height) still follows the
  uneven illumination. B raises the worst image from 0.014 to 0.177 IoU and cuts the
  spread from 0.19 to 0.13.
- **C:** B, then `refine` (#23). Every opening lowered IoU in the structuring-element
  study, so C uses closing to reconnect broken crack pieces and small-object removal for
  the adaptive-threshold speckle. Removing objects under 32 px adds 0.019 IoU; 32 px is the
  largest size that leaves no cracked development image empty (64 px empties one, 256 px
  six or seven). Closing with an ellipse of 5 adds another 0.002; size 7 adds only 0.0006
  more, far below the standard error (about 0.008), so the smaller element is kept. Hole
  filling adds 0.004 IoU but 3.4 s per image, because thin cracks rarely enclose
  background, so it is not used. C has the best mean IoU and Dice. Its trade-off: one
  image (030) that B finds weakly shrinks below T after the speckle removal, so C gives
  *no action* for 1 of 311 cracked images and B for none.

### Pipeline-B enhancement ablation and stage diagnostics (development split only)

Issue #46 changes **only** Pipeline B's enhancement stage; its median 3x3 denoiser and
adaptive-mean segmentation (`block_size=151`, `C=30`) remain fixed. Each setting was run
on all 311 frozen development pairs at 1/4 scale, logged with `stage =
enhancement_ablation_pipeline`, and saved per image in
[`experiments/results/enhancement_ablation/`](experiments/results/enhancement_ablation/).

| Enhancement setting | Mean IoU | Std | Mean Dice | Time / image |
|---|---:|---:|---:|---:|
| None | 0.5466 | 0.1189 | 0.6988 | 0.055 s |
| Gaussian 3x3, sigma=0.8 (reference) | **0.5794** | 0.1271 | **0.7248** | 0.084 s |
| Histogram equalization | 0.0954 | 0.0663 | 0.1683 | 0.056 s |
| Contrast stretch (2nd-98th percentile) | 0.1417 | 0.0930 | 0.2376 | 0.066 s |
| Gamma 0.7 | 0.5617 | 0.1134 | 0.7121 | 0.072 s |

**Decision: retain Gaussian 3x3, sigma=0.8 in Pipeline B.** It improves mean IoU by
0.0328 over no enhancement, and is better on 290 of the 311 development images. Gamma
0.7 lifts shadow detail and helps the selected unevenly lit image 142 (0.5332 vs 0.5231
for Gaussian), but loses 0.0177 mean IoU across the split; it is therefore not a default step.
Histogram equalization and contrast stretching expand low-contrast tones, but here they
make the adaptive threshold label much more background texture as crack (mean predicted
area 13.84% and 9.46%, versus 1.16% for Gaussian), so both strongly hurt IoU.

The stage figures
[`pipeline_stages_430.png`](report/figures/pipeline_stages_430.png),
[`pipeline_stages_274.png`](report/figures/pipeline_stages_274.png), and
[`pipeline_stages_142.png`](report/figures/pipeline_stages_142.png) show every retained
stage of Pipelines A, B, and C for a notebook-01 typical, low-contrast, and unevenly lit
development image, respectively, plus histograms before and after enhancement. Pipeline
A's fixed global threshold nearly loses the crack in the unevenly lit case because one
cutoff cannot follow its broad brightness variation. Pipeline B's median-plus-Gaussian
stages leave the histogram nearly unchanged, which is desirable for suppressing fine
texture but does not correct broad illumination gradients. Its local threshold recovers
the visible crack better, but can still turn texture into disconnected foreground specks.
Pipeline C removes many of those small fragments and reconnects gaps, at the cost that a
tiny isolated crack fragment can be removed along with the speckle.

### Final pipeline and ablations (development split only)

**Final pipeline (`configs/final.yaml`, frozen for the test run in #50):** 3×3 mean →
Gaussian 3×3 (σ 0.8) → adaptive mean threshold (block 151, C = 30) → closing (ellipse 5)
→ remove objects under 32 px, at 1/4 scale; *inspect* if the crack area is above 0.05 %.
It is Pipeline C with one change. The file holds every method and parameter and a
one-line reason for each stage.

The ablations below were run on Pipeline B, so `python -m src.final_selection` tried
their two best changes inside C, one at a time and together. The rule was fixed before
the runs: adopt a change only if its mean paired IoU gain over C is more than 2 standard
errors, and it does not make the pipeline collapse under noise.

| Change to Pipeline C | Mean IoU | Δ IoU (± SE) | Better / worse images | Time / image |
|---|---|---|---|---|
| none (Pipeline C) | 0.6006 | — | — | 0.26 s |
| **3×3 mean instead of the median** | **0.6208** | **+0.0202 ± 0.0014** | **281 / 30** | 0.26 s |
| Gaussian 7×7, σ 1.6 instead of 3×3 | 0.5992 | −0.0014 ± 0.0023 | 183 / 128 | 0.67 s |
| both | 0.6054 | +0.0048 ± 0.0023 | 197 / 114 | 0.66 s |

The mean filter passes easily (14 standard errors, worst single image −0.028). The
stronger blur, the spatial equivalent of the best frequency cutoff in #47, helped B but
not C, most likely because C's closing already joins the crack pieces that the extra
blur joined in B; it also loses up to 0.24 IoU on single images. The mean filter also
lifts C's worst image (030) from 0.033 to 0.158 IoU, so no cracked development image
falls below the inspection threshold any more (smallest area 0.087 %, against
T = 0.05 %). Its cost is heavy impulse noise, where the median is better (see Noise
robustness).

**Ablations.** Each changes one factor of Pipeline B or C on all 311 development images.
The table gives the reference and the best or most telling alternatives; all 35 settings,
with Dice, time per image and the paired comparison, are in
[`experiments/results/ablations.csv`](experiments/results/ablations.csv)
(`python -m src.ablations`, which also checks that each study's reference equals the
committed Pipeline B or C results image by image).

| Question (issue) | Reference (IoU) | Alternatives: IoU (Δ, better / worse images) | Answer |
|---|---|---|---|
| Enhancement before the threshold? (#46, B) | Gaussian 3×3 (0.5794) | none 0.5466 (−0.033, 21 / 290); gamma 0.7 0.5617; equalization 0.0954; contrast stretch 0.1417 | Keep the Gaussian. Equalization and stretching amplify surface texture into false cracks. |
| Spatial or frequency smoothing? (#47, B) | spatial Gaussian σ 0.8 (0.5794) | Gaussian LPF at the matching D0 0.199: 0.5834 (+0.004, 267 / 44) at 5× the time; D0 0.099: 0.5928; D0 0.398: 0.5607; ideal D0 0.099: 0.5640; Butterworth D0 0.099: 0.5829 | The same smoothing gives the same result in either domain; the cutoff matters, not the domain. The ideal filter's ringing costs 0.029 against the Gaussian at the same D0. |
| Which denoising filter? (#47, B) | median 3×3 (0.5794) | mean 3×3 0.5987 (+0.019, 283 / 28); alpha-trimmed 0.5923; none 0.5682 | The mean is best on these nearly noise-free photos (σ̂ ≈ 1.2 gray levels). Under added salt-and-pepper noise the median wins (#47). |
| Global, Otsu or adaptive threshold? (#48, B) | adaptive mean 151 / 30 (0.5794) | adaptive Gaussian 151 / 30 0.5676; global 127 0.4508 (−0.129); Otsu 0.0640 (−0.515) | Adaptive. Uneven lighting defeats one global threshold, and Otsu splits light from dark background, not crack from background. |
| Edges instead of intensity? (#48, B) | adaptive mean (0.5794) | Sobel 40 + closing 0.4943 (−0.085); Sobel 20 0.3996; LoG 5 + closing 0.4197 | Intensity. Edge detectors mark the two crack walls and leave the inside empty. |
| Morphological refinement? (#49, C) | closing + removal < 32 px (0.6006) | none (Pipeline B) 0.5794 (−0.021, 45 / 266) | Keep it: removal clears the threshold speckle, closing joins crack pieces. |
| Order of opening and closing? (#49, C) | closing only (0.6006) | opening → closing 0.4710 (−0.130); closing → opening 0.4747 (−0.126) | No opening, in either order: it erases cracks one or two pixels wide. |
| Best B changes inside C? (#44, C) | Pipeline C (0.6006) | mean 3×3 0.6208 (+0.020, 281 / 30); Gaussian 7×7 0.5992; both 0.6054 | Adopt the mean filter (final pipeline). |

Times compare settings within one ablation (same run, same machine), not across rows.

### Tuning coverage (spec 3.5, development split only)

Every factor the specification asks to tune was varied one at a time from a fixed
reference, on all 311 development pairs; each run is a row in `experiments/log.csv`
(column `stage`):

| Factor | Values tried | `stage` in the log | Result file |
|---|---|---|---|
| Smoothing kernel size (mean, Gaussian, median) | 3, 5, 7 | `enhancement_kernel_study` | `experiments/results/enhancement_kernel_study_dev.csv` |
| Cutoff frequency D0 (ideal, Butterworth, Gaussian) | 0.066, 0.133, 0.265 cycles/px | `frequency_ablation` | `experiments/restoration_frequency/frequency_cutoff_ablation.csv` |
| Cutoff frequency D0 inside Pipeline B (Gaussian; ideal and Butterworth at the best) | 0.099, 0.199, 0.398 cycles/px | `frequency_ablation_pipeline` | `experiments/results/restoration_frequency_ablation/spatial_vs_frequency_summary.csv` |
| Threshold method (inside Pipeline B) | global 127, Otsu, adaptive mean, adaptive Gaussian | `segmentation_ablation` | `experiments/results/segmentation_ablation/summary.csv` |
| Structuring-element size | 3, 5, 7 | `morphology_study` | `experiments/results/morphology_study_dev.csv` |
| Structuring-element shape | rect, ellipse, cross, line (0°, 45°, 90°, 135°) | `morphology_study` | `experiments/results/morphology_study_dev.csv` |
| Whole-pipeline settings (A, B, C) | 100 candidates | `pipeline_study` | `experiments/results/pipelines/study_summary.csv` |

### Noise robustness (spec 3.5, development split only)

`python -m src.robustness` adds controlled noise to every development image with
`src.data.degrade` (4 noise types × 3 levels × seeds 0, 1, 2; Gaussian, speckle and
Poisson have noise std 5 / 15 / 25 gray levels at mid-gray, salt-and-pepper 1 / 5 / 10 %
of pixels) and runs Pipelines B and C and the final pipeline. Each image gets its own
noise stream, mixed from the seed and the image name, so all three pipelines see exactly
the same noisy images. Mean IoU ± std over the 3 seeds:

| Noise | Level | Pipeline B | Pipeline C | Final |
|---|---|---|---|---|
| none | — | 0.5794 | 0.6006 | **0.6208** |
| Gaussian | low / medium / high | 0.5801 / 0.5717 / 0.5335 (± ≤ 0.0005) | 0.6012 / 0.5981 / 0.5833 (± ≤ 0.0003) | **0.6201 / 0.6135 / 0.5997** (± ≤ 0.0003) |
| Poisson | low / medium / high | 0.5804 / 0.5701 / 0.5094 (± ≤ 0.0002) | 0.6017 / 0.5994 / 0.5811 (± ≤ 0.0003) | **0.6199 / 0.6123 / 0.5974** (± ≤ 0.0003) |
| Salt-and-pepper | low / medium / high | 0.5792 / 0.5776 / 0.5724 (± ≤ 0.0001) | 0.6005 / **0.5995 / 0.5978** (± ≤ 0.0002) | **0.6148** / 0.5823 / **0.5220** (± ≤ 0.0008) |
| Speckle | low / medium / high | 0.5805 / 0.5656 / **0.4394** (± ≤ 0.0005) | 0.6022 / 0.6013 / 0.5752 (± ≤ 0.0005) | **0.6198 / 0.6111 / 0.5936** (± ≤ 0.0003) |

- **The final pipeline is the most accurate in 10 of the 12 noise conditions** and loses
  at most 0.027 IoU at the high level of Gaussian, Poisson and speckle noise.
- **Its weak point is impulse noise.** At 5 % and 10 % salt-and-pepper, Pipeline C
  (median) beats the final pipeline (mean): 0.5978 vs 0.5220 at 10 %. A mean spreads each
  0 or 255 pixel over its 3×3 neighbourhood instead of rejecting it, and the adaptive
  threshold turns the dark smears into crack: on 30 development images at 10 %, the
  false-crack area rises from 0.13 % to 0.40 % of the pixels while the missed crack area
  barely changes (0.32 → 0.34 %). The small-object removal limits the damage: the same
  mean filter in Pipeline B, without the removal, falls to 0.26 IoU at 10 % (#47). The
  photos themselves are almost noise-free (flat-patch noise σ̂ median 1.16 gray levels,
  notebook 01), so the mean filter was kept (Final pipeline above); for input with impulse
  noise, `configs/pipeline_c.yaml` is the better choice.
- **Low noise does not hurt:** B's median and Gaussian remove noise of std 5, and B and
  C stay within 0.002 of their clean score (slightly above it, within noise).
- **For B and C, salt-and-pepper barely matters** (at most −0.007 for B, −0.003 for C at
  10 %): the 3×3 median in the first stage removes isolated impulses before the threshold.
- **Heavy speckle and Poisson noise hurt B much more than C:** at the high level B loses
  0.140 (speckle) and 0.070 (Poisson) IoU, C 0.025 and 0.020. On 30 development images
  under heavy speckle, B's mask breaks into about 1,330 objects per image (111 when
  clean) and its false-positive area rises from 0.17 % to 0.84 % of the pixels, while the
  missed crack area barely changes (0.35 → 0.29 %). The adaptive threshold turns noise
  grains darker than their 151 px neighbourhood into specks; C's removal of objects
  under 32 px takes them out again (36 objects, 0.33 % false positives).
- **The spread comes from the images, not from the noise draw:** the 3 seed means
  differ by at most 0.0008 IoU, because each averages 311 images; the spread across
  images stays near the clean values (B 0.11–0.13, C 0.13–0.14, final 0.13).

Files: `experiments/results/robustness_dev.csv` (summary, read by
`notebooks/02_results.ipynb`), `robustness_dev_runs.csv` (one row per seed, also in
`experiments/log.csv` as `stage = robustness`) and `robustness_dev_per_image.csv`.

### Enhancement study (development split only)

The before/after histograms in
[`experiments/figures/enhancement_comparison_dev.png`](experiments/figures/enhancement_comparison_dev.png)
show two targeted corrections: gamma 0.7 brightens the darkest development image
to reveal shadow detail, while histogram equalization spreads the compressed tones
in the lowest-standard-deviation image. These are diagnostic alternatives, not both
steps in one pipeline: equalization can amplify surface texture, so each choice is
validated by downstream IoU rather than its visual contrast alone.

Gamma 0.7 is a deliberately modest value below one: it lifts the shadow range while
avoiding the more aggressive brightening and contrast compression caused by a much
smaller exponent. Threshold 127 is held fixed as the existing global-threshold
baseline, so the smoothing study changes only the enhancement step rather than
retuning the segmentation decision for each filter.

Each smoothing method was applied at the 1/4 working scale, followed by Pipeline A's
fixed dark-pixel threshold (`gray <= 127`), on all 311 frozen development pairs. Mean
and Gaussian filters use `BORDER_REFLECT_101`; OpenCV median filtering uses its
replicate border. The 3×3, 5×5 and 7×7 sizes are deliberately small because cracks
are thin: wider kernels reduce texture but also blur crack boundaries.

| Filter | Kernel | Mean IoU | Mean Dice |
|---|---:|---:|---:|
| Gaussian | 3×3 | **0.4617** | **0.6034** |
| Mean | 3×3 | 0.4604 | 0.6014 |
| Gaussian | 5×5 | 0.4559 | 0.5965 |
| Median | 3×3 | 0.4539 | 0.5958 |
| Gaussian | 7×7 | 0.4430 | 0.5830 |
| Mean | 5×5 | 0.4344 | 0.5738 |
| Median | 5×5 | 0.4208 | 0.5606 |
| Mean | 7×7 | 0.3836 | 0.5207 |
| Median | 7×7 | 0.3540 | 0.4870 |

**Pipeline A recommendation: use Gaussian 3×3 before threshold 127**, because it
has the highest development mean IoU (0.4617), improving the threshold-only baseline
(0.4493) without the boundary loss visible with larger kernels. The complete,
machine-readable table is
[`experiments/results/enhancement_kernel_study_dev.csv`](experiments/results/enhancement_kernel_study_dev.csv),
and every kernel study and visual comparison run is recorded in `experiments/log.csv`.

### Resolution and gray-level study (all 311 development images)

Each image is shrunk by the factor with area averaging, enlarged back with nearest
neighbour, and scored at full resolution against the full-resolution mask. *Mask IoU*
applies the same shrink-and-enlarge to the ground-truth mask (nearest neighbour, as
`load_mask` does) and compares it with the original mask: it measures how much crack
geometry the scale alone destroys, whatever method runs afterwards.

| Scale | Pixels | Threshold-127 IoU (mean ± std) | Mask IoU (mean) | Mask IoU (worst) |
|---|---|---|---|---|
| 1/1 | 4032 × 3024 | 0.4398 ± 0.1858 | 1.0000 | 1.0000 |
| 1/2 | 2016 × 1512 | 0.4443 ± 0.1861 | 0.9532 | 0.8915 |
| 1/4 | 1008 × 756 | 0.4521 ± 0.1870 | 0.8738 | 0.7299 |
| 1/8 | 504 × 378 | 0.4538 ± 0.1880 | 0.7451 | 0.5115 |

**Decision: keep the 1/4 working scale.** Threshold IoU does not drop as the scale
shrinks (area averaging smooths the surface texture), so it gives no reason to work at
full size. The mask shows the cost: at 1/4 the crack shape keeps a mean IoU of 0.87
with the full-resolution mask (worst image 0.73), while at 1/8 it falls to 0.75 (worst
0.51) as thin cracks break up. 1/4 is therefore the lowest scale at which the task is
still possible, and it has 16 times fewer pixels than the original, which keeps every
neighbourhood filter fast enough for the 10-minute test-set limit. (The 1/1 IoU here,
0.4398, differs from the baseline table, 0.4493, because the baselines are scored at
1/4 against the 1/4 mask.)

| Gray levels | PSNR vs 256 levels (mean, dB) | Threshold-127 IoU |
|---|---|---|
| 256 | ∞ | 0.4398 |
| 64 | 42.69 | 0.4398 |
| 16 | 29.23 | 0.4398 |
| 4 | 16.61 | 0.4398 |

Threshold-127 IoU is identical at every level: quantization floors each pixel to a bin
of width 256 / levels, and 128 is a bin edge for all four counts, so exactly the same
pixels stay at or below 127. Image quality is therefore judged by PSNR. 16 levels still
keep about 29 dB; 4 levels fall to 16.6 dB with visible banding that would create false
edges for the gradient and Laplacian stages. The pipeline keeps all 256 levels, since
8-bit input costs nothing extra.

Per-image and summary values are in
`experiments/results/resolution_gray_level_dev_per_image.csv` and
`experiments/results/resolution_gray_level_dev_summary.csv`. The one-image figure is
`experiments/results/image_study/study_comparison.jpg`. The dev-set baselines and this
study were run with NumPy 2.2 and OpenCV 5.0 instead of the pinned versions in
`requirements.txt`. The tests pass with the pinned versions, and the one-image study
reproduced the earlier logged values exactly.

## Setup

```bash
git clone https://github.com/AbdulrahmanWOW/concrete-crack-segmentation.git
cd concrete-crack-segmentation
python3.12 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then download the dataset as described in `data/README.md`.

## How to run

```bash
pytest                                              # unit tests
flake8 src tests app                                # style check (max 95 chars)
python -m data.download --images path/to/rgb --masks path/to/BW --output data/raw
python -m src.data --images data/raw/images --masks data/raw/masks
python -m src.baselines --study-only                 # resolution/gray study, all dev images
python -m src.baselines --skip-dev-study             # baselines on dev set (1/4 scale)
python -m src.baselines                              # both (the dev study takes ~7 min)
python -m src.baselines --evaluate test --final      # baselines on test, once (#50)
python -m src.enhancement --comparison --study-dev   # enhancement figure + logged dev study
python -m src.pipeline_study                         # pipeline A/B/C study on dev (~25 min)
python -m src.robustness --workers 8                # B, C and final under noise, 3 levels x 3 seeds
python -m src.final_selection --workers 4           # candidate changes to C on dev (~3 min)
python -m src.ablations                              # experiments/results/ablations.csv
python -m src.pipeline --config configs/pipeline_b.yaml --split dev   # one pipeline on dev
python -m src.pipeline --config configs/pipeline_b.yaml --diagram     # block diagram
python -m src.pipeline --config configs/final.yaml --split dev       # final pipeline on dev
python -m src.pipeline --config configs/final.yaml --split test --final  # final test, once (#50)
python -m src.robustness --configs configs/final.yaml --split test --final  # once (#50)
python -m src.run_pipeline path/to/image.jpg        # final pipeline on one photo (JSON out)
python -m src.run_pipeline photo.jpg --mask m.png --overlay o.png   # also save mask/overlay
python -m src.run_pipeline --benchmark              # time every dev image from its file
python -m app.app                                   # Gradio demo, then open the local URL
```

Report and slides (`report/report.pdf`, `report/slides.pdf`). The build needs `mistune`
(`pip install mistune`, not in `requirements.txt`) and Chrome or Edge to print the PDF:

```bash
python report/make_figures.py                       # test-set figures (re-checks 3 images)
python -m report.make_image_analysis_figures        # dataset and enhancement figures (dev)
python -m report.make_frequency_figure              # spectra and ringing figure (dev)
python report/contributions.py                      # contributions table from git + log
python report/build.py                              # report/sections/*.md -> report.pdf
python report/build_slides.py                       # report/slides/*.md -> slides.pdf
```

### Reproducibility check (#54)

Checked on 19 Dec 2026, on a fresh clone of `main` (7703679) with a fresh venv and the
pinned `requirements.txt` (`pip check` clean), on two machines:

- a Linux container (Python 3.13.18);
- a Linux VM on a laptop (Python 3.13.15, Intel i7-7820HQ).

| Command | Result |
| --- | --- |
| `pytest` | 322 passed, no warnings (both machines) |
| `flake8 src tests app` | clean |
| `python -m data.download ...` (from the extracted Mendeley archive) | 445 pairs; the same image IDs and statuses as the committed `data/pairing_report.csv` (only the path column differs) |
| `python -m src.data ...` | `data/splits/dev.txt` and `test.txt` byte-identical to the committed split |
| `python -m src.baselines --skip-dev-study` | trivial 0.4493, Otsu + opening 0.0632; every per-image IoU, Dice and area identical |
| `python -m src.pipeline --config configs/final.yaml --split dev` | mean IoU 0.620835, Dice 0.756759; every per-image IoU, Dice, area, count and decision identical; 0.096 s per image (0.371 s with loading), 116 s in all |
| `python -m src.run_pipeline photo.jpg`, `python -m app.app` (PR #77) | run, and the demo serves its page |

Run with `python -W default`, none of these commands prints a warning. Only the timing
columns of the result files change between runs.

**Google Colab (free CPU, 2 cores, Python 3.13.18), 19 Dec 2026.** Colab cannot download
the dataset itself, because Mendeley refuses scripted downloads. Upload the "Download All"
zip from the Mendeley record to `/content` (Files panel, Upload), then run:

```bash
!git clone https://github.com/AbdulrahmanWOW/concrete-crack-segmentation.git
!cd concrete-crack-segmentation && pip install -q -r requirements.txt
!pip install -q -U bottleneck
!cd /content && mkdir -p ext && unzip -q concrete-crack-segmentation.zip -d ext
!cd /content/ext && unrar x -o+ -idq concreteCrackSegmentationDataset.rar
!cd concrete-crack-segmentation && python -m data.download --images /content/ext/rgb --masks /content/ext/BW --output data/raw
!cd concrete-crack-segmentation && python -m src.data --images data/raw/images --masks data/raw/masks && git diff --quiet data/splits && echo SPLIT_UNCHANGED
!cd concrete-crack-segmentation && python -m pytest -q
!cd concrete-crack-segmentation && time python -m src.pipeline --config configs/final.yaml --split test --final --no-log
```

Run on Colab, these steps gave the following:
- The archive gives 445 pairs; `rgb/593.JPG` fails its checksum, as in `data/README.md`.
- The split is unchanged, and `pytest` passes (322).
- The test run reproduces the frozen result (IoU 0.6307 ± 0.1362, Dice 0.7636; every
  per-image IoU, Dice, area, count and decision identical) in **38 s**, far under the
  10-minute limit. `experiments/log.csv` stays unchanged.

Notes:
- `pip install` reports conflicts with packages Colab preinstalls (`google-colab` wants
  pandas 2.2.3, `numba` wants numpy < 2.5). They are not used by this project.
- Colab's preinstalled `bottleneck` 1.4.2 makes pandas 3.1.1 print a warning on import.
  The `pip install -U bottleneck` line removes it, and then no command prints a warning.

## Repository structure

```
├── configs/        one file per pipeline configuration
├── data/           download instructions, fixed split files (no raw data)
├── notebooks/      01_image_analysis.ipynb, 02_results.ipynb (import from src/)
├── src/            data, metrics, ops, enhancement, restoration, frequency, segmentation,
│                   morphology, pipeline, evaluate, run_pipeline
├── tests/          unit tests (run by CI on every pull request)
├── experiments/    experiment log (CSV) and saved figures
├── app/            demo application
└── report/         report PDF and slides
```

## Team

| Member | GitHub | Role | Work package |
|---|---|---|---|
| Abdulrahman Alseady | @AbdulrahmanWOW | Tech Lead | Problem formulation, repository, integration, code review, final pipeline |
| Hazem Oraby | [@HazemOraby](https://github.com/HazemOraby) | Data and Baseline Engineer | Loading, split, ground truth, degradation, metrics, baselines |
| Fares | [@Fares-Abdullatif](https://github.com/Fares-Abdullatif) | Enhancement Engineer | Histograms, point transforms, equalisation, smoothing, sharpening |
| Fatma | [@fatemahfathy](https://github.com/fatemahfathy) | Restoration and Frequency Engineer | Noise models, restoration filters, DFT and frequency filters |
| Nour Eldeen Mohamed | [@nouramma](https://github.com/nouramma) | Segmentation Engineer | Edge, point and line detection, thresholding, Hough transform |
| Rahma | [@Rahma22-AI](https://github.com/Rahma22-AI) | Morphology and Evaluation Engineer | Morphology, measurement, test evaluation, failure analysis, demo |

Each member adds their GitHub username to this table in their first pull request.

## Workflow

- Every change goes through a feature branch `feature/<name>-<task>` and a pull request.
- Each pull request is reviewed and approved by a different member before merging.
- Every member commits from their own GitHub account.
- CI runs `flake8` and `pytest` on every pull request; it must pass before merging.
- Notebooks: one per person during analysis (`01a_…`, `01b_…`), outputs cleared before
  committing.

## Use of AI tools

AI coding assistants were used as a help, not as an author, as allowed by the course
rules. Every member can explain every line in their work package. Where and how such tools
were used is stated in the report.
