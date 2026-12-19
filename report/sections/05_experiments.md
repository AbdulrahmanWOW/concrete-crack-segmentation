# 4 Experiments: tuning and ablations (Abdulrahman)

**Protocol.** Every experiment in this section uses all 311 development images at 1/4
scale; the test split was not read until Section 5. Each run appends one row per setting
to `experiments/log.csv` (date, author, stage, method, parameters, mean and standard
deviation of IoU and Dice, time per image) with a run identifier, and saves the score of
every image, so a comparison between two settings is paired image by image. A difference
is reported with its standard error over images and with the number of images it
improves and worsens, because a mean gain can hide large losses on single images.

**Tuning coverage.** Every factor the specification asks to tune was varied one at a
time from a fixed reference: smoothing kernel size (3, 5, 7 for the mean, Gaussian and
median), cutoff frequency D0 of the ideal, Butterworth and Gaussian low-pass filters,
threshold method, structuring-element size (3, 5, 7) and shape (rectangle, ellipse,
cross, line at four angles), and 100 whole-pipeline settings. The log holds 1,773 runs.

**Ablations.** Each ablation changes one factor of Pipeline B or C (Table 1). Its
reference was recomputed and checked to equal the committed Pipeline B or C scores on
every image (`python -m src.ablations`, 35 settings).

*Table 1.* One-factor ablations on the development split. Δ is the mean paired IoU change
against the reference; *n*+/*n*− count the images it improves and worsens.

| Question | Reference (IoU) | Alternative: IoU (Δ, *n*+/*n*−) |
|---|---|---|
| Enhancement? (B) | Gaussian 3×3 (0.579) | none 0.547 (−0.033, 21/290); equalisation 0.095 |
| Spatial or frequency? (B) | spatial Gaussian (0.579) | Gaussian LPF, same D0: 0.583 (+0.004, 267/44), 5× slower |
| Denoising filter? (B) | median 3×3 (0.579) | mean 3×3 0.599 (+0.019, 283/28); none 0.568 |
| Threshold? (B) | adaptive mean (0.579) | global 127 0.451 (−0.129); Otsu 0.064 (−0.515) |
| Edges instead? (B) | adaptive mean (0.579) | Sobel + closing 0.494 (−0.085); LoG 0.420 |
| Morphology? (C) | closing + removal (0.601) | none 0.579 (−0.021, 45/266) |
| Opening as well? (C) | closing only (0.601) | opening → closing 0.471 (−0.130) |

The answers are consistent. Global contrast operations (equalisation, stretching) turn
the aggregate texture into false cracks; a local threshold is needed because the
illumination varies across the image; edge detectors mark the two walls of a crack and
leave its inside empty; and any opening erases cracks one or two pixels wide. The
frequency-domain Gaussian gives the same result as the spatial one at the matching
cutoff, so the cutoff matters, not the domain, and the spatial filter is kept for speed.

**Final selection.** The two best changes to B, the mean filter and a stronger 7×7
Gaussian (σ 1.6, the spatial match of the best cutoff), were tried inside C, alone and
together. The rule was fixed before the runs: adopt a change only if its paired gain is
above two standard errors and it does not collapse under noise. The mean filter gains
+0.020 ± 0.0014 IoU (281 better, 30 worse, worst single loss −0.028); the stronger blur
loses 0.0014 and both together gain only 0.005. The final pipeline is therefore C with
the mean filter, and `configs/final.yaml` was frozen.

**Noise robustness.** Gaussian, Poisson and speckle noise (std 5, 15 and 25 gray levels)
and salt-and-pepper noise (1, 5 and 10 % of the pixels) were added to every development
image with three seeds; the three seed means differ by at most 0.0008 IoU. The final
pipeline is the most accurate of B, C and final in 10 of the 12 conditions and loses at
most 0.027 IoU under the heavy Gaussian, Poisson and speckle noise. It loses to C under
5 % and 10 % salt-and-pepper (0.522 against 0.598 at 10 %): the mean spreads each
impulse over its neighbours instead of rejecting it, and the local threshold marks the
dark smears as crack (false-crack area 0.13 → 0.40 % of the pixels on 30 images). The
photographs themselves are almost noise-free (median flat-patch noise σ̂ = 1.16 gray
levels, measured in notebook 01), so the mean filter was kept, and C is the configuration for input
with impulse noise.
