# 4 Restoration and frequency (Fatma)

**Noise in the data.** On the flattest 48 × 48 patch of each development photo, the
robust estimate `1.4826 · MAD(patch − G(3×3, 0.8))` has a median of 1.16 gray levels
(range 0.00–2.57). The photos are limited by texture, not noise, so noise is added under
control. `src/restoration.py` has four seeded models (Fig. 1): Gaussian, salt-and-pepper
(S&P), speckle and Poisson. The PSNR study uses the first two.

**PSNR study.** Seven filters in nine configurations (arithmetic and median at 3 × 3 and
5 × 5; geometric, alpha-trimmed, midpoint, min and max at 3 × 3) run on all 311 images.

*Table 1.* Mean PSNR (dB) on 311 development images; min, max, midpoint and median 5 × 5
are in `experiments/restoration_frequency/psnr_filter_summary.csv`.

| Filter | Gauss σ=5 | σ=15 | σ=25 | S&P 1% | 5% | 10% |
|---|---:|---:|---:|---:|---:|---:|
| none (noisy) | 34.14 | 24.62 | 20.26 | 25.20 | 18.20 | 15.20 |
| arithmetic 3×3 | 35.27 | **31.84** | 28.76 | 32.14 | 26.80 | 23.84 |
| arithmetic 5×5 | 32.77 | 31.78 | **30.36** | 31.86 | 28.91 | 26.43 |
| geometric 3×3 (ε=1) | 35.19 | 31.72 | 28.43 | 23.22 | 16.37 | 13.32 |
| alpha-trimmed 3×3 (d=2) | **35.52** | 31.76 | 28.53 | 36.16 | 32.43 | 28.12 |
| median 3×3 | 35.34 | 30.75 | 27.25 | **36.78** | **36.44** | **35.60** |

Median 3 × 3 wins every S&P level because it rejects impulses. The geometric mean
collapses (13.32 dB at 10 %): one black pixel pulls the log-product down. At σ = 5,
5 × 5 windows and midpoint (33.14 dB) fall below the noisy input by blurring detail; min
and max never pass 25.8 dB.

**NumPy checks, borders and parameters.** NumPy median, min and max are `np.array_equal`
to `cv2.medianBlur` and SciPy's `minimum_filter`/`maximum_filter` (`mode="nearest"`) for
k = 3, 5, 7; the arithmetic mean equals `cv2.blur` (`BORDER_REFLECT_101`); the padded
frequency Gaussian matches a 15 × 15 spatial one within 0.0363 gray levels.
Hand example: for the 3 × 3 window with rows 0, 3 and 15, the arithmetic mean is
54/9 = 6, the median 3, alpha-trimmed (d = 2) 39/7 = 5.57 → 6, and the shifted geometric
mean (1³·4³·16³)^(1/9) − 1 = 3. Order-statistic filters replicate the edge;
mean-type filters use reflect101. Frequency filtering pads to 2M × 2N with reflection
and crops back, which avoids circular wrap-around. Parameter reasons:
- k = 3 is the smallest window that covers a 1–3 px crack.
- ε = 1 keeps log(I + ε) finite at 0.
- d = 2 trims one minimum and one maximum per window.
- D0 is in cycles/pixel, so masks stay circular on 1008 × 756 frames.
- Butterworth order 2 softens the cutoff without heavy blur.

**Spectra and frequency filters.** In the centred spectra (Fig. 2, top), energy peaks at
the centre, borders draw the axes, and each crack adds streaks perpendicular to it.
With σ_n = 20 Gaussian noise, the frequency Gaussian
(31.58 dB) and Butterworth (31.59 dB) at D0 = 1/(2π·1.2) = 0.133 equal a spatial 7 × 7
Gaussian (31.57 dB); the ideal filter loses 1.05 dB.

Fig. 2 (bottom) shows why. At D0 = 0.0995, the ideal filter's profile oscillates on
both sides of the crack (Gibbs ringing). Butterworth decays smoothly. Both raise the
crack minimum from about 77 to about 126 gray levels. Inside Pipeline B (Table 2), the
frequency Gaussian at the matching D0 = 0.1989 reproduces the spatial 3 × 3 Gaussian
(0.5834 vs 0.5794 IoU) at about 5× the time. At D0 = 0.0995, the ideal filter
(0.5640) is 0.0288 below the frequency Gaussian, and Butterworth reaches 0.5829.

**Denoising inside Pipeline B** (Fig. 3, Table 2). Mean 3 × 3 is best on clean images
and under Gaussian noise (0.5987 clean, 0.5606 at σ = 25), and the final configuration
uses it (0.6208 dev IoU). Median 3 × 3 holds 0.5724 at 10 % S&P, where mean 3 × 3
falls to 0.2633.

*Table 2.* Pipeline B ablations on 311 development images
(`experiments/results/restoration_frequency_ablation/`). Times were measured on a 2-core
laptop, not the README machine; compare them only with each other.

| Setting | Clean / G25 / S&P 10% or D0 | Mean IoU | Mean Dice | Time / img |
|---|---|---:|---:|---:|
| Spatial Gaussian 3×3 (B) | σ = 0.8 | 0.5794 | 0.7248 | 0.217 s |
| Frequency Gaussian, 0.5× / 1× / 2× D0 | 0.0995 / 0.1989 / 0.3979 | **0.5928** / 0.5834 / 0.5607 | **0.7308** / 0.7278 / 0.7103 | ~1.05 s |
| Ideal / Butterworth (n=2) | D0 = 0.0995 | 0.5640 / 0.5829 | 0.7074 / 0.7221 | 0.965 / 1.114 s |
| No denoising | clean / G25 / S&P 10% | 0.5682 / 0.4239 / 0.1051 | 0.7174 / 0.5868 / 0.1882 | 0.097 s |
| Mean 3×3 | clean / G25 / S&P 10% | **0.5987** / **0.5606** / 0.2633 | **0.7411** / **0.7100** / 0.4107 | 0.191 s |
| Median 3×3 (B) | clean / G25 / S&P 10% | 0.5794 / 0.5341 / **0.5724** | 0.7248 / 0.6871 / **0.7194** | 0.227 s |
| Alpha-trimmed 3×3 | clean / G25 / S&P 10% | 0.5923 / 0.5551 / 0.4005 | 0.7357 / 0.7053 / 0.5647 | 0.270 s |

**Bonus: lossless mask compression** (`src/compression.py`). Run-length encoding
(9-byte header and LEB128 run lengths) round-trips all 311 development masks exactly.
Cracks cover 1.35 % of a ground-truth mask on average (1.14 % predicted), so the long
background runs compress the final-pipeline masks 308.7× against `uint8` and 38.6×
against 1-bit packing (2,436 bytes per mask). Ground-truth masks compress 296.6× and
37.1×.

*Fig. 1.* Noise models and spatial restoration of 10 % S&P on dev 011 (160 × 160 crop,
full-image PSNR; `report/figures/04_restoration_noise_filters.png`).

*Fig. 2.* Top: centred log-magnitude spectra of dev 011, 258 and 591. Bottom: dev 011
after an ideal and a Butterworth low-pass at D0 = 0.0995, zoomed on the crack, and the
intensity profile on the red line (`report/make_frequency_figure.py`,
`report/figures/04_frequency_spectra_ringing.png`).

*Fig. 3.* Pipeline B denoise ablation across clean, Gaussian and S&P inputs on 311
development images (`report/figures/04_denoise_noise_ablation.png`).
