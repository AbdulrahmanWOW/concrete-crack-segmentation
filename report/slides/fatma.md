# Slide: Restoration, Frequency Filtering & Bonus Compression (Fatma, ~1.5 minutes)

## On the slide

**Title:** Restoration, Frequency Analysis & Lossless Mask Compression

- **Photos are texture-limited, not noise-limited:** flat-patch MAD `σ̂ = 1.16` gray levels
  across 311 dev images (`0.00–2.57`); seven NumPy filters verified against OpenCV/SciPy
  (`np.array_equal`) and padded 2× DFT (`max |diff| = 0.036` vs spatial Gaussian)
- **PSNR & Pipeline B denoise trade-off (#47):**
  - **Mean 3×3** wins clean (**0.599** vs Median **0.579** IoU) and Gaussian noise
    (**0.561** at `σ=25`), motivating its adoption in the **Final pipeline (0.621 dev IoU)**
  - **Median 3×3** dominates salt-and-pepper (**35.6 dB** / **0.572 IoU** at 10%, where
    Mean collapses to **0.263 IoU** and shifted Geometric to **13.3 dB**)
- **Spatial vs frequency smoothing:** matching `D0 = 1/(2πσ) = 0.199` cyc/px gives equal
  IoU (**0.583** vs **0.579**) at **5×** runtime; **Ideal LPF** loses **−0.029 IoU** to
  Gibbs ringing (`D0 = 0.099`) while **Butterworth (`n=2`)** stays smooth (**0.583**)
- **Bonus (spec 7):** lossless row-major RLE shrinks 311 dev final masks (`233.8 MB`
  `uint8` / `29.2 MB` 1-bit) to **758 KB** (**308.7×** vs `uint8`, **38.6×** vs 1-bit)

**Figures on slide:**
- Left: `report/figures/04_restoration_noise_filters.png` (dev `011` RGB crop, 4 noise
  models, and S&P 10% restoration comparison)
- Top-right: `report/figures/04_frequency_spectra_ringing.png` (three centred spectra,
  and the ideal vs Butterworth profile across the crack)
- Bottom-right: `report/figures/04_denoise_noise_ablation.png` (Pipeline B IoU under
  Gaussian vs S&P noise)

## Speaker notes (timing: 1 min 30 s)

- **0:00–0:25 — Noise and PSNR:** On the flattest patches of the 311 development photos,
  the noise is only 1.16 gray levels, so the photos are limited by concrete texture, not
  camera noise. We tested seven NumPy filters, all checked against OpenCV and SciPy, under
  Gaussian and salt-and-pepper noise. The 3×3 median wins every impulse level, about
  36 dB, while the geometric mean collapses to 13 dB.
- **0:25–0:55 — Frequency filters and ringing:** Cutoffs are in cycles per pixel, with
  reflect padding against wrap-around. Cracks add streaks across the spectrum. Inside
  Pipeline B, a frequency Gaussian at the matching cutoff equals the spatial 3×3 Gaussian,
  0.583 against 0.579 IoU, but takes five times longer. The ideal filter rings beside the
  crack, as the profile shows, and loses about 3 IoU points; Butterworth does not. So we
  keep spatial filtering.
- **0:55–1:30 — Denoising and compression:** Because the photos have almost no impulse
  noise, the 3×3 mean beats the median on clean images, 0.599 against 0.579, so the final
  pipeline uses it: 0.621 on dev and 0.631 on test. The median stays the choice for
  salt-and-pepper noise. As a bonus, run-length encoding stores all 311 masks 309 times
  smaller than raw bytes, and decodes them exactly.
