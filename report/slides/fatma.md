# Slide: Restoration, Frequency Filtering & Bonus Compression (Fatma, ~1.5 minutes)

## On the slide

**Title:** Restoration, Frequency Analysis & Lossless Mask Compression

- **Photos are texture-limited, not noise-limited:** flat-patch MAD `σ̂ = 1.16` gray levels
  across 311 dev images (`0.00–2.57`); NumPy filters verified against OpenCV/SciPy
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
- Top-right: `report/figures/04_frequency_spectra_ringing.png` (centred spectrum + Ideal
  Gibbs ringing vs Butterworth)
- Bottom-right: `report/figures/04_denoise_noise_ablation.png` (Pipeline B IoU under
  Gaussian vs S&P noise)

## Speaker notes (timing: 1 min 30 s)

- **0:00–0:25 — Noise models & PSNR study:** Before choosing a denoiser, we estimated
  sensor noise on the flattest patches of the 311 development photos: the median residual
  is only 1.16 gray levels, so the images are limited by concrete grit rather than camera
  noise. We benchmarked nine classical NumPy filters—all verified against OpenCV and SciPy
  and using edge replication for order statistics and reflect101 for means—across Gaussian
  and salt-and-pepper noise. On impulse noise, 3×3 median leads every level at 35.6–36.8 dB,
  whereas geometric mean collapses to 13.3 dB because one black pepper pixel pulls down the
  log-product.
- **0:25–0:55 — Spatial vs frequency & ringing:** Next we normalized DFT cutoffs to cycles
  per pixel with 2× reflect padding so circular masks stay isotropic on 1008×756 images
  without border wrap-around. In the centred spectra, cracks produce high-frequency streaks
  perpendicular to their direction. Inside Pipeline B, a frequency Gaussian at the matching
  `D0 = 0.199` matches the spatial 3×3 Gaussian at 0.583 vs 0.579 IoU, but costs 5× longer;
  meanwhile an Ideal filter at `D0 = 0.099` drops nearly 3 IoU points due to visible Gibbs
  ringing around the crack, whereas order-2 Butterworth avoids severe ringing. So we keep
  spatial filtering.
- **0:55–1:30 — Denoise trade-off & compression bonus:** Testing the denoise stage inside
  Pipeline B revealed a key trade-off: because the raw photos have almost no impulse noise,
  3×3 mean beats 3×3 median on clean images (0.599 vs 0.579) and Gaussian noise, which is
  why the final pipeline adopted the 3×3 mean for 0.621 dev IoU (and 0.631 on test)—while
  keeping median as the salt-and-pepper-robust alternative in Pipeline C. Finally, as a
  spec-7 bonus, lossless row-major run-length encoding compresses all 311 sparse final dev
  masks by 308.7× vs `uint8` (38.6× vs 1-bit packed) with exact `np.array_equal` recovery.
