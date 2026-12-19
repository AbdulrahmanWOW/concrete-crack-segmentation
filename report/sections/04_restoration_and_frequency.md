# 4 Restoration and frequency (Fatma)

**Noise models and flat-patch estimate** (`src/restoration.py`, `notebooks/01b_noise_spectrum.ipynb`).
Across all 311 quarter-scale development photos, the robust MAD residual (`1.4826 · MAD(patch − G(3×3, 0.8))`) on the lowest-variance `48 × 48` patch has median `1.16` gray levels (range `0.00–2.57`), showing the dataset is texture-dominated rather than sensor-noise limited. To benchmark filters fairly, four seeded `uint8` noise models are defined: additive Gaussian (`clip(rint(I + n))`, `n ~ N(0, σ²)`), symmetric salt-and-pepper (fraction `amount` split equally between `255` and `0`), multiplicative speckle (`clip(rint(I(1 + n)))`, `n ~ N(0, var)`), and pixel-independent Poisson (`Poisson(I · peak / 255) · 255 / peak`, where `peak = 255.0` keeps variance `I` independent of image max) (Fig. 1).

**PSNR restoration study (311 dev pairs, 1/4 scale).** Nine classical filters (`arithmetic`, `geometric`, `median`, `max`, `min`, `midpoint`, `alpha_trimmed`) are compared against unfiltered noisy inputs across Gaussian (`σ = 5, 15, 25`) and salt-and-pepper (`1%, 5%, 10%`) degradations (`experiments/restoration_frequency/psnr_filter_summary.csv`; Table 1).

*Table 1.* Mean PSNR (dB) on 311 development images (`experiments/restoration_frequency/psnr_filter_summary.csv`).

| Filter (`ksize`) | Gauss σ=5 | Gauss σ=15 | Gauss σ=25 | S&P 1% | S&P 5% | S&P 10% |
|---|---:|---:|---:|---:|---:|---:|
| `none` (noisy) | 34.14 | 24.62 | 20.26 | 25.20 | 18.20 | 15.20 |
| `arithmetic` (3×3) | 35.27 | **31.84** | 28.76 | 32.14 | 26.80 | 23.84 |
| `arithmetic` (5×5) | 32.77 | 31.78 | **30.36** | 31.86 | 28.91 | 26.43 |
| `geometric` (3×3, ε=1) | 35.19 | 31.72 | 28.43 | 23.22 | 16.37 | 13.32 |
| `alpha_trimmed` (3×3, d=2) | **35.52** | 31.76 | 28.53 | 36.16 | 32.43 | 28.12 |
| `median` (3×3) | 35.34 | 30.75 | 27.25 | **36.78** | **36.44** | **35.60** |
| `median` (5×5) | 33.25 | 31.58 | 29.56 | 33.54 | 33.46 | 33.34 |

On salt-and-pepper noise, `median 3×3` dominates every level (`36.78–35.60` dB), rejecting impulses outright while `geometric` collapses (`13.32` dB at 10%) because black `0` pixels drag down log-products. On light Gaussian noise (`σ = 5`), `5×5` windows and `midpoint 3×3` (`33.14` dB) score below unfiltered (`34.14` dB) by blurring concrete detail, whereas `median 3×3` stays within `0.18` dB of `alpha_trimmed 3×3` (`35.52` dB) and preserves crack edges; `min` (`25.59–7.30` dB) and `max` (`25.75–14.61` dB) distort intensities across every level.

**NumPy implementations, hand-worked example, border handling and parameter reasons** (`tests/test_restoration.py`, `tests/test_frequency.py`).

- **Library checks:** `median_filter_numpy`, `min_filter_numpy` and `max_filter_numpy` operate on `uint8` `sliding_window_view` stacks (`< 4·H·W·k²` peak bytes) and match `cv2.medianBlur` and `scipy.ndimage` `minimum_filter`/`maximum_filter` (`mode="nearest"`) via `np.array_equal` (`k ∈ {3, 5, 7}`). `arithmetic` (`correlate2d`) matches `cv2.blur(..., BORDER_REFLECT_101)` via `np.array_equal`. Padded `apply_frequency_filter` (`σ = 1.2`, `D0 = 1/(2πσ)`) matches `conv2d(..., gaussian_kernel(15, 1.2))` within `max |diff| = 0.0363` gray levels on `80 × 128` (`0.0043` on dev `011`), and `dft`/`inverse_dft` pass `np.allclose`.
- **Hand-worked examples:** On `[[0, 0, 0], [3, 3, 3], [15, 15, 15]]` centre `3×3`, `arithmetic = 54/9 = 6`, `median = 3`, `alpha_trimmed(d=2)` drops one `0` and one `15` (`39/7 = 5.57 → 6`), and shifted `geometric(ε=1) = (1³·4³·16³)^(1/9) − 1 = 3`. On `[[1, 2, 3], [4, 5, 6], [7, 8, 9]]` at `(0, 0)`, replicate padding `[1,1,2; 1,1,2; 4,4,5]` yields `median = 2` (`min = 1, max = 5`), whereas `reflect101` `[5,4,5; 2,1,2; 5,4,5]` yields `arithmetic = 33/9 = 4`. On a `5 × 5` DFT grid (`0.2` cyc/px spacing, `D0 = 0.2`), cardinal neighbours (`d = 0.2`) get `0.5` (Butterworth `n=2`) and `e^(−0.5) = 0.607` (Gaussian), diagonals (`0.2√2`) get `0.2` and `0.368`, and `D0 = 0.25` Ideal keeps only the centre and 4 cardinal bins.
- **Border summary:** order-statistic filters use edge replication (`mode="edge"` / `BORDER_REPLICATE`); mean-type filters use `reflect101`; frequency filtering (`pad=True`) uses `2×` `reflect` padding (`2M × 2N`) before FFT and crops back to eliminate circular wrap-around.
- **Parameters:** `ksize = 3` is the smallest odd window matching `1–3` px cracks without over-blurring; `ε = 1.0` keeps `log(I + ε)` finite at `0` while keeping flat regions exact; `d = 2` trims one min and one max pixel per `3×3` window; `peak = 255` ties Poisson variance solely to pixel level; `D0` in cycles/pixel (`0.5×, 1×, 2×` around `1/(2πσ)`) keeps circular masks isotropic on non-square `1008 × 756` frames; Butterworth `order = 2` softens the transition band without heavy blurring.

**DFT, spectra and spatial vs frequency ablation (#47)** (`src/frequency.py`, `src/restoration_frequency_ablation.py`). Centred spectra of `011, 258, 591` place illumination at DC, image-border lines on the axes, concrete grit across outer frequencies, and thin streaks perpendicular to cracks (`three_fourier_spectra.png`, Fig. 2). Under `σ_n = 20` Gaussian noise (`frequency_cutoff_ablation.csv`, `σ = 1.2 ↔ D0 = 0.133` cyc/px), frequency Gaussian (`31.58 ± 1.05` dB) and Butterworth (`31.59 ± 1.24` dB) equal spatial `7×7` Gaussian (`31.57 ± 1.04` dB), while Ideal drops `-1.05` dB (`30.53 ± 1.21` dB) from Gibbs ringing; `0.5·D0` (`30.99`) and `2·D0` (`28.42`) bracket the peak. Inside Pipeline B on 311 clean dev pairs (Table 2, `spatial_vs_frequency_summary.csv`), frequency Gaussian at matching `D0 = 0.1989` (`0.5834` IoU) reproduces spatial `3×3` Gaussian (`0.5794` IoU) at `~5×` runtime (`1.053` vs `0.217` s/img); stronger smoothing (`D0 = 0.0995`) reaches `0.5928` IoU, whereas Ideal at `D0 = 0.0995` drops `−0.0288` (`0.5640`) from ringing and Butterworth achieves `0.5829` (Fig. 2). Across noisy Pipeline B inputs (`denoise_noise_summary.csv`, Fig. 3), `mean 3×3` wins on clean (`0.5987`) and Gaussian noise (`0.5978/0.5873/0.5606` vs `median 3×3` `0.5802/0.5720/0.5341`)—and was adopted in `configs/final.yaml` (`0.6208` dev IoU)—whereas `median 3×3` holds steady under `1%/5%/10%` S&P (`0.5791/0.5776/0.5724`) as `mean 3×3` (`0.2633`) and `alpha_trimmed` (`0.4005`) fail at `10%`.

*Table 2.* Pipeline B ablations on 311 dev pairs (`experiments/results/restoration_frequency_ablation/`).

| Ablation / Setting | Clean / Gauss (5/15/25) or D0 | Mean IoU | Mean Dice | Time / img |
|---|---|---:|---:|---:|
| Freq: `spatial_gaussian_3x3` (ref. B) | `σ = 0.8` | 0.5794 | 0.7248 | 0.217 s |
| Freq: `freq_gaussian` (`0.5× / 1× / 2× D0`) | `0.0995 / 0.1989 / 0.3979` | **0.5928** / 0.5834 / 0.5607 | **0.7308** / 0.7278 / 0.7103 | ~1.05 s |
| Freq: `ideal` / `butterworth` (`n=2`) | `D0 = 0.0995` (best `D0`) | 0.5640 / 0.5829 | 0.7074 / 0.7221 | 0.965 / 1.114 s |
| Denoise: `none` (clean / G25 / S&P10%) | — | 0.5682 / 0.4239 / 0.1051 | 0.7174 / 0.5868 / 0.1882 | 0.097 s |
| Denoise: `mean 3×3` (clean / G25 / S&P10%) | `ksize = 3` | **0.5987** / **0.5606** / 0.2633 | **0.7411** / **0.7100** / 0.4107 | 0.191 s |
| Denoise: `median 3×3` (ref. B) | `ksize = 3` | 0.5794 / 0.5341 / **0.5724** | 0.7248 / 0.6871 / **0.7194** | 0.227 s |
| Denoise: `alpha_trimmed 3×3` | `ksize = 3, d = 2` | 0.5923 / 0.5551 / 0.4005 | 0.7357 / 0.7053 / 0.5647 | 0.270 s |

**Bonus (spec 7): Lossless mask compression** (`src/compression.py`). Row-major binary run-length encoding (`encode_rle`/`decode_rle`, 9-byte header + LEB128 varint run lengths) passes exact `np.array_equal` round-trip verification on all 311 dev masks (`mask_compression_summary.csv`). Because concrete cracks cover ~1.2% of pixels, long zero-runs compress `233,845,056` raw `uint8` bytes (`29,230,632` packed 1-bit bytes) down to `757,523` bytes (`2,436` B/mask, range `309–5,244` B) for the final pipeline—a **`308.7×`** ratio vs `uint8` (**`38.6×`** vs 1-bit packed; `296.6×` / `37.1×` on ground-truth masks).
*(AI tools assisted with ablation scripting, compression code and prose editing; all numbers come from `experiments/`.)*

*Fig. 1.* Noise models and spatial restoration of 10% S&P on dev `011` (`160 × 160` RGB/gray crack crop, full-image PSNR; `report/figures/04_restoration_noise_filters.png`).

*Fig. 2.* Centred DFT spectra, Pipeline B Gaussian LPF masks, and `140 × 140` Ideal Gibbs ringing vs Butterworth zoom on dev `011` (`report/figures/04_frequency_spectra_ringing.png`).

*Fig. 3.* Pipeline B denoise ablation across clean, Gaussian and salt-and-pepper noise on 311 dev images (`report/figures/04_denoise_noise_ablation.png`).
