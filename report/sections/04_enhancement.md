# 4 Enhancement (Fares)

`src/enhancement.py` accepts a grayscale `uint8` image and returns `uint8` in [0, 255].
It implements negative, logarithmic and gamma point transforms; robust contrast
stretching; histogram equalisation; mean, Gaussian and median smoothing; and Laplacian
and Sobel-gradient sharpening. Point transforms expose shadow detail or redistribute
tones, while smoothing suppresses texture before thresholding; sharpening remains a
diagnostic operation because it can strengthen concrete texture as well as crack edges.

**NumPy checks and borders.** `histogram_equalize_numpy` forms a 256-bin cumulative
distribution lookup table and is `np.array_equal` to `cv2.equalizeHist`. For the 3 x 3
hand example with histogram [3, 2, 2, 2], the CDF [3, 5, 7, 9] maps levels 0--3 to
[0, 85, 170, 255]. `laplacian_numpy` applies the 4-neighbour kernel
[[0, 1, 0], [1, -4, 1], [0, 1, 0]] through shared `conv2d`; its maximum absolute
difference from `cv2.Laplacian(..., CV_64F, ksize=1)` is 0. On the hand-worked impulse,
the centre response is 0 + 0 - 4(10) + 0 + 0 = -40. Mean, Gaussian and Laplacian use
`BORDER_REFLECT_101`, reproduced by NumPy `pad(mode="reflect")`; OpenCV median filtering
uses its replicate border. Tests record both examples and the library comparisons.

**Parameters and smoothing study.** The 2nd and 98th percentiles in contrast stretching
avoid letting a few saturated pixels set the range. Gamma 0.7 is a moderate shadow lift.
The 3, 5 and 7 pixel kernels test the trade-off between suppressing texture and retaining
cracks that are only 2--5 pixels wide at the working scale. With Pipeline A's fixed
threshold 127, Gaussian 3 x 3 gives the best dev IoU (0.4617), narrowly ahead of mean
3 x 3 (0.4604); Gaussian 5 x 5 falls to 0.4559 and median 7 x 7 to 0.3540. We therefore
use a 3 x 3 Gaussian with sigma 0.8, OpenCV's default scale for that kernel.

Fig. 3 shows why visual contrast alone is insufficient: gamma 0.7 brightens the darkest
development image, whereas equalisation spreads compressed tones in the lowest-contrast
one. Both figures use shared loaders at 1/4 scale. The downstream ablation decides
whether either visual change improves segmentation.

*Fig. 3.* Before/after enhancement and intensity histograms: gamma 0.7 on the darkest
development image and histogram equalisation on the lowest-contrast image
(`report/figures/04_enhancement_comparison.png`).

**Pipeline-B ablation.** Holding Pipeline B's median 3 x 3 denoiser and adaptive-mean
threshold (block 151, C = 30) fixed, the Gaussian reference scores 0.5794 IoU and 0.7248
Dice on 311 development images. Removing enhancement drops IoU to 0.5466; Gaussian is
better on 290 images. Gamma 0.7 gives 0.5617 and helps the unevenly lit image 142
(0.5332 versus 0.5231), but loses on the full split. Equalisation and contrast stretching
score 0.0954 and 0.1417 because they raise predicted crack area to 13.84 % and 9.46 %,
respectively, from 1.16 % for Gaussian. We keep the Gaussian.

Fig. 4 traces the unevenly lit example through Pipelines A, B and C. A global cutoff
misses large portions of the crack as brightness changes. Pipeline B's local threshold
recovers the crack but leaves texture specks; Pipeline C's closing and small-object
removal reconnects pieces and removes many specks, while risking removal of tiny isolated
crack fragments.

*Fig. 4.* Stage outputs and pre/post-enhancement histograms for the unevenly lit
development image 142 (`report/figures/pipeline_stages_142.png`).
