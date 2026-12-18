# 3 Dataset (Hazem; image analysis by Fares)

We use the *Concrete Crack Segmentation Dataset* of Özgenel (Mendeley Data, 2019,
DOI 10.17632/jwsn7tfbrp.1, CC BY 4.0). It has photographs of concrete surfaces in
buildings at Middle East Technical University, each with a hand-drawn black-and-white
crack mask. Every image contains at least one crack.

**Pairs used.** The record lists 458 masks, but the downloaded archive holds 446 RGB
entries, and `rgb/593.JPG` is truncated (failed RAR checksum). The organiser
(`python -m data.download`) matches images and masks by file name, checks that both
decode, and writes every decision to `data/pairing_report.csv`. This leaves **445
pairs**; the 13 masks without a usable image are excluded.

**Image format.** The photos are 8-bit RGB JPEGs: 425 are stored at 4032 × 3024, 7 at
2448 × 3264 and 13 at 3264 × 2448. 166 of the landscape-stored photos carry EXIF
orientation 6 (rotate to portrait), while their masks are stored already rotated.
Reading the files without EXIF, as our first loader did, gives 109 of the 311
development images a mask that does not match the photo, so the shared loader honours
EXIF orientation (Section 3.1). Masks are JPEGs too, so their edges carry compression
gray levels; they are binarised at > 127.

**Split.** The 445 pairs are split once, with a seeded random permutation (seed 42), into
**311 development** and **134 test** pairs (70 / 30), stored in `data/splits/`. All tuning,
studies and ablations use the development split; the test split is read once, in the
final evaluation.

**Ground truth.** Nour reviewed 20 development pairs (seed 281) as overlays at full
resolution (`notebooks/01c_gt_check.ipynb`). No gross misalignment was found after the
EXIF fix. Image 104 has an unlabelled secondary crack, and 183, 453 and 562 have masks
clearly wider than the visible crack in places. The masks were not edited; these are
label noise that limits the IoU any method can reach.

**Image analysis.** Fares measured all 311 development pairs at the 1/4 working scale
with the shared loader. The images are oriented grayscale `uint8` in [0, 255] and masks
are aligned binary `uint8` in {0, 1}; the usual working size is 1008 x 756. The median
crack covers 1.16 % of an image (range 0.39--8.68 %). Mask labels show that the
background is brighter than the crack in every image: the median difference is 69.5
gray levels and the median contrast-to-noise ratio (CNR) is 2.02. Thus a dark-pixel
threshold is a valid control, but rare crack pixels must not be erased by aggressive
filters.

Typical examples are closest to the median brightness, texture, coverage, CNR and
blurred-illumination span. Difficult examples combine low CNR with unusually strong
texture or illumination variation. Fig. 1 shows three of each without cherry-picking.
Their overlapping crack/background histograms explain why intensity alone cannot
separate every crack pixel from concrete texture.

*Fig. 1.* Mask-based histograms for three typical (264, 503, 381) and three difficult
(142, 376, 132) development images. Each panel compares annotated crack and background
pixels at 1/4 scale (`report/figures/03_histograms.png`).

We estimate broad illumination by Gaussian blurring with sigma 20 at 1/4 scale, which
matches sigma 80 at full resolution. The blurred-background span has median 76 gray
levels (range 28--182), and 10 % of images exceed 1.5 times the median. Fig. 2 compares
the brightest and darkest examples with row and column profiles. This variation motivates
Pipeline B's local threshold, while the global threshold 127 remains the baseline.

*Fig. 2.* Brightest (090) and darkest (123) development images, their sigma-20 blurred
background estimates, and row/column mean profiles (`report/figures/03_illumination.png`).
