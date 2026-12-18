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
