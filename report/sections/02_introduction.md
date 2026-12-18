# 1 Introduction and problem statement (Abdulrahman)

Cracks are the first visible sign of damage in concrete, and inspection still relies on
engineers looking at surfaces or photographs of them [2], [3]. We use Özgenel's public crack segmentation dataset
[1]. Our user is a building
inspection engineer who takes photographs of walls, columns and slabs during a routine
survey and has to decide which surfaces need a closer look. A tool that marks the crack
pixels and flags the photographs that contain a crack lets the engineer review a survey
faster and see where to look.

**Input and output.** The input is an 8-bit RGB JPEG, mostly 4032 × 3024 pixels. The
pipeline converts it to an 8-bit grayscale image at 1/4 scale (the trade-off is measured
in Section 3.1) and outputs a binary `uint8` mask (crack = 1), the crack area as a
percentage of the image, the number of connected crack segments, their bounding boxes
and a decision: *inspect* or *no action*.

**Cost of errors.** A missed crack (false negative) can leave structural damage
unreported, so it is the more expensive error. A false alarm (a stain, joint or shadow
marked as crack) costs the engineer the time to look at the photograph again.

**Metric.** The primary metric is the intersection over union between the predicted mask
*A* and the ground-truth mask *B*, IoU = |*A* ∩ *B*| / |*A* ∪ *B*| [7], averaged over the
images. Cracks cover 1.35 % of the pixels of a development image on average, so an empty
mask would reach 98.6 % pixel accuracy; IoU ignores the true-negative background and
penalises missed and false crack pixels alike. Because cracks are only a few pixels wide, IoU is harsh on
one-pixel misalignment, so the Dice coefficient [8] (F1 score) is reported as a secondary
metric. Every result gives the mean and standard deviation over images, the best and the
worst image, and the time per image.

**Decision rule.** *Inspect* if the predicted crack area is above *T* = 0.05 % of the
image (about 380 pixels at the working scale), otherwise *no action*. *T* was set on the
development split from Pipeline C's predicted areas (Section 3.6): at 0.05 % one of the
311 cracked development images gets *no action*, while the first choice of 0.5 % missed
23. A lower *T* approaches the 32-pixel speckle filter, so a few leftover specks would
trigger an inspection. Every image in the dataset contains a crack, so this rule can only
be checked for missed cracks; its false-alarm rate on intact surfaces is a limitation
(Section 7).

**Approach.** All methods are classical and built from the course material [4] (Sections
3.1–3.5). Each team member implemented two or more operators in NumPy and checked them
against OpenCV [9] or scikit-image [10], using NumPy [11]. Three pipelines of growing complexity (A, B and C) were
tuned on the development split, ablations decided the final pipeline (Section 4), and
the test split was used once, for the results in Section 5.
