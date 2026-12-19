# Abstract (Abdulrahman)

***Abstract*—An inspection engineer who photographs concrete surfaces must decide which
ones need a closer look. We built a classical image-processing pipeline, with no machine
learning, that turns such a photograph into a binary crack mask, the crack area, the
number of crack segments, their bounding boxes and an *inspect* / *no action* decision.
On the 445 usable image–mask pairs of Özgenel's crack segmentation dataset, split once
into 311 development and 134 test pairs, every method and parameter was chosen on the
development split. The final pipeline works at 1/4 scale: a 3×3 mean filter, a 3×3
Gaussian, an adaptive mean threshold (block 151, C = 30), closing with a 5-pixel ellipse
and removal of objects under 32 pixels. On the test split, run once, it reaches a mean
IoU of 0.631 (Dice 0.764), against 0.434 for a fixed threshold and 0.074 for Otsu with
opening. It beats the fixed threshold on 129 of 134 images, misses the crack on one
image, and takes 0.12 s per image on a laptop CPU. Ablations explain each stage, and
noise tests show that heavy salt-and-pepper noise is its main weakness.**

*Index Terms*—crack detection, adaptive thresholding, mathematical morphology, image
segmentation, concrete inspection.
