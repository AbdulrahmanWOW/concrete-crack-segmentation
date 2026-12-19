# 4 Morphology and measurement (Rahma Hamdy)

**Operations** (`src/morphology.py`). `refine` applies an ordered list of binary
operations to the 0/1 mask from the threshold: erosion, dilation, opening, closing [6],
hole filling and removal of small objects. Structuring elements are rectangles,
ellipses, crosses and one-pixel lines at 0°, 45°, 90° and 135°, of size 3, 5 or 7.
`measure` labels the 8-connected components of the final mask. It returns their number,
the crack area as a percentage of the image, one bounding box (x, y, width, height) per
component, and the decision.

**NumPy implementations and borders.** Erosion and dilation are written with
`sliding_window_view`. Erosion keeps a pixel when every pixel under the element is 1,
and dilation when any pixel is 1. Outside the image, erosion pads with 1 and dilation
with 0, the neutral value of each, so a crack touching the border is not eaten away.
Both are `np.array_equal` to `cv2.erode`/`cv2.dilate` with those border values, for
rectangle, ellipse and cross of size 3, 5 and 7. Hole filling floods the background
from the image border and inverts what it cannot reach; it equals
`scipy.ndimage.binary_fill_holes`. Small-object removal uses the same OpenCV labelling
as `measure`. Hand example: in a 5 × 5 mask with a 3 × 3 block of ones, a 3 × 3 erosion
keeps only the centre, because each of the other eight pixels has a 0 in its window.
Dilating that single pixel gives the 3 × 3 block back, and filling a hole in the centre
of the block returns the full block.

*Table 1.* Opening with each structuring element, on the 311 threshold masks of the
segmentation study (adaptive mean, block 31, C 40; IoU 0.4636 before opening).

| Element | 3 | 5 | 7 |
|---|---:|---:|---:|
| line 0° | **0.4540** | 0.3723 | 0.2822 |
| ellipse | 0.4331 | 0.2413 | 0.1113 |
| cross | 0.4331 | 0.2740 | 0.1333 |
| rectangle | 0.3873 | 0.1656 | 0.0503 |

**Structuring-element study.** Every opening lowers the mean IoU (Table 1), and larger
elements lower it more: rectangle 7 leaves 0.0503. Cracks are often one or two pixels
wide at the working scale, so an opening removes the crack together with the speckle.
The order study on Pipeline C confirms it: closing alone scores 0.6006, opening then
closing 0.4710, and closing then opening 0.4747.

**Chosen refinement and parameters.** Pipeline C and the final pipeline use closing,
then removal of components under 32 pixels (`refine` adds +0.021 IoU over Pipeline B
and improves 266 of 311 images).
- **Closing with an ellipse of 5** joins crack pieces that the threshold breaks. Sizes
  3, 5 and 7 give 0.5990, 0.6006 and 0.6012. The gain of 7 is far below the standard
  error (about 0.008), so the smaller element keeps the crack shape.
- **32 px** is the largest minimum size that leaves no cracked development image empty.
  At 64 px one image is emptied, and at 256 px six or seven.
- **Hole filling** adds only 0.004 IoU at 3.4 s per image, because thin cracks rarely
  enclose background, so it is not used.

**Decision rule.** An image is marked *inspect* when the predicted crack area is above
*T* = 0.05 % of the image (about 380 pixels at 1/4 scale), and *no action* otherwise.
Every dataset image contains a crack, so *T* was set from the development predictions to
keep missed cracks rare. With the final pipeline, the smallest predicted area on a
development image is 0.087 % (image 030), so no development image gets *no action*. A
threshold of 0.5 % would miss 23 cracked images with Pipeline C.
