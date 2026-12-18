# Slide: Image analysis and enhancement (Fares Abdullatif, about 1.5 minutes)

## On the slide

**Title:** Image analysis supports local thresholding and modest smoothing

- **Cracks are rare and darker:** median coverage **1.16 %**; background minus crack
  intensity is positive in all 311 development images (median **69.5** gray levels)
- **Illumination varies:** median blurred-background span **76** gray levels; image 142
  reaches **182**, so a global cutoff marks dark background as crack (**IoU 0.146**)
- **Gaussian 3 × 3 is the enhancement choice:** Pipeline B IoU **0.5794** versus
  **0.5466** with no enhancement; it wins on **290/311** images
- **Do not use global contrast expansion:** gamma 0.7 reaches **0.5617**; equalisation
  and contrast stretching inflate texture into false cracks (IoU **0.0954** and **0.1417**)

**Figures on slide:**

- Left: `report/figures/03_histograms.png`, showing typical and difficult crack/background
  intensity overlap.
- Right: `report/figures/pipeline_stages_142.png`, cropped to the Pipeline A, B and C
  mask columns for image 142.

## Speaker notes (timing: 1 min 30 s)

- **0:00--0:25:** I measured intensity and illumination using masks on the 311 development
  images at the same quarter scale as the pipeline. Cracks occupy only 1.16 percent of a
  typical image, but every mask shows a darker crack than background. This supports the
  dark-pixel baseline, while the overlapping histograms show why no single intensity rule
  separates every pixel.
- **0:25--0:50:** Illumination changes across a photograph. The median blurred-background
  span is 76 gray levels, and image 142 reaches 182. On the right, Pipeline A uses one
  global cutoff and keeps the crack, but marks the dark lower-right corner as foreground.
  Its IoU is 0.146. Pipeline B's local threshold follows the changing background and
  reaches 0.523.
- **0:50--1:15:** I implemented and tested point transforms, equalisation, three smoothing
  filters, and Laplacian and gradient sharpening. Our NumPy histogram equalisation and
  Laplacian match OpenCV, and the hand-worked examples and border rules are in the tests.
- **1:15--1:30:** The ablation changes only Pipeline B's enhancement stage. Gaussian 3 x 3
  reaches 0.5794 IoU and beats no enhancement on 290 images. Gamma sometimes helps a dark
  image, but equalisation and contrast stretching turn surface texture into false cracks.
  We retain Gaussian smoothing and let the local threshold handle illumination.
