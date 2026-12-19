# 3.6 Pipelines A, B, C and the final pipeline (Abdulrahman)

The operators of Sections 3.2–3.5 are joined into pipelines by `src/pipeline.py`. A
pipeline is an ordered list of stages (`denoise`, `enhance`, `segment`, `refine`) read
from a YAML file in `configs/`, which holds every method, every parameter and a one-line
reason for each. Every stage takes and returns a 2-D `uint8` array of the same size
(Fig. 1): grayscale 0–255 until `segment`, a binary mask {0, 1} after it. The run
records the time of each stage, and the shared measurement function adds the crack area,
the connected segments, their bounding boxes and the decision.

The three pipelines required by the specification add one idea each (Table 1):

- **A, enhancement + global threshold:** a 3×3 Gaussian (σ 0.8), then crack = gray ≤ 127.
- **B, A + noise removal + local threshold:** a 3×3 median, the same Gaussian, then the
  adaptive mean threshold (crack = gray < local mean over 151×151 pixels − 30). The local
  mean follows the uneven illumination that defeats one global threshold.
- **C, B + morphology:** closing [6] with a 5-pixel ellipse joins crack pieces, and removing
  objects under 32 pixels clears the specks the local threshold leaves in textured
  concrete.
- **Final:** C with the median replaced by a 3×3 mean, the one change that passed the
  selection rule in Section 4 (Fig. 1).

The parameters of A, B and C were chosen by scoring 100 whole pipelines on all 311
development images (`src.pipeline_study`), because settings tuned one stage at a time
interact once the stages are chained; every chosen value lies inside its grid. Each step
adds accuracy and lowers the spread across images: B raises the worst development image
from 0.014 to 0.177 IoU, and the final pipeline brings the hardest image, 030, back above
the decision threshold (its predicted crack area is 0.087 %, against *T* = 0.05 %).

*Table 1.* The pipelines on the 311 development images: mean IoU ± std over images,
mean Dice, and time per image without loading.

| Pipeline | IoU | Dice | Time |
|---|---|---|---|
| Trivial: gray ≤ 127 | 0.449 ± 0.185 | 0.593 | 0.0003 s |
| Otsu + 3×3 opening | 0.063 ± 0.135 | 0.099 | 0.001 s |
| A | 0.462 ± 0.193 | 0.603 | 0.044 s |
| B | 0.579 ± 0.127 | 0.725 | 0.143 s |
| C | 0.601 ± 0.141 | 0.739 | 0.158 s |
| **Final** | **0.621 ± 0.133** | **0.757** | 0.107 s |

*Fig. 1.* {wide} The final pipeline (`configs/final.yaml`), with the data type and range
on every arrow (`report/figures/final_block_diagram.png`).
