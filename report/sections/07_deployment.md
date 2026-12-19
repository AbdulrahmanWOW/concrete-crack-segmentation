# 6 Deployment: runnable pipeline and demo (Rahma Hamdy)

**Entry point.** `python -m src.run_pipeline photo.jpg` runs the frozen final pipeline on
one raw photo and prints JSON; the demo and the tests call the same `run_pipeline(path)`.
The photo is loaded with `src.data` (EXIF orientation honoured). A photo with a long side
of at least 3000 px gets the evaluation's 1/4 scale, so a dataset photo gives exactly its
evaluated mask; a smaller one is resized to a 1008-px long side. The result holds the
mask, every stage image, the crack count, area, bounding boxes, the decision and the time
of every step.

**Demo.** `python -m app.app` starts a Gradio page that shows, for an uploaded photo, the
overlay, every stage, the measurements, the decision and the timing. Its examples are the
failure case 328, the best development image 530, and two unseen photos from Wikimedia
Commons (public domain and CC0; Fig. 4). A public copy runs in the browser on Hugging Face Spaces
(HazemOraby/concrete-crack-segmentation). It loads the same
`src/run_pipeline.py` and `configs/final.yaml` from tag v1.0 with Pyodide, and gives the
same masks and measurements as the local run (530: 2.034 %; 328: 0.026 %).

**Timing.** On all 311 development images read from their files (laptop CPU, Intel
i7-7820HQ), a run takes 0.335 s on average. Loading and resizing the 12-megapixel JPEG
takes 0.219 s of that; denoise takes 0.048 s, enhance 0.049 s, segment 0.003 s, refine
0.010 s and the measurement 0.006 s.

**Unseen photos.** On exposed-aggregate concrete the crack is found, but the dark gaps
between stones pass the threshold too (216 components, 3.3 %). On a block wall, joints,
shadows and gravel are marked (12.9 %). The pipeline separates dark from light locally,
not a crack from other dark lines, so it needs close-ups of plain concrete like the
dataset's.

*Fig. 4.* Demo results: two unseen photos (exposed-aggregate concrete, block wall), the
failure case 328 and the best development image 530 (IoU 0.935), with the crack mask
in red and the bounding boxes in yellow (`report/figures/07_demo_examples.jpg`).
