# Demo

Gradio demo built on `src/run_pipeline.py`:

```bash
python -m app.app      # prints a local URL; open it in a browser
```

Upload a concrete photo, or pick one of the examples, to see:

- the photo with the crack mask in red and the bounding boxes in yellow;
- the image after every stage of `configs/final.yaml`;
- the crack count, the crack area, the bounding boxes and the decision;
- the time of every step.

A photo with a long side of at least 3000 px is processed at the evaluation's 1/4 scale.
A smaller photo is resized so its long side is 1008 px. The examples and their licences
are listed in `examples/SOURCES.md`.

## Walkthrough for Canvas (about 2 minutes)

1. Start the demo with `python -m app.app` and open the local URL.
2. Pick `dev_530_best.jpg`. The crack is found as one component (area 2.03 %,
   decision "inspect"; IoU 0.9355 against its mask; 0.9351
   in the evaluation, from the original photo). Scroll through the stage gallery:
   the mean and Gaussian filters smooth the texture, the adaptive threshold keeps the dark
   crack, and closing with small-object removal cleans the speckle.
3. Pick `test_328_failure.jpg`, the failure case from #49. The hairline crack is only a
   few gray levels darker than the concrete. The threshold keeps short pieces, and
   small-object removal deletes most of them. Three fragments remain (0.0256 %), so the
   decision is "no action": a missed crack.
4. Pick `unseen_concrete_cracked.jpg`, a photo that is not from the dataset. The crack
   is found, but the dark gaps between the aggregate stones also pass the threshold
   (216 components, 3.33 %).
5. Pick `unseen_retaining_wall.jpg`. Block joints, shadows and gravel are marked as
   crack (12.9 %). The pipeline was tuned on close-up photos of plain concrete, so it
   does not separate a crack from other dark lines.
6. Point to the timing table: about 0.1–0.2 s for the stages at the working size. On
   the development set, a full run from the file takes 0.34 s on average, and 0.22 s of
   that is decoding and resizing the 12-megapixel photo.
