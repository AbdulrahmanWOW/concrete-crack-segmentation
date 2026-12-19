"""Gradio demo of the final crack pipeline (#52, spec 6.3).

Upload a concrete photo to see the image after every stage, the crack mask over the
photo, the measurements, the decision and the time of every step. Everything runs
through :func:`src.run_pipeline.run_pipeline`, the same code as the command line.

    python -m app.app            # then open the printed local URL
"""

from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # allow `python app/app.py` as well as `-m app.app`
    sys.path.insert(0, str(ROOT))

from src.run_pipeline import load_rgb, overlay, run_pipeline  # noqa: E402

EXAMPLES = ROOT / "app" / "examples"
EXAMPLE_FILES = [
    "unseen_concrete_cracked.jpg",   # not from the dataset (public domain)
    "unseen_retaining_wall.jpg",     # not from the dataset (CC0), a busy scene
    "test_328_failure.jpg",          # worst test image of the final pipeline (#49)
    "dev_530_best.jpg",              # best development image of the final pipeline
]
STAGE_NAMES = {"input": "input (gray, working size)"}


def _display(image: np.ndarray, key: str) -> np.ndarray:
    """Gray stages as they are; 0/1 masks stretched to 0/255 so they are visible."""
    if key.endswith(("_segment", "_refine")):
        return (image * 255).astype(np.uint8)
    return image


def analyse(path: str | None):
    """Run the pipeline on an uploaded file and build every output of the demo."""
    if not path:
        raise gr.Error("Upload a photo or pick an example first.")
    result = run_pipeline(path)
    rgb = load_rgb(path, result.mask.shape)
    picture = overlay(rgb, result.mask, result.bounding_boxes)
    gallery = [(_display(step.image, step.key), STAGE_NAMES.get(step.key, step.label))
               for step in result.stages]
    verdict = ("**Inspect**: crack area above the threshold" if result.decision == "inspect"
               else "**No action**: crack area at or below the threshold")
    measurements = (
        f"{verdict}\n\n"
        f"- Cracks (8-connected components): **{result.crack_count}**\n"
        f"- Crack area: **{result.crack_area_percent:.3f} %** of the image\n"
        f"- Working size: {result.gray.shape[1]} × {result.gray.shape[0]} px "
        f"(scale {result.scale:.3f})\n"
        f"- Bounding boxes (x, y, width, height), largest first: "
        f"{_largest_boxes(result.bounding_boxes)}"
    )
    timing = pd.DataFrame(
        [{"step": key, "milliseconds": round(seconds * 1000, 1)}
         for key, seconds in result.seconds.items()]
    )
    return picture, gallery, measurements, timing


def _largest_boxes(boxes: list[tuple[int, int, int, int]], limit: int = 5) -> str:
    """The largest boxes by area, as text; the rest only counted."""
    if not boxes:
        return "none"
    ordered = sorted(boxes, key=lambda box: box[2] * box[3], reverse=True)
    text = ", ".join(str(box) for box in ordered[:limit])
    return text + (f" and {len(boxes) - limit} more" if len(boxes) > limit else "")


def build_demo() -> gr.Blocks:
    """The Gradio interface (not launched)."""
    with gr.Blocks(title="Concrete crack segmentation") as demo:
        gr.Markdown(
            "# Concrete crack segmentation\n"
            "Classical pipeline (CSE281): 3×3 mean, Gaussian 3×3, adaptive mean "
            "threshold (block 151, C 30), closing and removal of objects under 32 px. "
            "Decision: **inspect** if the crack area is above 0.05 %."
        )
        with gr.Row():
            upload = gr.Image(type="filepath", label="Concrete photo")
            result = gr.Image(label="Crack mask (red) and bounding boxes (yellow)")
        run = gr.Button("Find cracks", variant="primary")
        with gr.Row():
            measurements = gr.Markdown()
            timing = gr.Dataframe(label="Time per step", interactive=False)
        stages = gr.Gallery(label="Image after every stage", columns=5, height="auto")
        examples = [str(EXAMPLES / name) for name in EXAMPLE_FILES
                    if (EXAMPLES / name).is_file()]
        if examples:
            gr.Examples(examples=examples, inputs=upload,
                        label="Examples (see app/examples/SOURCES.md)")
        outputs = [result, stages, measurements, timing]
        run.click(analyse, inputs=upload, outputs=outputs)
        upload.upload(analyse, inputs=upload, outputs=outputs)
    return demo


if __name__ == "__main__":
    build_demo().launch()
