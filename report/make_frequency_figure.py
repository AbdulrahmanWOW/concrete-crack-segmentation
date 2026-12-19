"""Make report Fig. 2 of the restoration and frequency section (#56), dev split only.

Top row: centred log-magnitude spectra of three development images. Bottom row: the
same crack after an ideal and a Butterworth low-pass at one cutoff, zoomed, and an
intensity profile across the crack that shows the ideal filter's ripples (Gibbs
ringing). This is a picture of the filters, not an experiment, so no run is logged.

    python -m report.make_frequency_figure
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.data import load_image, load_mask, read_split  # noqa: E402
from src.frequency import centred_spectrum, low_pass  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "splits" / "dev.txt"
OUTPUT = ROOT / "report" / "figures" / "04_frequency_spectra_ringing.png"
SCALE = 0.25
SPECTRUM_IMAGES = ("011", "258", "591")
RINGING_IMAGE = "011"
CUTOFF = 0.0995  # 0.5 x the cutoff matching the spatial 3 x 3 Gaussian (Table 2)
HALF = 40  # half-width in pixels of the zoom and of the profile


def crack_centre(mask: np.ndarray) -> tuple[int, int]:
    """Return the crack pixel closest to the centre of the crack's bounding box."""
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        raise ValueError("the mask has no crack pixels")
    centre_row = (rows.min() + rows.max()) / 2
    centre_col = (cols.min() + cols.max()) / 2
    nearest = np.argmin((rows - centre_row) ** 2 + (cols - centre_col) ** 2)
    row = int(np.clip(rows[nearest], HALF, mask.shape[0] - HALF - 1))
    col = int(np.clip(cols[nearest], HALF, mask.shape[1] - HALF - 1))
    return row, col


def main() -> None:
    """Draw the figure from development images only."""
    pairs = {Path(image).stem: (image, mask)
             for image, mask in read_split(MANIFEST, data_root=ROOT)}
    figure, axes = plt.subplots(2, 3, figsize=(7.2, 4.8), constrained_layout=True)

    for axis, name in zip(axes[0], SPECTRUM_IMAGES):
        image = load_image(pairs[name][0], scale=SCALE)
        axis.imshow(centred_spectrum(image), cmap="magma")
        axis.set_title(f"spectrum of {name}", fontsize=9)
        axis.axis("off")

    image = load_image(pairs[RINGING_IMAGE][0], scale=SCALE)
    mask = load_mask(pairs[RINGING_IMAGE][1], scale=SCALE)
    row, col = crack_centre(mask)
    window = (slice(row - HALF, row + HALF + 1), slice(col - HALF, col + HALF + 1))
    ideal = low_pass(image, "ideal", CUTOFF)
    butterworth = low_pass(image, "butterworth", CUTOFF, order=2)
    for axis, result, label in ((axes[1, 0], ideal, "ideal"),
                                (axes[1, 1], butterworth, "Butterworth n = 2")):
        axis.imshow(np.clip(result[window], 0, 255), cmap="gray", vmin=0, vmax=255)
        axis.axhline(HALF, color="#e45756", linewidth=0.8)
        axis.set_title(f"{RINGING_IMAGE}: {label}, D0 = {CUTOFF}", fontsize=9)
        axis.axis("off")

    offsets = np.arange(-HALF, HALF + 1)
    profile = axes[1, 2]
    profile.plot(offsets, image[row, window[1]], color="#999999", linewidth=1.0,
                 label="input")
    profile.plot(offsets, ideal[row, window[1]], color="#e45756", linewidth=1.2,
                 label="ideal")
    profile.plot(offsets, butterworth[row, window[1]], color="#4c78a8", linewidth=1.2,
                 label="Butterworth")
    profile.set(xlabel="pixels from crack", ylabel="gray value")
    profile.set_title(f"{RINGING_IMAGE}: profile on the red line", fontsize=9)
    profile.legend(fontsize=7)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT, dpi=180)
    plt.close(figure)
    print(OUTPUT)


if __name__ == "__main__":
    main()
