"""Assemble report/slides/*.md into the 10-minute pitch, report/slides.pdf (#51).

Every member writes their slide in ``report/slides/<name>.md``: a ``# Slide: <topic>
(<speaker>, ...)`` heading, an ``## On the slide`` part with a ``**Title:**`` line,
the bullets and the figures (``report/figures/...`` paths), and ``## Speaker notes``.
This script puts the slides in the talk order of :data:`TALK`, adds a cover, the
speaker and time window on every slide and a timing plan at the end, writes
``report/build/slides.html`` and prints it to ``report/slides.pdf`` with Chrome or Edge.
Speaker notes stay in the Markdown files.

    python report/build_slides.py            # HTML and PDF
    python report/build_slides.py --html     # HTML only

Needs ``mistune`` and Pillow (crops) and Chrome or Edge, like ``report/build.py``.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import re
import subprocess
from pathlib import Path

import mistune
from PIL import Image

from build import AUTHORS, AFFILIATION, BUILD, REPORT, ROOT, TITLE, browser

SLIDES = REPORT / "slides"
# (file, slide number in that file, start, end): the talk order and its timing plan
TALK: list[tuple[str, int, str, str]] = [
    ("abdulrahman.md", 1, "0:00", "0:45"),
    ("hazem.md", 1, "0:45", "2:15"),
    ("fares.md", 1, "2:15", "3:45"),
    ("fatma.md", 1, "3:45", "5:15"),
    ("nour.md", 1, "5:15", "6:45"),
    ("abdulrahman.md", 2, "6:45", "7:45"),
    ("rahma.md", 1, "7:45", "9:15"),
    ("abdulrahman.md", 3, "9:15", "9:40"),
]
# Crops (left, top, right, bottom as fractions) for figures that need only one part; a
# list of rows of boxes cuts tiles out of the figure and lays them out in that grid.
TILE5 = [(i / 5, 0.0, (i + 1) / 5, 0.5) for i in range(5)]        # top row, 5 tiles
STAGES = [(i / 6, 0.0, (i + 1) / 6, 0.26) for i in range(6)]      # first row, 6 tiles
CROPS = {
    # source, truth, 1/1 / 1/2, 1/4, 1/8
    "04_resolution_gray_levels.jpg": [TILE5[:3], TILE5[3:] + [(0.0, 0.5, 0.2, 1.0)]],
    "pipeline_stages_142.png": (0.0, 0.0, 0.80, 1.0),               # drop the histograms
    "06_failure_stages.jpg": [STAGES[:3], STAGES[3:]],              # image 328, 2 x 3
    "06_test_examples.jpg": (0.0, 0.0, 1.0, 0.285),                 # the best image, 290
}
# Full names for the footers (some slide headings give a first name only).
SPEAKERS = {"abdulrahman.md": "Abdulrahman Alseady", "hazem.md": "Hazem Oraby",
            "fares.md": "Fares Abdullatif", "fatma.md": "Fatma Fathy",
            "nour.md": "Nour Eldeen Mohamed", "rahma.md": "Rahma Hamdy"}
FIGURE = re.compile(r"`(report/figures/[\w./-]+\.(?:png|jpg|jpeg))`")


def parse(path: Path) -> list[dict]:
    """The slides of one Markdown file: speaker, topic, title, bullets and figures."""
    slides = []
    for block in re.split(r"^# Slide:", path.read_text(encoding="utf-8"), flags=re.M)[1:]:
        heading, _, rest = block.partition("\n")
        topic, _, who = heading.partition("(")
        on_slide = re.split(r"^## Speaker notes", rest.split("## On the slide", 1)[1],
                            flags=re.M)[0]
        title = re.search(r"^\*\*Title:\*\*\s*(.+)$", on_slide, re.M).group(1).strip()
        body = re.split(r"^\*\*Figures?( on slide)?[:*]", on_slide, maxsplit=1,
                        flags=re.M)[0]
        figure_part = on_slide[len(body):]
        bullets = re.sub(r"^\*\*Title:\*\*.*$", "", body, flags=re.M).strip()
        slides.append({
            "topic": topic.strip(),
            "speaker": SPEAKERS.get(path.name, who.split(",")[0].strip(" )")),
            "title": title,
            "bullets": bullets,
            "figures": FIGURE.findall(figure_part),
        })
    return slides


def _cut(image: Image.Image, box: tuple[float, float, float, float]) -> Image.Image:
    """The part of ``image`` inside ``box`` (fractions of the width and height)."""
    width, height = image.size
    return image.crop((round(box[0] * width), round(box[1] * height),
                       round(box[2] * width), round(box[3] * height)))


def image_uri(relative: str) -> str:
    """The figure as a data URI, cropped as in :data:`CROPS`."""
    path = ROOT / relative
    image = Image.open(path)
    crop = CROPS.get(path.name)
    if isinstance(crop, tuple):
        image = _cut(image, crop)
    elif crop:
        rows = [[_cut(image, box) for box in row] for row in crop]
        tile_w, tile_h = rows[0][0].size
        grid = Image.new(image.mode, (tile_w * max(map(len, rows)), tile_h * len(rows)),
                         "white")
        for r, row in enumerate(rows):
            for c, tile in enumerate(row):
                grid.paste(tile.resize((tile_w, tile_h)), (c * tile_w, r * tile_h))
        image = grid
    buffer = io.BytesIO()
    if path.suffix.lower() == ".png":
        image.save(buffer, "PNG")
        kind = "png"
    else:
        image.convert("RGB").save(buffer, "JPEG", quality=90)
        kind = "jpeg"
    return f"data:image/{kind};base64,{base64.b64encode(buffer.getvalue()).decode()}"


def slide_html(slide: dict, start: str, end: str, number: int) -> str:
    """One slide: title, bullets left, figures right, speaker and time in the footer."""
    figures = "".join(f'<img src="{image_uri(f)}">' for f in slide["figures"])
    layout = "split" if figures else "full"
    title = re.sub(r"^<p>|</p>$", "", mistune.html(slide["title"]).strip())
    return (f'<section class="slide {layout}"><h1>{title}</h1>'
            f'<div class="body"><div class="text">{mistune.html(slide["bullets"])}</div>'
            + (f'<div class="figs">{figures}</div>' if figures else "")
            + f'</div><footer><span>{html.escape(slide["speaker"])} · '
            f'{html.escape(slide["topic"])}</span><span>{start}–{end}</span>'
            f"<span>{number}</span></footer></section>")


def cover() -> str:
    """The title slide."""
    return (f'<section class="slide cover"><h1>{TITLE}</h1>'
            f'<p class="authors">{AUTHORS}</p><p class="affiliation">{AFFILIATION}</p>'
            '<p class="repo">github.com/AbdulrahmanWOW/concrete-crack-segmentation</p>'
            "</section>")


def timing_plan(rows: list[tuple[str, str, str, str]]) -> str:
    """The timing plan as the last slide (backup, not presented)."""
    body = "".join(f"<tr><td>{s}–{e}</td><td>{html.escape(w)}</td>"
                   f"<td>{html.escape(t)}</td></tr>" for s, e, w, t in rows)
    return ('<section class="slide full"><h1>Timing plan (10 minutes)</h1>'
            '<div class="body"><div class="text"><table class="plan"><tr><th>Time</th>'
            f"<th>Speaker</th><th>Slide</th></tr>{body}</table>"
            "<p>9:40–10:00: buffer and questions. Speaker notes for every slide are in "
            "<code>report/slides/&lt;name&gt;.md</code>.</p></div></div></section>")


CSS = """
@page { size: 13.333in 7.5in; margin: 0; }
* { box-sizing: border-box; }
body { margin: 0; font-family: "Segoe UI", Arial, sans-serif; color: #1b1b1b; }
.slide { width: 13.333in; height: 7.5in; padding: 0.45in 0.6in 0.55in; position: relative;
         page-break-after: always; overflow: hidden; display: flex;
         flex-direction: column; }
.slide h1 { font-size: 28pt; margin: 0 0 0.2in; color: #1f4e79; font-weight: 600; }
.body { flex: 1; display: flex; gap: 0.35in; min-height: 0; }
.split .text { flex: 0 0 52%; }
.full .text { flex: 1; font-size: 19pt; }
.text { font-size: 14.5pt; line-height: 1.3; }
.text ul { margin: 0; padding-left: 1.1em; }
.text li { margin-bottom: 0.09in; }
.text li ul { margin-top: 0.04in; }
.text code { font-size: 0.85em; }
.figs { flex: 1; display: flex; flex-direction: column; gap: 0.12in; min-height: 0;
        justify-content: center; }
.figs img { width: 100%; min-height: 0; flex: 1 1 0; object-fit: contain; }
footer { position: absolute; left: 0.6in; right: 0.6in; bottom: 0.2in; display: flex;
         justify-content: space-between; font-size: 10.5pt; color: #666;
         border-top: 1px solid #ccc; padding-top: 0.06in; }
.cover { justify-content: center; text-align: center; }
.cover h1 { font-size: 38pt; }
.cover .authors { font-size: 18pt; margin: 0.15in 0; }
.cover .affiliation, .cover .repo { font-size: 14pt; color: #555; margin: 0.05in 0; }
table.plan { border-collapse: collapse; font-size: 15pt; margin-bottom: 0.2in; }
table.plan td, table.plan th { border-bottom: 1px solid #ccc; padding: 4pt 18pt 4pt 0;
                               text-align: left; }
"""


def main() -> None:
    """Build report/build/slides.html and report/slides.pdf."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--html", action="store_true", help="write the HTML only")
    args = parser.parse_args()
    parsed = {name: parse(SLIDES / name) for name in {row[0] for row in TALK}}
    pages, plan = [cover()], []
    for number, (name, index, start, end) in enumerate(TALK, start=2):
        slide = parsed[name][index - 1]
        pages.append(slide_html(slide, start, end, number))
        plan.append((start, end, slide["speaker"], slide["title"]))
    pages.append(timing_plan(plan))
    BUILD.mkdir(exist_ok=True)
    out_html = BUILD / "slides.html"
    out_html.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{TITLE}"
                        f"</title><style>{CSS}</style></head><body>{''.join(pages)}"
                        "</body></html>", encoding="utf-8")
    print(f"Wrote {out_html.relative_to(ROOT)}")
    if args.html:
        return
    out_pdf = REPORT / "slides.pdf"
    subprocess.run([browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out_pdf}", out_html.resolve().as_uri()],
                   check=True, capture_output=True)
    print(f"Wrote {out_pdf.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
