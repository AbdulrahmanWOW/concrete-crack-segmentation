"""Assemble report/sections/*.md into the IEEE-style report PDF (#51).

Each member writes one Markdown file in ``report/sections/`` (spec 6.2 order below).
This script

1. reads the files in :data:`ORDER` and gives each its heading and level;
2. numbers figures and tables across the whole report: in a section, ``*Fig. k.*`` and
   ``*Table k.*`` captions are numbered from 1, and every ``Fig. k`` / ``Table k`` in that
   section's text is rewritten to the report-wide number;
3. replaces ``<!-- include: file.md -->`` with that section file (generated tables);
4. puts the image named in a figure caption (```report/figures/<file>```) above it;
   ``{wide}`` in a caption spans both columns, ``{small}`` shrinks the image;
5. converts the result to two-column HTML (``report/build/report.html``) and prints it to
   ``report/report.pdf`` with headless Chrome or Edge.

Missing sections are shown as a highlighted placeholder, so the draft builds at any time.
It needs ``mistune`` (``pip install mistune``) and Chrome or Edge; nothing else.

    python report/build.py            # HTML and PDF
    python report/build.py --html     # HTML only
"""
from __future__ import annotations

import argparse
import base64
import html
import re
import shutil
import subprocess
import sys
from pathlib import Path

import mistune

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent
SECTIONS = REPORT / "sections"
BUILD = REPORT / "build"
TITLE = "Classical Segmentation of Cracks in Concrete Photographs"
AUTHORS = ("Abdulrahman Alseady, Hazem Oraby, Fares Abdullatif, Fatma Fathy, "
           "Nour Eldeen Mohamed, Rahma Hamdy")
AFFILIATION = ("CSE281 Digital Image Processing, Faculty of Computer Science and "
               "Engineering, Alamein International University")
# (file in report/sections, heading shown in the report, heading level)
ORDER: list[tuple[str, str, int]] = [
    ("01_abstract.md", "", 0),
    ("02_introduction.md", "Introduction and problem statement", 1),
    ("03_dataset.md", "Dataset and image analysis", 1),
    ("", "Methodology", 1),
    ("04_data_preparation_and_baselines.md", "Data preparation and baselines", 2),
    ("04_enhancement.md", "Enhancement", 2),
    ("04_restoration_and_frequency.md", "Restoration and frequency-domain filtering", 2),
    ("04_segmentation.md", "Segmentation", 2),
    ("04_morphology_and_measurement.md", "Morphology and measurement", 2),
    ("04_pipelines.md", "Pipelines A, B, C and the final pipeline", 2),
    ("05_experiments.md", "Experiments: tuning and ablations", 1),
    ("06_results.md", "Results on the test set", 1),
    ("06_failure_analysis.md", "Failure analysis", 2),
    ("07_deployment.md", "Deployment: runnable pipeline and demo", 1),
    ("08_limitations.md", "Limitations, ethical considerations and future work", 1),
    ("09_contributions.md", "Team contributions", 1),
    ("10_references.md", "References", 1),
]
CAPTION = re.compile(r"^\*(Fig|Table)\.? (\d+)\.\*", re.MULTILINE)
REFERENCE = re.compile(r"\b(?:(?P<fig>Fig)\. |Table )(?P<n>\d+)\b")
INCLUDE = re.compile(r"^<!-- include: ([\w.-]+) -->$", re.MULTILINE)
FIGURE_PATH = re.compile(r"`?(report/figures/[\w./-]+\.(?:png|jpg|jpeg))`?")


def number_captions(text: str, counters: dict[str, int]) -> str:
    """Renumber ``Fig. k`` and ``Table k`` in one section to report-wide numbers."""
    mapping: dict[tuple[str, str], int] = {}
    for kind, local in CAPTION.findall(text):
        if (kind, local) not in mapping:
            counters[kind] += 1
            mapping[(kind, local)] = counters[kind]

    def replace(match: re.Match) -> str:
        kind = "Fig" if match.group("fig") else "Table"
        number = mapping.get((kind, match.group("n")))
        if number is None:
            return match.group(0)
        return f"Fig. {number}" if kind == "Fig" else f"Table {number}"

    return REFERENCE.sub(replace, text)


def _data_uri(path: Path) -> str:
    kind = "png" if path.suffix.lower() == ".png" else "jpeg"
    return f"data:image/{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"


def embed_figures(text: str) -> str:
    """Put the image named in each figure caption above the caption.

    A table caption marked ``{wide}`` and the table after it span both columns.
    """
    out = []
    blocks = re.split(r"\n\s*\n", text)
    while blocks:
        block = blocks.pop(0)
        if block.lstrip().startswith("*Table") and "{wide}" in block and blocks:
            inner = mistune.html(block.replace("{wide}", "").strip() + "\n\n" + blocks.pop(0))
            out.append(f'<div class="wide">{inner}</div>')
            continue
        match = FIGURE_PATH.search(block) if block.lstrip().startswith("*Fig.") else None
        if match and (ROOT / match.group(1)).is_file():
            wide = " wide" if "{wide}" in block else ""
            wide += " small" if "{small}" in block else ""
            block = block.replace("{wide}", "").replace("{small}", "")
            image = _data_uri(ROOT / match.group(1))
            caption = mistune.html(block.strip()).strip()
            out.append(f'<figure class="fig{wide}"><img src="{image}">'
                       f"<figcaption>{caption}</figcaption></figure>")
        else:
            out.append(block)
    return "\n\n".join(out)


def include_files(text: str) -> str:
    """Replace ``<!-- include: name.md -->`` with that file from report/sections."""
    def read(match: re.Match) -> str:
        included = (SECTIONS / match.group(1)).read_text(encoding="utf-8")
        return re.sub(r"<!--.*?-->\s*", "", included, flags=re.DOTALL).strip()

    return INCLUDE.sub(read, text)


def strip_heading(text: str) -> str:
    """Drop the file's own top heading: the build sets headings from ORDER."""
    return re.sub(r"\A\s*#[^\n]*\n", "", text)


def assemble() -> tuple[str, list[str]]:
    """Return the report body as HTML and the list of missing section files."""
    counters = {"Fig": 0, "Table": 0}
    numbers = [0, 0, 0]
    parts, missing = [], []
    for name, heading, level in ORDER:
        if level:
            numbers[level - 1] += 1
            numbers[level:] = [0] * (len(numbers) - level)
            label = ".".join(str(n) for n in numbers[:level])
            tag = f"h{level + 1}"
            parts.append(f'<{tag}><span class="num">{label}</span> {html.escape(heading)}'
                         f"</{tag}>")
        if not name:
            continue
        path = SECTIONS / name
        if not path.is_file():
            missing.append(name)
            parts.append(f'<p class="missing">Missing: report/sections/{name}</p>')
            continue
        text = include_files(strip_heading(path.read_text(encoding="utf-8")))
        text = number_captions(text, counters)
        text = embed_figures(text)
        body = mistune.html(text)
        if level == 0:
            body = f'<div class="abstract">{body}</div>'
        parts.append(body)
    return "\n".join(parts), missing


def page(body: str) -> str:
    """Wrap the body in the HTML page with the report stylesheet."""
    css = (REPORT / "style.css").read_text(encoding="utf-8")
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{TITLE}</title>"
            f"<style>{css}</style></head><body>"
            f"<header><h1>{TITLE}</h1><p class='authors'>{AUTHORS}</p>"
            f"<p class='affiliation'>{AFFILIATION}</p></header>"
            f"<main>{body}</main></body></html>")


def browser() -> str:
    """Path of Chrome or Edge for printing to PDF."""
    for name in ("chrome", "google-chrome", "chromium", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    for candidate in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                      r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                      "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"):
        if Path(candidate).is_file():
            return candidate
    sys.exit("Chrome or Edge is needed to print the PDF; use --html for the HTML only.")


def main() -> None:
    """Build report/build/report.html and report/report.pdf."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--html", action="store_true", help="write the HTML only")
    args = parser.parse_args()
    BUILD.mkdir(exist_ok=True)
    body, missing = assemble()
    out_html = BUILD / "report.html"
    out_html.write_text(page(body), encoding="utf-8")
    print(f"Wrote {out_html.relative_to(ROOT)}")
    if missing:
        print("Missing sections: " + ", ".join(missing))
    if args.html:
        return
    out_pdf = REPORT / "report.pdf"
    subprocess.run([browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out_pdf}", out_html.resolve().as_uri()],
                   check=True, capture_output=True)
    print(f"Wrote {out_pdf.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
