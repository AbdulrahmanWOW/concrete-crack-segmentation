"""Build the team contributions table (spec 4 and 6.2) from the repository itself (#51).

For every member it counts, from ``git``:

- commits on the current branch (merge commits excluded), and the commits of others that
  name them as co-author (``Co-authored-by`` trailer);
- lines of ``src/`` they last changed (``git blame -C -C -M``, which follows lines that
  were moved or copied between files, so moving a file does not take its authorship),
  and the files with most of them;
- the NumPy implementations they wrote: functions whose name ends in ``_numpy`` plus the
  from-scratch versions of OpenCV operations named in ``FROM_SCRATCH`` (each tested
  against OpenCV), by the author of their ``def`` line;

and, from ``experiments/log.csv``, the runs they logged and the studies (``stage``).
Writes ``report/sections/09_contributions_table.md``; the text around it is written by
hand in ``09_contributions.md``.

    python report/contributions.py
"""
from __future__ import annotations

import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "report" / "sections" / "09_contributions_table.md"
# member: (work package, pattern matching their git author names and log.csv authors)
MEMBERS = {
    "Abdulrahman Alseady": ("Tech lead: problem, integration, pipelines, final selection",
                            r"abdulrahman|AbdulrahmanWOW"),
    "Hazem Oraby": ("Data and baselines: loading, split, degradation, metrics",
                    r"hazem"),
    "Fares Abdullatif": ("Enhancement: histograms, point operations, smoothing",
                         r"fares"),
    "Fatma Fathy": ("Restoration and frequency: noise models, filters, DFT",
                    r"fatemah|fatma"),
    "Nour Eldeen Mohamed": ("Segmentation: edges, thresholds, line masks",
                            r"nour"),
    "Rahma Hamdy": ("Morphology, measurement, failure analysis, demo",
                    r"rahma"),
}
CO_AUTHOR = re.compile(r"^Co-authored-by: ([^<]+)<", re.MULTILINE | re.IGNORECASE)
NUMPY_DEF = re.compile(r"^def ([a-z0-9_]*_numpy)\(", re.MULTILINE)
# From-scratch NumPy versions of OpenCV operations whose names do not end in ``_numpy``.
FROM_SCRATCH = {
    "ops.py": ("correlate2d", "conv2d"),          # cv2.filter2D
    "data.py": ("bgr_to_gray", "area_downscale"),  # cv2.cvtColor, cv2.resize(INTER_AREA)
}


def member_of(name: str) -> str | None:
    """Return the member whose pattern matches a git or log author name."""
    for member, (_, pattern) in MEMBERS.items():
        if re.search(pattern, name, re.IGNORECASE):
            return member
    return None


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout


def commits() -> tuple[Counter, Counter]:
    """Non-merge commits per member, and commits by others that name them as co-author."""
    own, coauthored = Counter(), Counter()
    log = _git("log", "--no-merges", "--format=%an%x1f%b%x1e")
    for entry in log.split("\x1e"):
        name, _, body = entry.lstrip("\n").partition("\x1f")  # \x1f counts as whitespace
        if not name:
            continue
        author = member_of(name)
        own[author] += 1
        for co in CO_AUTHOR.findall(body):
            member = member_of(co)
            if member and member != author:
                coauthored[member] += 1
    return own, coauthored


def blame(path: Path) -> list[str]:
    """Author of every line of ``path``."""
    out = _git("blame", "-C", "-C", "-M", "--line-porcelain", str(path.relative_to(ROOT)))
    return [line[7:] for line in out.splitlines() if line.startswith("author ")]


def source_lines() -> tuple[dict[str, Counter], dict[str, list[str]]]:
    """Lines of src/ per member and file, and each member's NumPy implementations."""
    lines: dict[str, Counter] = defaultdict(Counter)
    numpy: dict[str, list[str]] = defaultdict(list)
    for path in sorted((ROOT / "src").glob("*.py")):
        authors = blame(path)
        for author in authors:
            lines[member_of(author)][path.name] += 1
        text = path.read_text(encoding="utf-8")
        names = NUMPY_DEF.findall(text)
        names += [n for n in FROM_SCRATCH.get(path.name, ())
                  if re.search(rf"^def {n}\(", text, re.M)]
        for name in names:
            line = text[: re.search(rf"^def {name}\(", text, re.M).start()].count("\n")
            numpy[member_of(authors[line])].append(name)
    return lines, numpy


def experiments() -> tuple[Counter, dict[str, list[str]]]:
    """Logged runs per member and the studies (stages) they ran."""
    log = pd.read_csv(ROOT / "experiments" / "log.csv")
    log["member"] = log["author"].astype(str).map(member_of)
    runs = Counter(log.groupby("member")["run_id"].nunique().to_dict())
    stages = {member: sorted(group["stage"].unique())
              for member, group in log.groupby("member")}
    return runs, stages


def table() -> str:
    """The contributions table in Markdown."""
    n_commits, n_coauthored = commits()
    lines, numpy = source_lines()
    runs, stages = experiments()
    rows = ["| Member | Work package | Commits | Main files in `src/` (lines) | "
            "NumPy implementations | Runs logged: studies |",
            "|---|---|---|---|---|---|"]
    for member, (package, _) in MEMBERS.items():
        files = ", ".join(f"`{name}` ({count})"
                          for name, count in lines[member].most_common(3)) or "none"
        impl = ", ".join(f"`{name}`" for name in numpy[member]) or "**none**"
        studies = ", ".join(f"`{s}`" for s in stages.get(member, [])) or "**none**"
        count = f"{n_commits[member]}" + (f" + {n_coauthored[member]} co-authored"
                                          if n_coauthored[member] else "")
        rows.append(f"| {member} | {package} | {count} | {files} | {impl} | "
                    f"{runs[member]}: {studies} |")
    return "\n".join(rows) + "\n"


def main() -> None:
    """Write the table file."""
    head = _git("rev-parse", "--short", "HEAD").strip()
    OUTPUT.write_text(
        f"<!-- Generated by report/contributions.py at commit {head}; do not edit. -->\n\n"
        + table(), encoding="utf-8")
    print(OUTPUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
