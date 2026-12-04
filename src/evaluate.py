"""Write experiment results using the shared project CSV schema."""

import csv
import uuid
from datetime import datetime, timezone
from pathlib import Path


_FIELDS = (
    "run_id", "date", "author", "pipeline", "stage", "method",
    "parameters", "random_seed", "processing_time_seconds", "split",
    "metric_name", "metric_value",
)


def log_run(log_path: Path, *, author: str, pipeline: str, stage: str, method: str,
            parameters: str, random_seed: int, processing_time_seconds: float,
            split: str, metric_name: str, metric_value: float) -> None:
    """Append one run, writing the project CSV header when the log is empty."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if stream.tell() == 0:
            writer.writerow(_FIELDS)
        writer.writerow((
            uuid.uuid4().hex[:12], datetime.now(timezone.utc).isoformat(timespec="seconds"),
            author, pipeline, stage, method, parameters, random_seed, processing_time_seconds,
            split, metric_name, metric_value,
        ))
