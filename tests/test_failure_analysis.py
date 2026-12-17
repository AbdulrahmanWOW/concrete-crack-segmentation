"""Tests for reproducible development failure-analysis helpers."""

import pandas as pd
import pytest

from src.evaluate import failure_category_table, select_worst_images


def test_select_worst_images_ranks_lowest_iou_first():
    table = pd.DataFrame({
        "image": ["003", "001", "002"],
        "iou": [0.8, 0.1, 0.4],
        "dice": [0.88, 0.18, 0.57],
    })

    result = select_worst_images(table, k=2)

    assert result["image"].tolist() == ["001", "002"]
    assert result["iou"].tolist() == [0.1, 0.4]


def test_select_worst_images_filters_pipeline_and_breaks_ties():
    table = pd.DataFrame({
        "pipeline": ["A", "B", "A", "B"],
        "image": ["004", "003", "002", "001"],
        "iou": [0.2, 0.1, 0.2, 0.1],
    })

    result = select_worst_images(table, k=2, pipeline="B")

    assert result["image"].tolist() == ["001", "003"]


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_select_worst_images_rejects_invalid_k(k):
    table = pd.DataFrame({"image": ["001"], "iou": [0.5]})

    with pytest.raises(ValueError):
        select_worst_images(table, k=k)


def test_select_worst_images_rejects_duplicate_ids_and_bad_scores():
    duplicate = pd.DataFrame({
        "image": ["001", "001"],
        "iou": [0.2, 0.3],
    })
    invalid = pd.DataFrame({"image": ["001"], "iou": [1.2]})

    with pytest.raises(ValueError, match="duplicate"):
        select_worst_images(duplicate)
    with pytest.raises(ValueError, match="between 0 and 1"):
        select_worst_images(invalid)


def test_failure_category_table_counts_per_pipeline():
    table = pd.DataFrame({
        "pipeline": ["A", "A", "B", "B", "B"],
        "failure_category": [
            "low contrast", "low contrast", "thin crack", None, "thin crack"
        ],
    })

    result = failure_category_table(table)

    assert result.to_dict("records") == [
        {"pipeline": "A", "failure_category": "low contrast", "count": 2},
        {"pipeline": "B", "failure_category": "thin crack", "count": 2},
        {"pipeline": "B", "failure_category": "unclassified", "count": 1},
    ]


def test_failure_category_table_without_pipeline_column():
    table = pd.DataFrame({"failure_category": ["texture", "texture", "lighting"]})

    result = failure_category_table(table)

    assert result.to_dict("records") == [
        {"failure_category": "lighting", "count": 1},
        {"failure_category": "texture", "count": 2},
    ]


def test_select_worst_images_preserves_leading_zeros_from_csv(tmp_path):
    path = tmp_path / "per_image.csv"
    path.write_text(
        "image,iou,dice\\n030,0.03,0.06\\n031,0.09,0.17\\n032,0.12,0.22\\n",
        encoding="utf-8",
    )

    result = select_worst_images(path, k=3)

    assert result["image"].tolist() == ["030", "031", "032"]


def test_failure_category_table_preserves_image_ids_from_csv(tmp_path):
    path = tmp_path / "failures.csv"
    path.write_text(
        "image,pipeline,failure_category\\n030,C,thin crack\\n031,C,thin crack\\n",
        encoding="utf-8",
    )

    result = failure_category_table(path)

    assert result["count"].tolist() == [2]
    assert pd.read_csv(path, dtype={"image": "string"})["image"].tolist() == [
        "030", "031"
    ]
