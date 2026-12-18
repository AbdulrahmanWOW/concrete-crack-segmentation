"""Guards of src/failure_analysis.py (no test image is read here)."""

import pytest

from src.failure_analysis import export_stage_panels, worst_test_ids


def test_test_split_needs_final() -> None:
    with pytest.raises(ValueError, match="final evaluation"):
        export_stage_panels(["328"], split="test")


def test_unknown_image_is_rejected_before_loading() -> None:
    with pytest.raises(ValueError, match="not in the dev split"):
        export_stage_panels(["not-an-image"], split="dev")


def test_worst_test_ids_keep_order_and_zero_padding() -> None:
    ids = worst_test_ids()
    assert len(ids) == 20
    assert ids[0] == "328"  # rank 1 in final_test_worst20.csv
    assert all(len(image_id) == 3 for image_id in ids)
