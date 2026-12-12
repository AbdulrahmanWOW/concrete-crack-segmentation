"""Hand-worked and reference-comparison tests for morphology."""

import cv2
import numpy as np
import pytest
from scipy import ndimage

from src.morphology import (
    binary_dilation_numpy,
    binary_erosion_numpy,
    fill_holes_numpy,
    measure,
    refine,
    remove_small_objects_numpy,
    structuring_element,
)


def test_numpy_erosion_matches_opencv_and_hand_example():
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[1:4, 1:4] = 1
    kernel = np.ones((3, 3), dtype=np.uint8)
    # Only the centre has a complete 3x3 neighbourhood of ones; all
    # eight surrounding foreground pixels touch at least one zero.
    expected = np.zeros((5, 5), dtype=np.uint8)
    expected[2, 2] = 1
    actual = binary_erosion_numpy(mask, kernel)
    reference = cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT,
                          borderValue=1)
    assert np.array_equal(actual, expected)
    assert np.array_equal(actual, reference)


def test_numpy_dilation_matches_opencv_and_hand_example():
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[2, 2] = 1
    kernel = np.ones((3, 3), dtype=np.uint8)
    expected = np.zeros((5, 5), dtype=np.uint8)
    expected[1:4, 1:4] = 1
    actual = binary_dilation_numpy(mask, kernel)
    reference = cv2.dilate(mask, kernel, borderType=cv2.BORDER_CONSTANT,
                           borderValue=0)
    assert np.array_equal(actual, expected)
    assert np.array_equal(actual, reference)


@pytest.mark.parametrize("size", [3, 5, 7])
@pytest.mark.parametrize("shape", ["rect", "ellipse", "cross"])
def test_numpy_morphology_reference_equivalence(shape, size):
    rng = np.random.default_rng(42)
    mask = (rng.random((19, 23)) > 0.7).astype(np.uint8)
    kernel = structuring_element(shape, size)
    erosion = binary_erosion_numpy(mask, kernel)
    dilation = binary_dilation_numpy(mask, kernel)
    assert np.array_equal(
        erosion,
        cv2.erode(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=1),
    )
    assert np.array_equal(
        dilation,
        cv2.dilate(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0),
    )


def test_hole_filling_matches_scipy_and_hand_worked_example():
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[1:4, 1:4] = 1
    mask[2, 2] = 0
    expected = np.zeros((5, 5), dtype=np.uint8)
    expected[1:4, 1:4] = 1
    # The centre zero is enclosed by the 8 foreground neighbours, so it fills;
    # the outer border remains background because it is connected to the edge.
    actual = fill_holes_numpy(mask)
    reference = ndimage.binary_fill_holes(mask).astype(np.uint8)
    assert np.array_equal(actual, expected)
    assert np.array_equal(actual, reference)


def test_remove_small_objects_keeps_large_component():
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[0, 0] = 1
    mask[3:6, 3:6] = 1
    result = remove_small_objects_numpy(mask, min_size=2)
    assert result[0, 0] == 0
    assert result[3:6, 3:6].sum() == 9


def test_refine_operations_and_line_kernels():
    mask = np.zeros((9, 9), dtype=np.uint8)
    mask[2:7, 2:7] = 1
    mask[4, 4] = 0
    result = refine(mask, ["fill_holes", "opening"], "ellipse", 3)
    assert result.shape == mask.shape
    assert set(np.unique(result)).issubset({0, 1})
    for angle in (0, 45, 90, 135):
        kernel = structuring_element("line", 7, angle)
        assert kernel.shape == (7, 7)
        assert kernel[3, 3] == 1


def test_measurement_components_area_boxes_and_decision():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[1:3, 1:3] = 1
    mask[6:8, 7:9] = 1
    result = measure(mask, inspect_threshold=5)
    assert result["crack_count"] == 2
    assert result["crack_area_percent"] == 8.0
    assert result["bounding_boxes"] == [(1, 1, 2, 2), (7, 6, 2, 2)]
    assert result["decision"] == "inspect"


def test_measure_empty_mask_and_refine_rejects_unknown_operation():
    result = measure(np.zeros((4, 4), dtype=np.uint8))
    assert result["crack_count"] == 0
    assert result["decision"] == "no action"
    with pytest.raises(ValueError):
        refine(np.zeros((4, 4), dtype=np.uint8), ["not_an_operation"])


def test_opening_and_closing_use_neutral_borders():
    empty = np.zeros((7, 9), dtype=np.uint8)
    assert refine(empty, "opening", "rect", 3).sum() == 0

    edge_crack = np.zeros((7, 9), dtype=np.uint8)
    edge_crack[3, :] = 1
    closed = refine(edge_crack, "closing", "rect", 3)
    assert closed.sum() == 9
    assert np.array_equal(closed, edge_crack)


def test_refine_accepts_line_angle():
    mask = np.zeros((9, 9), dtype=np.uint8)
    mask[4, 2:7] = 1
    result = refine(mask, "dilation", "line", 5, angle=45)
    assert result.shape == mask.shape


def test_default_config_path_does_not_depend_on_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert measure(np.zeros((4, 4), dtype=np.uint8))["decision"] == "no action"


def test_morphology_study_on_synthetic_pairs(tmp_path):
    from src.morphology import structuring_element_study
    pairs = []
    for index in range(2):
        image = np.full((40, 40), 200, dtype=np.uint8)
        image[20, :] = 30
        mask = np.zeros((40, 40), dtype=np.uint8)
        mask[20, :] = 255
        image_path, mask_path = tmp_path / f"i{index}.png", tmp_path / f"m{index}.png"
        cv2.imwrite(str(image_path), image)
        cv2.imwrite(str(mask_path), mask)
        pairs.append((str(image_path), str(mask_path)))
    results = structuring_element_study(
        lambda gray: (gray < 127).astype(np.uint8), pairs, scale=1.0,
        shapes=("rect", "line"), sizes=(3,), line_angles=(0, 90),
        log_path=tmp_path / "log.csv", results_path=tmp_path / "study.csv",
    )
    by_setting = {(r["shape"], r["angle"]): r for r in results}
    # A 1-pixel horizontal crack survives a horizontal line opening and
    # vanishes under a 3x3 rect or a vertical line.
    assert by_setting[("rect", 0)]["mean_iou_before"] == 1.0
    assert by_setting[("line", 0)]["mean_iou_after"] == 1.0
    assert by_setting[("rect", 0)]["mean_iou_after"] == 0.0
    assert by_setting[("line", 90)]["mean_iou_after"] == 0.0
    assert (tmp_path / "study.csv").is_file()


@pytest.mark.parametrize("size", [3, 5, 7])
@pytest.mark.parametrize("angle", [0, 45, 90, 135])
def test_line_kernel_has_size_pixels_at_every_angle(size, angle):
    # A 5-pixel line at 45 degrees runs corner to corner of the 5x5 square:
    # (0,4), (1,3), (2,2), (3,1), (4,0) -> 5 ones, not 3.
    kernel = structuring_element("line", size, angle)
    assert kernel.sum() == size
    assert kernel[size // 2, size // 2] == 1
