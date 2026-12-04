import numpy as np

from src.ground_truth_analysis import crack_widths


def test_crack_widths_measures_three_pixel_bar():
    mask = np.zeros((15, 15), dtype=np.uint8)
    mask[2:13, 6:9] = 1
    widths = crack_widths(mask)
    assert widths.size > 0
    np.testing.assert_allclose(widths, 3.0)
