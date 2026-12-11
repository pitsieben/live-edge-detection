"""Mask selection logic (no SAM needed)."""
import numpy as np

from slabscan.segment import border_points, choose_mask, touches_border


def rect(h, w, y0, y1, x0, x1):
    m = np.zeros((h, w), bool)
    m[y0:y1, x0:x1] = True
    return m


def test_rejects_background_mask_even_if_more_confident():
    h, w = 120, 375
    background = rect(h, w, 0, h, 0, 200)        # half the mat, touches border (the bug case)
    slab = rect(h, w, 40, 80, 60, 300)
    knot = rect(h, w, 55, 65, 100, 115)
    i, ok = choose_mask([background, knot, slab], [0.99, 0.95, 0.94])
    assert ok and i == 2


def test_fallback_flags_implausible():
    h, w = 120, 375
    i, ok = choose_mask([rect(h, w, 0, h, 0, w)], [0.9])
    assert not ok and i == 0


def test_border_helpers():
    assert touches_border(rect(100, 100, 0, 50, 0, 50))
    assert not touches_border(rect(100, 100, 20, 80, 20, 80))
    assert len(border_points(375, 122)) == 8
