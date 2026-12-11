"""SAM-free tests on synthetic images: rectify + edge split + export."""
import json

import cv2
import numpy as np

from slabscan import edges, export, rectify
from slabscan.config import Config


def synthetic_photo():
    """Dark floor, light mat drawn in perspective."""
    img = np.full((1200, 1800, 3), 30, np.uint8)
    quad = np.array([[200, 300], [1650, 250], [1700, 900], [150, 950]], np.int32)
    cv2.fillPoly(img, [quad], (180, 180, 180))
    return img, quad


def test_order_points():
    pts = np.array([[10, 0], [0, 0], [0, 10], [10, 10]])
    assert rectify.order_points(pts).tolist() == [[0, 0], [10, 0], [10, 10], [0, 10]]


def test_find_and_warp():
    img, quad = synthetic_photo()
    corners = rectify.find_mat_corners(img, [0, 0, 85], [200, 235, 235])
    assert np.abs(rectify.order_points(corners) - rectify.order_points(quad)).max() < 10
    warped, _ = rectify.warp_to_mat(img, corners, (375, 122))
    assert warped.shape == (122, 375, 3)
    assert warped[61, 187].mean() > 150  # centre is mat


def slab_mask():
    m = np.zeros((1220, 3750), np.uint8)
    xs = np.linspace(300, 3400, 60)
    top = np.c_[xs, 400 + 40 * np.sin(xs / 200)]
    bot = np.c_[xs[::-1], 850 + 30 * np.cos(xs[::-1] / 150)]
    cv2.fillPoly(m, [np.vstack([top, bot]).astype(np.int32)], 255)
    return m


def test_split_sides():
    sides = edges.split_sides(edges.outline(slab_mask()))
    assert sides["top"][:, 1].mean() < sides["bottom"][:, 1].mean()
    assert sides["left"][:, 0].mean() < sides["right"][:, 0].mean()


def test_export(tmp_path):
    m = slab_mask()
    sides = edges.split_sides(edges.outline(m))
    warped = np.zeros((*m.shape, 3), np.uint8)
    export.write_outputs(tmp_path, "s", warped, m, sides, Config())
    vec = json.loads((tmp_path / "s_vectors.json").read_text())
    assert set(vec) == {"top", "bottom", "left", "right"}
    meta = json.loads((tmp_path / "s_meta.json").read_text())
    assert 3000 < meta["size_mm"][0] < 3200
    assert (tmp_path / "s_isolated.png").exists()
