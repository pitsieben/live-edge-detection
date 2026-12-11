"""Stage 1: detect the calibration mat and warp the photo to an orthographic, true-scale view."""
import cv2
import numpy as np


def order_points(pts):
    """Return the 4 corners ordered TL, TR, BR, BL."""
    pts = np.asarray(pts, dtype="float32").reshape(4, 2)
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(d)]
    rect[3] = pts[np.argmax(d)]
    return rect


def find_mat_corners(image, hsv_lower, hsv_upper, detect_height=900):
    """Find the mat's 4 corners (full-resolution pixel coords) by HSV threshold + quad fit."""
    ratio = image.shape[0] / float(detect_height)
    small = cv2.resize(image, (round(image.shape[1] / ratio), detect_height))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(hsv_lower), np.array(hsv_upper))

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype("float32") * ratio
    raise ValueError("Calibration mat not found; check hsv_lower/hsv_upper in the config.")


def warp_to_mat(image, corners, out_size):
    """Warp so the mat fills an out_size=(w, h) image. Returns (warped, homography)."""
    w, h = out_size
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    H = cv2.getPerspectiveTransform(order_points(corners), dst)
    return cv2.warpPerspective(image, H, (w, h), flags=cv2.INTER_LINEAR), H
