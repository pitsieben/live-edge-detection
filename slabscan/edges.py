"""Stage 3: turn a slab mask into top / bottom / left / right polylines."""
import cv2
import numpy as np

SIDES = ("top", "bottom", "left", "right")


def outline(mask, simplify_ratio=0.0005):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        raise ValueError("Empty mask: no slab found.")
    c = max(cnts, key=cv2.contourArea)
    return cv2.approxPolyDP(c, simplify_ratio * cv2.arcLength(c, True), True).reshape(-1, 2)


def _corner_indices(pts):
    box = cv2.boxPoints(cv2.minAreaRect(pts.astype(np.float32)))
    idx = sorted({int(np.argmin(np.linalg.norm(pts - c, axis=1))) for c in box})
    if len(idx) != 4:  # degenerate outline: fall back to extreme points
        idx = sorted({int(np.argmin(pts[:, 0])), int(np.argmax(pts[:, 0])),
                      int(np.argmin(pts[:, 1])), int(np.argmax(pts[:, 1]))})
    return idx


def _arc_length(seg):
    return float(np.sum(np.linalg.norm(np.diff(seg, axis=0), axis=1))) if len(seg) > 1 else 0.0


def split_sides(pts):
    """Split a closed outline at its 4 corners and label each run. Returns {side: Nx2 array}."""
    idx = _corner_indices(pts)
    segs = []
    for i, a in enumerate(idx):
        b = idx[(i + 1) % len(idx)]
        segs.append(pts[a:b + 1] if a < b else np.concatenate((pts[a:], pts[:b + 1])))
    if len(segs) != 4:
        return {s: np.empty((0, 2)) for s in SIDES}

    # Shorter two (by real length, not point count) are the ends.
    segs.sort(key=_arc_length)
    ends, long_sides = segs[:2], segs[2:]
    left, right = sorted(ends, key=lambda s: s[:, 0].mean())
    top, bottom = sorted(long_sides, key=lambda s: s[:, 1].mean())
    return {"top": top, "bottom": bottom, "left": left, "right": right}
