"""Stage 2: isolate the slab with Segment Anything (loaded lazily, once).

Automatic mode tries a grid of positive points over the middle of the mat, marks the mat border as
background, and keeps only plausible masks (not touching the border, sensible size). Manual mode
uses points the user clicked.
"""
import hashlib

import cv2
import numpy as np

BORDER = 0.02          # fraction of width/height treated as "certainly mat"
MIN_AREA, MAX_AREA = 0.02, 0.85


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def border_points(w, h, inset=BORDER * 1.5):
    """8 background prompts: corners and edge midpoints, slightly inset."""
    xs, ys = (inset * w, w / 2, (1 - inset) * w), (inset * h, h / 2, (1 - inset) * h)
    return [[x, y] for x in xs for y in ys if not (x == w / 2 and y == h / 2)]


def grid_points(w, h, nx=5, ny=3):
    return [[x * w, y * h] for x in np.linspace(0.2, 0.8, nx) for y in np.linspace(0.3, 0.7, ny)]


def touches_border(mask, frac=BORDER):
    h, w = mask.shape
    bh, bw = max(1, int(h * frac)), max(1, int(w * frac))
    band = np.concatenate([mask[:bh].ravel(), mask[-bh:].ravel(), mask[:, :bw].ravel(), mask[:, -bw:].ravel()])
    return (band > 0).mean() > 0.01


def choose_mask(masks, scores):
    """Pick the slab among candidate masks. Returns (index, plausible: bool)."""
    total = masks[0].size
    valid = [i for i, m in enumerate(masks)
             if MIN_AREA < m.sum() / total < MAX_AREA and not touches_border(m)]
    if not valid:
        return int(np.argmax(scores)), False
    best = max(scores[i] for i in valid)
    confident = [i for i in valid if scores[i] >= best - 0.05]
    return max(confident, key=lambda i: masks[i].sum()), True  # largest = whole slab, not a knot


class SlabSegmenter:
    def __init__(self, model_type, checkpoint, device=None):
        from segment_anything import SamPredictor, sam_model_registry
        self.device = device or pick_device()
        sam = sam_model_registry[model_type](checkpoint=checkpoint)
        sam.to(device=self.device)
        self.predictor = SamPredictor(sam)
        self._image_key = None
        self.last_plausible = True

    def _set_image(self, image_bgr):
        """The image encoder is the slow part: only rerun it for a new image."""
        key = hashlib.md5(image_bgr[::8, ::8].tobytes()).hexdigest()
        if key != self._image_key:
            self.predictor.set_image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
            self._image_key = key

    def _predict(self, pos, neg):
        pts = np.array(list(pos) + list(neg), dtype=float)
        labels = np.array([1] * len(pos) + [0] * len(neg))
        masks, scores, _ = self.predictor.predict(point_coords=pts, point_labels=labels, multimask_output=True)
        return list(masks), list(scores)

    def __call__(self, image_bgr, positive=None, negative=None):
        """Return a uint8 0/255 mask. With `positive` points (x, y) it uses them; otherwise automatic."""
        h, w = image_bgr.shape[:2]
        self._set_image(image_bgr)
        if positive:
            masks, scores = self._predict(positive, negative or [])
            i = int(np.argmax(scores))
            self.last_plausible = True
        else:
            masks, scores = [], []
            neg = border_points(w, h)
            for p in grid_points(w, h):
                m, s = self._predict([p], neg)
                masks += m
                scores += s
            i, self.last_plausible = choose_mask(masks, scores)
        return clean_mask((masks[i] * 255).astype(np.uint8))


def clean_mask(mask):
    """Keep the largest blob and fill its holes (knots, cracks, glare)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
    if n <= 1:
        return mask
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = np.zeros_like(mask)
    cnts, _ = cv2.findContours((labels == biggest).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, 255, thickness=cv2.FILLED)
    return out
