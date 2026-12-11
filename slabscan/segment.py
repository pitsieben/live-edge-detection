"""Stage 2: isolate the slab with Segment Anything (loaded lazily, once)."""
import cv2
import numpy as np


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class SlabSegmenter:
    def __init__(self, model_type, checkpoint, device=None):
        from segment_anything import SamPredictor, sam_model_registry
        self.device = device or pick_device()
        sam = sam_model_registry[model_type](checkpoint=checkpoint)
        sam.to(device=self.device)
        self.predictor = SamPredictor(sam)

    def __call__(self, image_bgr, points=None):
        """Return a uint8 0/255 mask. `points` are positive prompts; default is the image centre."""
        h, w = image_bgr.shape[:2]
        pts = np.array(points if points is not None else [[w // 2, h // 2]])
        self.predictor.set_image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        masks, scores, _ = self.predictor.predict(
            point_coords=pts, point_labels=np.ones(len(pts)), multimask_output=True)
        best = masks[int(np.argmax(scores))]
        return clean_mask((best * 255).astype(np.uint8))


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
