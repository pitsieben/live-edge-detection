"""Stage 4: write texture PNG, Grasshopper vectors JSON and a metadata JSON."""
import json
from pathlib import Path

import cv2
import numpy as np


def to_points(seg, origin=(0, 0), mm_per_px=1.0, flip_y_height=None):
    """Nx2 pixels -> [[x, y, 0.0], ...]. Optional scale to mm and Y-flip (image Y is down, Rhino Y is up)."""
    out = []
    for x, y in seg:
        x, y = float(x - origin[0]), float(y - origin[1])
        if flip_y_height is not None:
            y = flip_y_height - y
        out.append([x * mm_per_px, y * mm_per_px, 0.0])
    return out


def isolate(warped, mask, bbox):
    x, y, w, h = bbox
    rgba = cv2.cvtColor(warped, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = mask
    return rgba[y:y + h, x:x + w]


def write_outputs(out_dir, name, warped, mask, sides, cfg, diagnostic=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    allpts = np.concatenate([s for s in sides.values() if len(s)])
    bbox = cv2.boundingRect(allpts.astype(np.int32))
    x, y, w, h = bbox

    # Unchanged format: local pixel coords, consumed by grasshopper/slab_importer.gh
    vectors = {k: to_points(v, origin=(x, y)) for k, v in sides.items()}
    cv2.imwrite(str(out_dir / f"{name}_isolated.png"), isolate(warped, mask, bbox))
    (out_dir / f"{name}_vectors.json").write_text(json.dumps(vectors, indent=4))

    mm = 1.0 / cfg.px_per_mm
    meta = {
        "source": name,
        "units": "mm",
        "mm_per_px": mm,
        "bbox_px": [int(x), int(y), int(w), int(h)],
        "size_mm": [w * mm, h * mm],
        "area_mm2": float(cv2.countNonZero(mask)) * mm * mm,
        # Same curves in mm, Y up, origin at the bbox's bottom-left: drop-in for Rhino.
        "curves_mm": {k: to_points(v, origin=(x, y), mm_per_px=mm, flip_y_height=h) for k, v in sides.items()},
    }
    (out_dir / f"{name}_meta.json").write_text(json.dumps(meta, indent=2))
    if diagnostic is not None:
        cv2.imwrite(str(out_dir / f"{name}_diagnostic.jpg"), diagnostic)
