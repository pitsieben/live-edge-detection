# Pipeline

```
data/raw_pictures/*.jpg
  │ 1 rectify   HSV-threshold the mat → 4 corners → homography → 3750×1220 px (1 px = 1 mm)
  │ 2 segment   SAM, centre-point prompt, best of 3 masks → largest blob, holes filled
  │ 3 edges     outline → min-area-rect corners → 4 runs → ends = 2 shortest (by length)
  │ 4 export    data/processed_outputs/
  ▼               <name>_isolated.png    RGBA texture cropped to slab bbox
                  <name>_vectors.json    {top,bottom,left,right: [[x,y,0],…]} px, bbox-local, Y down (GH format, unchanged)
                  <name>_meta.json       units, mm_per_px, size_mm, area_mm2, curves_mm (Y up, Rhino-ready)
                  <name>_diagnostic.jpg  overlay for quick QA
```

`python -m slabscan --unwarp-only` stops after stage 1 (this replaces the old Colab notebook).

## Known limits
- Scale is only correct for the top face *at mat height*; slab thickness adds parallax (see improvements).
- Mat detection depends on lighting via fixed HSV thresholds.
- Edge split assumes a roughly rectangular slab with two cut ends.

## Proposed improvements (ranked by value / effort)
1. **Replace the plain mat with ArUco/ChArUco markers** at the corners. Detection works under any lighting with sub-pixel corners, and it can also undo lens distortion (camera calibration). This removes the HSV tuning entirely. *Biggest win.*
2. **Thickness / parallax correction.** Enter slab thickness and camera height, then scale the outline toward the principal point (or photograph from higher up / use a longer lens). Errors of several mm come from this today.
3. **Better SAM prompting.** Use a box prompt (the mat minus a margin) plus a few positive points along the slab axis and negatives on the mat. This avoids failures when the centre falls on a crack or void. Optionally swap in SAM 2 or a lighter model (`vit_b`, MobileSAM) for speed.
4. **Sub-pixel edges + smoothing.** Refine the mask boundary on the full-res image (e.g. guided filter / contour on upsampled mask) and fit a smoothed spline. Export fewer points as NURBS control points instead of thousands of pixel points.
5. **Direct Rhino output.** Write a `.3dm` with `rhino3dm` (curves + textured surface) so Grasshopper only needs a file-in. Units would be in mm, with no import script.
6. **Batch QA report.** One HTML page with all diagnostics, size and area, and flagged failures. Add a manual-correction loop (click extra SAM points) for the ones that fail.
7. **Inventory database.** Append each slab's meta to a CSV/JSON catalogue (ID, dims, area, species, photo) for nesting/selection in Grasshopper.
8. **Detect voids/cracks** as inner holes instead of filling them, exported as separate curves (useful for epoxy fills or avoiding defects when nesting).
