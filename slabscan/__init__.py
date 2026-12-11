"""slabscan: photo of a live-edge slab -> rectified texture + edge curves for Rhino/Grasshopper.

Stages (one module each):
    rectify  -> find the calibration mat, warp to a true-scale top view
    segment  -> isolate the slab mask (SAM)
    edges    -> split the outline into top / bottom / left / right polylines
    export   -> write PNG texture, vectors JSON (Grasshopper) and meta JSON
"""
__version__ = "0.2.0"
