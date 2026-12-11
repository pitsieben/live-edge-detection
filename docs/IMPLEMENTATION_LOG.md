# Implementation log

## Status
Pipeline runs end-to-end as `python -m slabscan`. SAM-free unit tests pass on synthetic images. Not yet re-validated on real photos after the refactor.

## Next steps
- [ ] Run on the real photo set and compare with old `process_slabs.py` outputs (vectors JSON should match closely).
- [ ] Confirm `slab_importer.gh` still reads the outputs unchanged.
- [ ] Pick improvements from `docs/PIPELINE.md` (suggest: ArUco mat → parallax correction → box prompts).

## Log
- 2026-12-11: Restructured into the `slabscan/` package (rectify/segment/edges/export/viz/cli). Merged the Colab unwarp script as `--unwarp-only`. Config moved to dataclass + YAML. SAM is now lazy-loaded with RGB input (the old code passed BGR), uses best-of-3 masks, and has mask cleanup. Edge ends are now chosen by arc length instead of point count. Added `_meta.json` (mm, Rhino Y-up), a diagnostic JPG, headless by default (`--show` for the window), and tests. GH vectors JSON format unchanged.
