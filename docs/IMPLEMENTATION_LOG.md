# Implementation log

## Status
Pipeline runs end-to-end as `python -m slabscan`. SAM-free unit tests pass on synthetic images. Not yet re-validated on real photos after the refactor.

## Next steps
- [ ] Run on the real photo set and compare with old `process_slabs.py` outputs (vectors JSON should match closely).
- [ ] Confirm `slab_importer.gh` still reads the outputs unchanged.
- [ ] Test the launchers on a real Windows and Mac machine (first-run install).
- [ ] Pick improvements from `docs/PIPELINE.md` (suggest: ArUco mat → parallax correction → box prompts).

## Log
- 2026-12-11: Restructured into the `slabscan/` package (rectify/segment/edges/export/viz/cli). Merged the Colab unwarp script as `--unwarp-only`. Config moved to dataclass + YAML. SAM is now lazy-loaded with RGB input (the old code passed BGR), uses best-of-3 masks, and has mask cleanup. Edge ends are now chosen by arc length instead of point count. Added `_meta.json` (mm, Rhino Y-up), a diagnostic JPG, headless by default (`--show` for the window), and tests. GH vectors JSON format unchanged.
- 2026-12-11: Added the student Streamlit app (`app.py`) with 4 guided steps, a hover tooltip on every control, an EXIF rotation fix for phone photos, auto-download of the SAM model (vit_b default), and zip export. Added double-click launchers, `docs/PHOTO_GUIDE.md`, and a student-first README. Streamlit telemetry is off. Browser-tested with a synthetic photo and a fake segmenter (`SLABSCAN_FAKE_SAM=1`).
- 2026-12-11: Added `environment.yml` (conda env `slabscan`, pip deps from `requirements.txt`). Both launchers now use conda when it's found (including standard install paths, because double-clicked scripts don't load the shell profile) and fall back to `.venv`. The Mac launcher was tested with a stub conda: the first run creates the env, the second reuses it.
- 2026-12-11: Reverted the launchers to venv-only (lighter and predictable for students; conda detection from double-clicked scripts was fragile). `environment.yml` stays as an optional dev wrapper.
- 2026-12-11: Fixed the model download failing with HTTP 403 (Meta's server rejects Python's default User-Agent). The app now finds checkpoints already in `models/` or the project root and preselects one (✅/⬇️ shown in the model picker). A failed download explains how to download the model manually.
- 2026-12-11: Added the missing `torchvision` dependency (SAM imports it). `segment-anything` now comes from PyPI, so git isn't needed on student machines. The launchers reinstall packages whenever `requirements.txt` differs from `.venv/requirements.installed`, so existing installs pick up updates.
- 2026-12-11: Fixed SAM sometimes selecting the mat instead of the slab. Auto mode now tries a 5x3 grid of positive points with 8 border-negative points, rejects masks that touch the border or have an implausible size, and picks the largest confident remaining mask (`choose_mask`, tested). The image embedding is cached between runs. The app warns when unsure and has a click-to-fix mode (wood/background clicks, using `streamlit-image-coordinates`).
- 2026-12-11: Multi-photo app. Upload many photos, process them all with one button (already-done photos are skipped and redone when settings change), see a status table, review and click-fix per photo, and download everything as one zip (one folder per slab + `summary.csv`). Only compact results (files + 1000 px preview) are kept in memory. Browser-tested with 2 good photos and 1 without a mat.
