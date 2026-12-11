# live-edge-detection: agent entry

Photo of a live-edge slab on a calibration mat → rectified texture + top/bottom/left/right edge curves → Rhino/Grasshopper.

## Where things live
| Need | Go to |
|---|---|
| Student app (Streamlit, hover help on every control) | `app.py`, launchers `start_windows.bat` / `start_mac.command` |
| Photo instructions (shown in app + README) | `docs/PHOTO_GUIDE.md` |
| Run the pipeline from code | `README.md` → For developers |
| Pipeline stages, data contracts, known limits | `docs/PIPELINE.md` |
| Status, next steps, change log | `docs/IMPLEMENTATION_LOG.md` |
| Stage 1: find mat + unwarp | `slabscan/rectify.py` |
| Stage 2: SAM segmentation | `slabscan/segment.py` |
| Stage 3: split outline into 4 edges | `slabscan/edges.py` |
| Stage 4: write PNG / JSON | `slabscan/export.py` |
| Python environment | launchers build `.venv` from `requirements.txt`; `environment.yml` is an optional conda wrapper for developers |
| Settings | `slabscan/config.py`, `config.example.yaml` |
| Grasshopper importer | `grasshopper/slab_importer.gh` (binary; reads `*_vectors.json`) |
| Tests (no SAM needed) | `tests/` → `python -m pytest -q` |

## Rules
- Never change the `*_vectors.json` shape without updating `grasshopper/slab_importer.gh`; add new data to `*_meta.json`.
- Photos, outputs and `*.pth` checkpoints stay out of git.
- `README.md` top half is for non-coding students: keep it click-by-click, no terminal.
- Every new app control gets a `help=` tooltip.
- Each change: run the tests, add a line to `docs/IMPLEMENTATION_LOG.md`.
