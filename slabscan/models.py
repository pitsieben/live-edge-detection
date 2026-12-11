"""SAM checkpoints: find local copies, or download them for the app."""
import shutil
import urllib.request
from pathlib import Path

BASE = "https://dl.fbaipublicfiles.com/segment_anything/"
MODELS = {
    "vit_b": ("sam_vit_b_01ec5d.pth", "Small (375 MB), fast, good enough for most slabs"),
    "vit_l": ("sam_vit_l_0b3195.pth", "Medium (1.2 GB)"),
    "vit_h": ("sam_vit_h_4b8939.pth", "Large (2.5 GB), most accurate, slow on laptops"),
}
SEARCH_DIRS = ("models", ".")  # models/ folder first, then the project root


def find_local(model):
    """Return the path of an already-downloaded checkpoint, or None."""
    for d in SEARCH_DIRS:
        p = Path(d) / MODELS[model][0]
        if p.is_file() and p.stat().st_size > 1_000_000:
            return p
    return None


def preferred_model():
    """Smallest model that is already on disk, else the small one (it will be downloaded)."""
    return next((m for m in MODELS if find_local(m)), "vit_b")


def ensure_checkpoint(model, folder="models", progress=None):
    """Return a local checkpoint, downloading it first if needed. progress(fraction) reports download progress."""
    local = find_local(model)
    if local:
        return local
    path = Path(folder) / MODELS[model][0]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    # Meta's server answers 403 to Python's default User-Agent, so present a normal one.
    req = urllib.request.Request(BASE + MODELS[model][0], headers={"User-Agent": "Mozilla/5.0 (slabscan)"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            done = 0
            while chunk := r.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if progress and total:
                    progress(min(1.0, done / total))
    except Exception as e:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Couldn't download the AI model ({e}). Download it in your browser from "
            f"{BASE}{MODELS[model][0]} and put the file in the project's 'models' folder, then try again."
        ) from e
    shutil.move(tmp, path)
    return path
