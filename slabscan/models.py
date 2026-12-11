"""SAM checkpoints: where to get them, auto-download for the app."""
import urllib.request
from pathlib import Path

BASE = "https://dl.fbaipublicfiles.com/segment_anything/"
MODELS = {
    "vit_b": ("sam_vit_b_01ec5d.pth", "Small (375 MB), fast, good enough for most slabs"),
    "vit_l": ("sam_vit_l_0b3195.pth", "Medium (1.2 GB)"),
    "vit_h": ("sam_vit_h_4b8939.pth", "Large (2.5 GB), most accurate, slow on laptops"),
}


def checkpoint_path(model, folder="models"):
    return Path(folder) / MODELS[model][0]


def ensure_checkpoint(model, folder="models", progress=None):
    """Download the checkpoint if missing. progress(fraction) is called during download."""
    path = checkpoint_path(model, folder)
    if path.exists() or Path(MODELS[model][0]).exists():  # also accept one in the repo root
        return path if path.exists() else Path(MODELS[model][0])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")

    def hook(blocks, block_size, total):
        if progress and total > 0:
            progress(min(1.0, blocks * block_size / total))

    urllib.request.urlretrieve(BASE + MODELS[model][0], tmp, hook)
    tmp.rename(path)
    return path
