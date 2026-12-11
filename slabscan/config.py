"""Pipeline settings. Defaults reproduce the original process_slabs.py; override with a YAML file."""
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class Config:
    input_dir: str = "data/raw_pictures"
    output_dir: str = "data/processed_outputs"
    extensions: tuple = (".jpg", ".jpeg", ".png")

    # Calibration mat: real size and output resolution.
    mat_width_mm: float = 3750.0
    mat_height_mm: float = 1220.0
    px_per_mm: float = 1.0  # 1.0 == original 3750x1220 px output
    hsv_lower: list = field(default_factory=lambda: [0, 0, 85])
    hsv_upper: list = field(default_factory=lambda: [200, 235, 235])
    detect_height: int = 900  # mat detection runs on a downscaled copy

    # SAM
    sam_model: str = "vit_h"
    sam_checkpoint: str = "sam_vit_h_4b8939.pth"

    # Outline
    simplify_ratio: float = 0.0005  # approxPolyDP epsilon as a fraction of perimeter

    @property
    def out_size(self):
        return (round(self.mat_width_mm * self.px_per_mm), round(self.mat_height_mm * self.px_per_mm))

    def to_dict(self):
        return asdict(self)


def load_config(path=None) -> Config:
    cfg = Config()
    if path:
        import yaml
        data = yaml.safe_load(Path(path).read_text()) or {}
        for key, value in data.items():
            if not hasattr(cfg, key):
                raise KeyError(f"Unknown config key: {key}")
            setattr(cfg, key, value)
    return cfg
