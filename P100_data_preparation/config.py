# /P100_data_preparation/config.py

from dataclasses import dataclass
from pathlib import Path

DATASETS = ("CelebA", "Gopro", "Helen", "HIDE", "RealBlur_J", "RealBlur_R", "TextOCR", "Wider-Face")
OFFICIAL_SPLITS = {
    "train": "train",
    "validation": "val",
    "test": "test"}
@dataclass(frozen=True)
class P100Config:
    data_dir: Path = Path("data")
    dblur_dir: Path | None = None        # None = data_dir/raw/DBlur
    seed: int = 42
    val_fraction: float = 0.1
    noise_sigma: float = 0.0005
    block_size: int = 100                # neighboring files kept in the same split
    image_set_limit: int | None = None   # per official split; None = all
    image_sets: tuple[str, ...] = DATASETS
