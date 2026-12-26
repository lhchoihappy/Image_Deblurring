# /P100_data_preparation/config.py

from dataclasses import dataclass
from pathlib import Path

OFFICIAL_SPLITS = {
    "train": "train",
    "validation": "val",
    "test": "test"}
@dataclass(frozen=True)
class P100Config:
    data_dir: Path = Path("data")
    image_folder: str = "DBlur"                 # name under data_dir/raw, or an absolute path
    seed: int = 42
    val_fraction: float = 0.1
    noise_sigma: float = 0.0005
    block_size: int = 100                       # neighboring files kept in the same split
    image_set_limit: int | None = None          # per official split; None = all
    image_sets: tuple[str, ...] | None = None   # None = all found
